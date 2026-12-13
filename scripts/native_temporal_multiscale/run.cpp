#include <eoncardiocoupling/cardio0d_adapter.hpp>
#include <eoncardiocoupling/cardio1d_adapter.hpp>
#include <eoncardiocoupling/eonsim_fsi_adapter.hpp>
#include <eonsim/fsi_domains.hpp>
#include <eonsim/checkpoint.hpp>
#include <eonsim/time_integration.hpp>
#include <array>
#include <sstream>
#include <yaml-cpp/yaml.h>
#include <petscsys.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
using namespace eon::cardio::coupling;
namespace fs=std::filesystem;
static void require(bool b,const char* error){if(!b)throw std::runtime_error(error);}
static eon::cardio::Config zero_config(const YAML::Node& f){
    using namespace eon::cardio;
    Config c;
    auto pressure=[&](const char* name,double p){Node n;n.name=name;n.activation=Activation::pressure;n.pext=p/pa_per_mmhg;c.nodes.push_back(n);};
    const double C=f["compliance_m3_pa"].as<double>(),V=f["reference_volume_m3"].as<double>();
    require(C>0&&V>0,"positive explicit reservoir parameters");
    auto reservoir=[&](const char* name,double p){Node n;n.name=name;n.ep=1./(C*pa_per_mmhg*1e6);n.v0=V*1e6;n.vinit=n.v0+C*p*1e6;c.nodes.push_back(n);};
    const double ps=f["source_pressure_pa"].as<double>(),pr=f["return_pressure_pa"].as<double>();
    pressure("upstream",ps);pressure("downstream",pr);reservoir("source",ps);reservoir("return",pr);
    auto R=[&](const char* name,const char* a,const char* b,const char* key){
        Branch x;x.name=name;x.from=a;x.to=b;x.r=f[key].as<double>()*1e-6/pa_per_mmhg;
        require(std::isfinite(x.r)&&x.r>0,"positive explicit resistance");c.branches.push_back(x);
    };
    R("proximal","source","upstream","proximal_resistance_pa_s_m3");
    R("distal","downstream","return","distal_resistance_pa_s_m3");
    R("return_leg","return","source","return_resistance_pa_s_m3");
    return c;
}
static double volume0(const Cardio0DAdapter& a){
    return 1e-6*std::accumulate(a.state().v.begin(),a.state().v.end(),0.);
}
static void emit_domain(std::ostream& out,const char* name,double a,double b,const Vector& volume,const Vector& pressure,const Vector& work){
    require(volume.size()==2&&pressure.size()==2&&work.size()==2,"expected two explicit ports");
    out<<'"'<<name<<"\":{\"volume_before_m3\":"<<a<<",\"volume_after_m3\":"<<b<<",\"ports\":[";
    for(int k=0;k<2;++k){if(k)out<<',';out<<"{\"id\":"<<k<<",\"inward_volume_m3\":"<<volume[k]
        <<",\"pressure_pa\":"<<pressure[k]<<",\"inward_work_j\":"<<work[k]<<'}';}
    out<<"]}";
}
// Independent checkpoint observation. Only read the accepted physical field;
// do not call native flux or geometry assembly routines.
static std::array<double,7> observe(MPI_Comm comm,const eonsim::MeshPartition& mesh,
    const eonsim::Config& cfg,const EonSimFsiAdapter& model){
    using Layout=eonsim::Tet4Elastic;
    std::array<double,7> local{},global{};
    int ok=1;
    try{
        const auto sig=eonsim::fsi_external_checkpoint_signature(mesh,cfg,std::vector<int>{1,2});
        const auto cp=eonsim::read_checkpoint(model.checkpoint_directory(),mesh,sig,
            {{"physical",mesh.nodes.size()*Layout::components}});
        require(cp.time==model.time_s()&&cp.step==model.accepted_step(),"accepted native checkpoint clock");
        const auto& a=cp.fields.at("physical");
        auto pos=[&](auto n,int c){return mesh.nodes[n].position[c]+a[Layout::dof(n,Layout::mesh_offset+c)];};
        for(const auto& cell:mesh.cells)if(cell.physical_tag==cfg.fsi.domains.fluid_region){
            double d[3][3];
            for(int i=0;i<3;++i)for(int j=0;j<3;++j)d[i][j]=pos(cell.nodes[i+1],j)-pos(cell.nodes[0],j);
            const double v=(d[0][0]*(d[1][1]*d[2][2]-d[1][2]*d[2][1])-
                 d[0][1]*(d[1][0]*d[2][2]-d[1][2]*d[2][0])+d[0][2]*(d[1][0]*d[2][1]-d[1][1]*d[2][0]))/6.;
            require(std::isfinite(v)&&v>0,"independent positive current fluid cell volume");local[0]+=v;
        }
        for(const auto& f:mesh.boundary)if(f.physical_tag==1||f.physical_tag==2){
            const int k=f.physical_tag-1;const auto n=f.nodes;
            const double y0=pos(n[0],1),z0=pos(n[0],2);
            const double area=.5*std::abs((pos(n[1],1)-y0)*(pos(n[2],2)-z0)-(pos(n[1],2)-z0)*(pos(n[2],1)-y0));
            require(area>0&&std::isfinite(area),"positive current pressure cap area");
            double u=0.;
            for(auto j:n){
                local[5+k]=std::max(local[5+k],std::abs(a[Layout::dof(j,Layout::mesh_offset)]));
                u+=a[Layout::dof(j,0)]/3.;
            }
            local[1+2*k]+=area;
            local[2+2*k]+=(k==0?-1.:1.)*area*u;
        }
    }catch(const std::exception& e){std::cerr<<"checkpoint audit: "<<e.what()<<'\n';ok=0;}
    int all=0;MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,comm);require(all==1,"collective accepted checkpoint audit");
    MPI_Allreduce(local.data(),global.data(),5,MPI_DOUBLE,MPI_SUM,comm);
    MPI_Allreduce(local.data()+5,global.data()+5,2,MPI_DOUBLE,MPI_MAX,comm);
    return global;
}
int main(int argc,char** argv){
    if(argc!=4)return 2;
    const std::string scheme=argv[3];
    if(scheme!="bdf2"&&scheme!="generalized_alpha")return 2;
    const fs::path root=fs::absolute(argv[1]),result=fs::absolute(argv[2]);
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 2;
    MPI_Comm comm=PETSC_COMM_WORLD;int rank=0,size=0,status=0;
    MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
    try{
        auto f=YAML::LoadFile((root/"fixture.json").string());
        require(f["schema"].as<std::string>()=="eonmedimage.synthetic-native-0d1d3d"&&f["reviewed"].as<bool>()&&f["nonoverlapping"].as<bool>(),"explicit synthetic fixture required");
        auto cfg=eonsim::read_config(root/"ale/case.yaml");
        auto geometry=YAML::LoadFile((root/"ale/ports.json").string());
        require(geometry["geometry_and_tags_unchanged"].as<bool>()&&geometry["runtime_external_normal_axes"]["1"].as<int>()==0&&
                geometry["runtime_external_normal_axes"]["2"].as<int>()==0,"explicit full cap geometry policy");
        cfg.fsi.external_normal_axes={{1,0},{2,0}};
        cfg.time_integration.scheme=scheme=="bdf2"?eonsim::TimeScheme::bdf2:eonsim::TimeScheme::generalized_alpha;
        cfg.time_integration.rho_infinity=f["rho_infinity"].as<double>();
        auto one=std::make_unique<eon::cardio1d::CoupledNetwork>(YAML::LoadFile((root/"native/cardio1d.yaml").string()));
        require(one->ports().size()==2&&one->ports()[0].node==1&&one->ports()[1].node==2&&
                one->ports()[0].end==eon::cardio1d::End::inlet&&one->ports()[1].end==eon::cardio1d::End::outlet,"native 1D port ordering");
        auto cross=YAML::LoadFile((root/"crosswalk.json").string());
        require(cross["ports"].size()==1&&cross["ports"][0]["native_node"].as<int>()==2&&
                cross["ports"][0]["mesh_tag"].as<int>()==1&&cross["ports"][0]["mesh_outward_to_native_outward_sign"].as<int>()==-1,
                "reviewed adjacent port crosswalk");
        int ready=1;
        if(rank==0)try{
            if(!fs::create_directory(result))throw std::runtime_error("refuse overwrite native output");
            auto mesh=eonsim::read_fsi_domains(cfg.mesh,cfg.fsi.domains);
            eonsim::prepare_partitions(mesh,size,result/"partition");
        }catch(const std::exception& e){std::cerr<<e.what()<<'\n';ready=0;}
        MPI_Bcast(&ready,1,MPI_INT,0,comm);require(ready==1,"partition creation failed");
        auto mesh=std::make_shared<const eonsim::MeshPartition>(eonsim::read_partition(result/"partition",rank,size));
        const auto schedule=f["steps_s"].as<std::vector<double>>();
        const int steps=static_cast<int>(schedule.size());
        require(steps==4&&std::all_of(schedule.begin(),schedule.end(),[](double h){return std::isfinite(h)&&h>0;}),"bounded nonuniform high-order schedule");
        const double max0=.5 * (*std::min_element(schedule.begin(),schedule.end()));
        std::vector<std::unique_ptr<Model>> models;
        models.push_back(std::make_unique<Cardio0DAdapter>(zero_config(f),std::vector<std::string>{"upstream","downstream"},max0));
        models.push_back(std::make_unique<Cardio1DAdapter>(std::move(one),.5));
        models.push_back(std::make_unique<EonSimFsiAdapter>(comm,mesh,cfg,std::vector<int>{1,2},result/"trials"));
        Coupler c(std::move(models),{{"0D_to_1D",{{0,0},{1,0}},.9},
                                   {"1D_to_3D",{{1,1},{2,0}},.5},
                                   {"3D_to_0D",{{2,1},{0,1}},.2}});
        Options o;o.pressure_scale_pa=1.;o.flow_scale_m3_s=1e-7;o.abs_flow_tol=1e-10;
        o.rel_flow_tol=1e-8;o.fd_relative_step=1e-3;o.parallel_models=1;
        std::ofstream out;
        if(rank==0){out.open(result/"ledger.jsonl");if(!out)ready=0;out<<std::setprecision(17);}
        MPI_Bcast(&ready,1,MPI_INT,0,comm);require(ready==1,"ledger open failed");
        for(int k=0;k<steps;++k){
            const double h=schedule[k];
            const double t=c.time_s();
            const double v0=volume0(dynamic_cast<const Cardio0DAdapter&>(c.model(0)));
            const double v1=dynamic_cast<const Cardio1DAdapter&>(c.model(1)).network().volume();
            // Same-partition accepted-state replay of one new window.
            std::unique_ptr<Coupler> replay;
            if(k==2){
                std::stringstream cp;c.save_checkpoint(cp);
                replay=std::make_unique<Coupler>(c.clone());replay->load_checkpoint(cp);
            }
            auto r=c.step(h,o);
            if(replay){
                auto rr=replay->step(h,o);
                require(rr.pressure_pa==r.pressure_pa&&rr.inward_volume_m3==r.inward_volume_m3,
                        "whole-coupler ALE checkpoint replay mismatch");
                if(rank==0){std::ofstream done(result/"replay.ok");done<<"same-partition replay PASS\n";if(!done)ready=0;}
                MPI_Bcast(&ready,1,MPI_INT,0,comm);require(ready==1,"replay receipt write failed");
            }
            const auto& z=dynamic_cast<const Cardio0DAdapter&>(c.model(0));
            const auto& a=dynamic_cast<const Cardio1DAdapter&>(c.model(1));
            const auto& b=dynamic_cast<const EonSimFsiAdapter&>(c.model(2));
            const auto& x=b.exchanges();
            for(const auto& e:x)require(e.time_order==(k==0?1:2),"native high-order startup/continuation contract");
            require(x.size()==2&&x[0].tag==1&&x[1].tag==2&&x[0].volume_before_m3==x[1].volume_before_m3&&
                    x[0].volume_after_m3==x[1].volume_after_m3&&c.time_s()==a.network().time()&&c.time_s()==b.time_s(),
                    "native multi-domain inventory or clocks differ");
            require(z.other_external_inward_m3()==0.,"unexpected external 0D source");
            const auto raw=observe(comm,*mesh,cfg,b);
            require(std::abs(raw[0]-x[0].volume_after_m3)<=1e-12,"independent accepted fluid inventory");
            for(int i=0;i<2;++i)
                require(std::abs(raw[1+2*i]-x[i].area_m2)<=1e-13&&std::abs(raw[2+2*i]-x[i].outward_flow_m3_s)<=1e-12&&raw[5+i]==0.,
                        "independent full cap area, flux or normal displacement");
            Vector p0{r.pressure_pa[0],r.pressure_pa[2]},p1{r.pressure_pa[0],r.pressure_pa[1]},
                   p3{x[0].pressure_pa,x[1].pressure_pa};
            Vector w0{p0[0]*r.inward_volume_m3[0][0],p0[1]*r.inward_volume_m3[0][1]};
            Vector w3{-x[0].outward_pressure_work_j,-x[1].outward_pressure_work_j};
            if(rank==0){
                out<<"{\"scheme\":\""<<scheme<<"\",\"t0\":"<<t<<",\"t1\":"<<c.time_s()<<",\"domains\":{";
                emit_domain(out,"0D",v0,volume0(z),r.inward_volume_m3[0],p0,w0);out<<',';
                emit_domain(out,"1D",v1,a.network().volume(),r.inward_volume_m3[1],p1,a.last_inward_pressure_work_j());out<<',';
                emit_domain(out,"3D",x[0].volume_before_m3,x[0].volume_after_m3,r.inward_volume_m3[2],p3,w3);
                out<<"},\"geometry\":{\"independent_volume_m3\":"<<raw[0]<<",\"ports\":[";
                for(int i=0;i<2;++i){if(i)out<<',';
                    out<<"{\"tag\":"<<i+1<<",\"area_m2\":"<<raw[1+2*i]<<",\"native_area_m2\":"<<x[i].area_m2
                        <<",\"independent_outward_flow_m3_s\":"<<raw[2+2*i]<<",\"native_outward_flow_m3_s\":"<<x[i].outward_flow_m3_s
                        <<",\"max_normal_displacement_m\":"<<raw[5+i]<<'}';}
                out<<"]},\"temporal\":[";
                for(int i=0;i<2;++i){if(i)out<<',';const auto& e=x[i];
                    out<<"{\"id\":"<<i<<",\"time_order\":"<<e.time_order<<",\"evaluation_s\":"<<e.evaluation_s
                        <<",\"stage_pressure_pa\":"<<e.stage_pressure_pa<<",\"stage_outward_flow_m3_s\":"<<e.stage_outward_flow_m3_s
                        <<",\"endpoint_outward_flow_m3_s\":"<<e.outward_flow_m3_s<<",\"integral_rate_m3_s\":"<<e.integral_rate_m3_s
                        <<",\"integral_power_w\":"<<e.integral_power_w<<'}';}
                out<<"]}\n";
                out.flush();if(!out)ready=0;
                std::cout<<"ACCEPTED_0D1D3D "<<k+1<<" time="<<c.time_s()<<" pressures="<<p0[0]<<','<<p1[1]<<','<<p0[1]<<'\n';
            }
            MPI_Bcast(&ready,1,MPI_INT,0,comm);require(ready==1,"ledger write failed");
        }
    }catch(const std::exception& e){std::cerr<<"rank "<<rank<<": "<<e.what()<<'\n';status=1;}
    int code=0;MPI_Allreduce(&status,&code,1,MPI_INT,MPI_MAX,comm);PetscFinalize();return code;
}
