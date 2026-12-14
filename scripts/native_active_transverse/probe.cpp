#include <eoncardiocoupling/cardio0d_adapter.hpp>
#include <eoncardiocoupling/cardio1d_adapter.hpp>
#include <eoncardiocoupling/eonsim_fsi_adapter.hpp>
#include <eonsim/fsi_domains.hpp>
#include <eonsim/checkpoint.hpp>
#include <array>
#include <cstdint>
#include <limits>
#include <set>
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
    Config c;const double period=f["period_s"].as<double>();c.hr=60./period;
    auto pressure=[&](const char* name,double p){Node n;n.name=name;n.activation=Activation::pressure;n.pext=p/pa_per_mmhg;c.nodes.push_back(n);};
    auto storage=[&](const char* name,const YAML::Node& s,bool active){
        Node n;n.name=name;
        const double C=s["compliance_m3_pa"].as<double>(),V=s["reference_volume_m3"].as<double>(),p=s["initial_pressure_pa"].as<double>();
        require(C>0&&V>0&&p>0&&std::isfinite(C+V+p),"positive synthetic storage data");
        n.ep=1./(C*pa_per_mmhg*1e6);n.v0=V*1e6;n.vinit=n.v0+C*p*1e6;
        if(active){
            n.activation=Activation::cosine;
            n.ea=n.ep*s["active_to_passive_elastance_ratio"].as<double>();
            n.start=s["onset_s"].as<double>();n.rise=s["rise_s"].as<double>();n.fall=s["fall_s"].as<double>();
            require(n.ea>0&&n.start>0&&n.start+n.rise+n.fall<period,"explicit non-wrapping active pulse");
        }
        c.nodes.push_back(n);
    };
    pressure("upstream",f["arterial"]["initial_pressure_pa"].as<double>());
    pressure("downstream",f["venous"]["initial_pressure_pa"].as<double>());
    storage("ventricle",f["pump"],true);storage("arterial",f["arterial"],false);storage("venous",f["venous"],false);
    auto R=[&](const char* name,const char* a,const char* b,const char* key,bool valve=false){
        Branch x;x.name=name;x.from=a;x.to=b;x.r=f[key].as<double>()*1e-6/pa_per_mmhg;x.valve=valve;
        require(std::isfinite(x.r)&&x.r>0,"positive explicit resistance");c.branches.push_back(x);
    };
    R("proximal","arterial","upstream","proximal_resistance_pa_s_m3");
    R("distal","downstream","venous","distal_resistance_pa_s_m3");
    R("mitral","venous","ventricle","mitral_resistance_pa_s_m3",true);
    R("aortic","ventricle","arterial","aortic_resistance_pa_s_m3",true);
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
// Stable owned-node phase observer. Rank-local field ordering is not an
// anatomical identity; use global node IDs and read the accepted HDF5 state.
struct PhaseWriter {
    std::ofstream stream;
    std::vector<std::string> names;
    int rank,ranks;
    explicit PhaseWriter(const fs::path& root,int r,int n):rank(r),ranks(n){
        stream.open(root/("state_rank"+std::to_string(rank)+".jsonl"));
        if(!stream)throw std::runtime_error("phase state output failed");
        stream<<std::setprecision(17);
    }
    void write(const Coupler& c,const eonsim::MeshPartition& mesh,const eonsim::Config& cfg,
               const Vector& mean_flow,int phase_index){
        using Layout=eonsim::Tet4Elastic;
        Vector values;std::vector<std::string> labels;
        auto put=[&](const std::string& name,double x){
            require(std::isfinite(x),"nonfinite phase state");
            labels.push_back(name);values.push_back(x);
        };
        auto series=[&](const std::string& name,const auto& v,double scale){
            for(std::size_t i=0;i<v.size();++i)put(name+std::to_string(i),scale*v[i]);
        };
        if(rank==0){
            const auto& z=dynamic_cast<const Cardio0DAdapter&>(c.model(0)).state();
            series("0d.p.",z.p,pa_per_mmhg);series("0d.v.",z.v,m3_per_ml);series("0d.q.",z.q,m3_per_ml);
            series("0d.motion.",z.motion,1.);series("0d.ppc.",z.ppc,pa_per_mmhg);
            const auto& one=dynamic_cast<const Cardio1DAdapter&>(c.model(1));
            for(const auto& v:one.network().committedFields()){
                series("1d."+v.label+".area.",v.area,1.);series("1d."+v.label+".flow.",v.flow,1.);
                series("1d."+v.label+".history.",v.previousArea,1.);
                require(std::all_of(v.area.begin(),v.area.end(),[](double a){return a>0;}),"positive 1D phase area");
            }
            series("junction.p.",c.pressure_pa(),1.);series("port.mean_q.",mean_flow,1.);
        }
        const auto& b=dynamic_cast<const EonSimFsiAdapter&>(c.model(2));
        const auto sig=eonsim::fsi_external_checkpoint_signature(mesh,cfg,std::vector<int>{1,2});
        const auto cp=eonsim::read_checkpoint(b.checkpoint_directory(),mesh,sig,
            {{"physical",mesh.nodes.size()*Layout::components},{"solid_displacement",mesh.nodes.size()*3},{"rigid",2}});
        require(cp.time==c.time_s()&&cp.step==b.accepted_step(),"phase checkpoint clock");
        const auto& a=cp.fields.at("physical");const auto& d=cp.fields.at("solid_displacement");
        if(rank==0)series("3d.rigid.",cp.fields.at("rigid"),1.);
        for(std::size_t n=0;n<mesh.owned_nodes;++n){
            const auto prefix="3d.node."+std::to_string(mesh.nodes[n].global_id)+".";
            for(int j=0;j<Layout::components;++j)put(prefix+"physical."+std::to_string(j),a[Layout::dof(n,j)]);
            for(int j=0;j<3;++j)put(prefix+"solid_d."+std::to_string(j),d[n*3+j]);
        }
        if(names.empty()){
            names=labels;
            stream<<"{\"rank\":"<<rank<<",\"ranks\":"<<ranks<<",\"global_nodes\":"<<mesh.global_nodes<<",\"channels\":[";
            for(std::size_t i=0;i<names.size();++i){if(i)stream<<',';stream<<'"'<<names[i]<<'"';}stream<<"]}\n";
        }else require(names==labels,"phase state channel identity changed");
        stream<<"{\"phase_index\":"<<phase_index<<",\"time_s\":"<<c.time_s()<<",\"values\":[";
        for(std::size_t i=0;i<values.size();++i){if(i)stream<<',';stream<<values[i];}stream<<"]}\n";
        stream.flush();require(bool(stream),"phase state write failed");
    }
};

// Separate multi-mode research driver based on the qualified single-mode
// probe. Do not change the previously validated axial-only executable.
static void snapshot(const fs::path& dest,const Coupler& c,const fs::path& work){
    require(fs::create_directory(dest),"refuse overwrite snapshot");
    const auto& f=dynamic_cast<const EonSimFsiAdapter&>(c.model(2));
    const auto relative=f.checkpoint_directory().lexically_relative(work);
    require(!relative.empty()&&!relative.is_absolute(),"invalid generation path");
    std::ofstream meta(dest/"snapshot.json"),outer(dest/"outer.txt"),
                  z(dest/"model0.txt"),one(dest/"model1.txt");
    meta<<std::setprecision(17)<<"{\"time_s\":"<<c.time_s()<<",\"step\":"<<f.accepted_step()
        <<",\"generation\":"<<std::quoted(relative.generic_string())<<",\"pressure_pa\":[";
    for(std::size_t i=0;i<c.pressure_pa().size();++i){if(i)meta<<',';meta<<c.pressure_pa()[i];}
    meta<<"]}\n";
    c.save_checkpoint(outer);
    z<<c.model(0).checkpoint();one<<c.model(1).checkpoint();
    meta.close();outer.close();z.close();one.close();
    require(meta&&outer&&z&&one,"snapshot output failed");
}
int main(int argc,char** argv){
    // root, original outer checkpoint, scratch workspace, new output,
    // one new phase, rate amplitude, and named independent/mixed mode.
    if(argc!=8)return 2;
    const auto root=fs::absolute(argv[1]),previous=fs::absolute(argv[2]),
               work=fs::absolute(argv[3]),result=fs::absolute(argv[4]);
    int count=0;double omega=0.;
    const std::string mode=argv[7];
    std::array<double,3> direction{};
    if(mode=="stretch")direction={0.,1.,0.};
    else if(mode=="shear")direction={0.,0.,1.};
    else if(mode=="mixed")direction={1.,1.,1.};
    else return 2;
    try{
        std::size_t n=0;const std::string c=argv[5],w=argv[6];
        count=std::stoi(c,&n);require(n==c.size()&&count==1,"one new phase required");
        omega=std::stod(w,&n);require(n==w.size()&&std::isfinite(omega)&&omega>0.&&omega<=.003,"invalid impulse");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 2;
    MPI_Comm comm=PETSC_COMM_WORLD;int rank=0,size=0,status=0;
    MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
    try{
        require(size==1,"initial native fork qualification is single rank only");
        auto f=YAML::LoadFile((root/"fixture.json").string());
        require(f["schema"].as<std::string>()=="eonmedimage.synthetic-native-0d1d3d"&&f["reviewed"].as<bool>()&&f["nonoverlapping"].as<bool>(),"explicit synthetic fixture required");
        auto cfg=eonsim::read_config(root/"ale/case.yaml");
        auto geometry=YAML::LoadFile((root/"ale/ports.json").string());
        require(geometry["geometry_and_tags_unchanged"].as<bool>()&&geometry["runtime_external_normal_axes"]["1"].as<int>()==0&&
                geometry["runtime_external_normal_axes"]["2"].as<int>()==0,"explicit full cap geometry policy");
        cfg.fsi.external_normal_axes={{1,0},{2,0}};
        // Runtime-only physical support: explicit review, never infer from
        // a segmentation or silently change the existing normal foundation.
        if(f["circumferential_support"]){
#ifdef MEDIMG_CIRCUMFERENTIAL_SUPPORT
            const auto spec=f["circumferential_support"];
            require(spec["reviewed"].as<bool>()&&spec["tag"].as<int>()==14&&spec["axis"].as<int>()==0,
                    "explicit reviewed axial circumferential support required");
            const auto center=spec["center_lps_m"].as<std::vector<double>>();
            eonsim::FsiConfig::CircumferentialSupport support;
            support.axis=spec["axis"].as<int>();
            support.stiffness=spec["stiffness_pa_m"].as<double>();support.damping=spec["damping_pa_s_m"].as<double>();
            require(center.size()==3&&std::all_of(center.begin(),center.end(),[](double v){return std::isfinite(v);})&&
                    std::isfinite(support.stiffness)&&support.stiffness>0&&std::isfinite(support.damping)&&support.damping>=0,
                    "invalid circumferential support parameters");
            std::copy(center.begin(),center.end(),support.center.begin());
            cfg.fsi.external_circumferential_supports.emplace(14,support);
#else
            throw std::invalid_argument("reviewed circumferential support requires the pinned optional native overlay");
#endif
        }
        auto one=std::make_unique<eon::cardio1d::CoupledNetwork>(YAML::LoadFile((root/"native/cardio1d.yaml").string()));
        require(one->ports().size()==2&&one->ports()[0].node==1&&one->ports()[1].node==2&&
                one->ports()[0].end==eon::cardio1d::End::inlet&&one->ports()[1].end==eon::cardio1d::End::outlet,"native 1D port ordering");
        auto cross=YAML::LoadFile((root/"crosswalk.json").string());
        require(cross["ports"].size()==1&&cross["ports"][0]["native_node"].as<int>()==2&&
                cross["ports"][0]["mesh_tag"].as<int>()==1&&cross["ports"][0]["mesh_outward_to_native_outward_sign"].as<int>()==-1,
                "reviewed adjacent port crosswalk");

        require(fs::is_directory(work)&&fs::is_directory(work/"trials"),"prior immutable generation required");
        require(fs::create_directory(result),"refuse overwrite probe output");
        const auto partition=work/"partition";
        if(!fs::exists(partition)){
            const auto m=eonsim::read_fsi_domains(cfg.mesh,cfg.fsi.domains);
            eonsim::prepare_partitions(m,1,partition);
        }
        auto mesh=std::make_shared<const eonsim::MeshPartition>(eonsim::read_partition(partition,0,1));
        const double period=f["period_s"].as<double>();
        const int phases=f["phases"].as<int>(),cycles=f["cycles"].as<int>();
        require(period==.8&&phases>=64&&phases<=512&&cycles>=3&&cycles<=12&&
                (count==1||count==phases),"bounded new window or exactly one period required");
        std::vector<std::unique_ptr<Model>> models;
        models.push_back(std::make_unique<Cardio0DAdapter>(zero_config(f),std::vector<std::string>{"upstream","downstream"},f["max_0d_substep_s"].as<double>()));
        models.push_back(std::make_unique<Cardio1DAdapter>(std::move(one),.5));
        models.push_back(std::make_unique<EonSimFsiAdapter>(comm,mesh,cfg,std::vector<int>{1,2},work/"trials"));
        Coupler base(std::move(models),{{"0D_to_1D",{{0,0},{1,0}},.5},
                                  {"1D_to_3D",{{1,1},{2,0}},.5},
                                  {"3D_to_0D",{{2,1},{0,1}},.25}});
        std::ifstream in(previous,std::ios::binary);require(bool(in),"missing source outer checkpoint");
        base.load_checkpoint(in);
        const auto& native=dynamic_cast<const EonSimFsiAdapter&>(base.model(2));
        const int first=static_cast<int>(std::llround(base.time_s()/period*phases));
        require(first>0&&first+count<=cycles*phases&&base.time_s()==period*(static_cast<double>(first)/phases),
                "source clock must be a complete phase with remaining horizon");
        if(count==phases)require(first%phases==0,"period probe requires beat-boundary source");
        snapshot(result/"source",base,work);
        {
            std::ofstream out(result/"probe.json");out<<std::setprecision(17)
                <<"{\"first_phase\":"<<first<<",\"phase_count\":"<<count<<",\"phases\":"<<phases
                <<",\"period_s\":"<<period<<",\"omega_rad_s\":"<<omega<<",\"mode\":"<<std::quoted(mode)<<",\"node_ids\":[";
            for(std::size_t i=0;i<mesh->nodes.size();++i){if(i)out<<',';out<<mesh->nodes[i].global_id;}
            out<<"]}\n";out.close();require(bool(out),"probe metadata write failed");
        }
        Options o;o.pressure_scale_pa=1.;o.flow_scale_m3_s=1e-7;o.abs_flow_tol=1e-12;
        o.rel_flow_tol=1e-9;o.fd_relative_step=1e-3;o.parallel_models=1;
        for(const auto& arm:std::vector<std::pair<std::string,double>>{{"plus",omega},{"minus",-omega},{"plus-half",omega/2},{"minus-half",-omega/2}}){
            auto c=base.fork_with_replacement(2,native.fork_transverse_velocity(
                arm.second*direction[0],arm.second*direction[1],arm.second*direction[2]));
            const auto dest=result/arm.first;require(fs::create_directory(dest),"arm already exists");
            snapshot(dest/"initial",c,work);
            PhaseWriter writer(dest,0,1);
            std::ofstream out(dest/"ledger.jsonl");out<<std::setprecision(17);
            for(int k=first;k<first+count;++k){
                const double t=c.time_s(),target=period*(static_cast<double>(k+1)/phases),h=target-t;
                require(h>0.,"invalid fixed perturbation phase");
                const double v0=volume0(dynamic_cast<const Cardio0DAdapter&>(c.model(0)));
                const double v1=dynamic_cast<const Cardio1DAdapter&>(c.model(1)).network().volume();
                auto r=c.step(h,o);
                require(r.end_s==target&&c.time_s()==target&&r.rejected_steps==0,"perturbation window not accepted on frozen grid");
                for(const auto residual:r.junction_volume_residual_m3)
                    require(std::isfinite(residual)&&std::abs(residual)<=5e-13,"perturbation junction volume mismatch");
                Vector volumes;for(const auto& vv:r.inward_volume_m3)for(double v:vv)volumes.push_back(v/h);
                require(volumes.size()==6,"native probe port count");
                const auto& z=dynamic_cast<const Cardio0DAdapter&>(c.model(0));
                const auto& a=dynamic_cast<const Cardio1DAdapter&>(c.model(1));
                const auto& b=dynamic_cast<const EonSimFsiAdapter&>(c.model(2));
                const auto& x=b.exchanges();
                require(x.size()==2&&x[0].tag==1&&x[1].tag==2&&x[0].volume_before_m3==x[1].volume_before_m3&&
                        x[0].volume_after_m3==x[1].volume_after_m3&&c.time_s()==a.network().time()&&c.time_s()==b.time_s(),
                        "native probe clock/inventory mismatch");
                require(z.other_external_inward_m3()==0.,"unexpected 0D source");
                const auto raw=observe(comm,*mesh,cfg,b);
                require(std::abs(raw[0]-x[0].volume_after_m3)<=1e-12,"probe fluid inventory mismatch");
                for(int i=0;i<2;++i)
                    require(std::abs(raw[1+2*i]-x[i].area_m2)<=1e-13&&std::abs(raw[2+2*i]-x[i].outward_flow_m3_s)<=1e-12&&raw[5+i]==0.,
                            "probe cap area/flow/constraint mismatch");
                Vector p0{r.pressure_pa[0],r.pressure_pa[2]},p1{r.pressure_pa[0],r.pressure_pa[1]},p3{x[0].pressure_pa,x[1].pressure_pa};
                Vector w0{p0[0]*r.inward_volume_m3[0][0],p0[1]*r.inward_volume_m3[0][1]},
                       w3{-x[0].outward_pressure_work_j,-x[1].outward_pressure_work_j};
                out<<"{\"phase_index\":"<<k+1<<",\"t0\":"<<t<<",\"t1\":"<<target<<",\"rejected\":0,\"domains\":{";
                emit_domain(out,"0D",v0,volume0(z),r.inward_volume_m3[0],p0,w0);out<<',';
                emit_domain(out,"1D",v1,a.network().volume(),r.inward_volume_m3[1],p1,a.last_inward_pressure_work_j());out<<',';
                emit_domain(out,"3D",x[0].volume_before_m3,x[0].volume_after_m3,r.inward_volume_m3[2],p3,w3);
                out<<"}}\n";out.flush();require(bool(out),"probe ledger write failed");
                writer.write(c,*mesh,cfg,volumes,k+1);
            }
            snapshot(dest/"final",c,work);
        }
        snapshot(result/"source-after",base,work);
    }catch(const std::exception& e){std::cerr<<"native perturbation probe: "<<e.what()<<'\n';status=1;}
    PetscFinalize();return status;
}
