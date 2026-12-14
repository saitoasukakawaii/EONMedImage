#include <eoncardiocoupling/eonsim_fsi_adapter.hpp>
#include <eonsim/fsi_domains.hpp>
#include <petscsys.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
using namespace eon::cardio::coupling;
namespace fs=std::filesystem;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}

int main(int argc,char** argv){
    if(argc!=5)return 2;
    const auto candidate_path=fs::absolute(argv[4]);
    const auto root=fs::absolute(argv[1]),work=fs::absolute(argv[2]),dest=fs::absolute(argv[3]);
    if(PetscInitialize(&argc,&argv,nullptr,nullptr))return 2;
    MPI_Comm comm=PETSC_COMM_WORLD;
    int ranks=0,status=0;MPI_Comm_size(comm,&ranks);
    try{
        require(ranks==1,"reviewed source requires one rank");
        require(fs::is_directory(work/"trials")&&fs::create_directory(dest),"new pressure output required");
        const auto f=YAML::LoadFile((root/"fixture.json").string());
        require(f["schema"].as<std::string>()=="eonmedimage.synthetic-native-0d1d3d"&&
                f["reviewed"].as<bool>()&&f["nonoverlapping"].as<bool>(),"reviewed synthetic fixture only");
        auto cfg=eonsim::read_config(root/"ale/case.yaml");
        const auto geometry=YAML::LoadFile((root/"ale/ports.json").string());
        require(geometry["geometry_and_tags_unchanged"].as<bool>()&&
                geometry["runtime_external_normal_axes"]["1"].as<int>()==0&&
                geometry["runtime_external_normal_axes"]["2"].as<int>()==0,"full Cartesian caps required");
        cfg.fsi.external_normal_axes={{1,0},{2,0}};
        if(f["circumferential_support"]){
            const auto spec=f["circumferential_support"];
            require(spec["reviewed"].as<bool>()&&spec["tag"].as<int>()==14&&spec["axis"].as<int>()==0,
                    "reviewed circumferential support required");
            const auto center=spec["center_lps_m"].as<std::vector<double>>();
            eonsim::FsiConfig::CircumferentialSupport support;
            support.axis=0;support.stiffness=spec["stiffness_pa_m"].as<double>();
            support.damping=spec["damping_pa_s_m"].as<double>();
            require(center.size()==3&&std::all_of(center.begin(),center.end(),[](double x){return std::isfinite(x);})&&
                    std::isfinite(support.stiffness)&&support.stiffness>0&&
                    std::isfinite(support.damping)&&support.damping>=0,"invalid support parameters");
            std::copy(center.begin(),center.end(),support.center.begin());
            cfg.fsi.external_circumferential_supports.emplace(14,support);
        }
        const auto partition=work/"partition";
        require(!fs::exists(partition),"new partition required");
        eonsim::prepare_partitions(eonsim::read_fsi_domains(cfg.mesh,cfg.fsi.domains),1,partition);
        auto mesh=std::make_shared<const eonsim::MeshPartition>(eonsim::read_partition(partition,0,1));
        EonSimFsiAdapter source(comm,mesh,cfg,std::vector<int>{1,2},work/"trials");
        std::ifstream state(work/"pressure-source.txt",std::ios::binary);
        require(bool(state),"missing source payload");
        const std::string payload((std::istreambuf_iterator<char>(state)),std::istreambuf_iterator<char>());
        source.restore_checkpoint(payload);
        double t=0.,h=0.,p0=0.,p1=0.;
        std::ifstream command(work/"pressure-command.txt");
        require(bool(command>>t>>h>>p0>>p1),"invalid pressure command");
        command>>std::ws;
        require(command.eof()&&std::isfinite(t)&&std::isfinite(h)&&h>0&&
                std::isfinite(p0)&&std::isfinite(p1)&&source.time_s()==t&&source.accepted_step()==1,
                "wrong retained clock or pressure");
        const auto original=source.checkpoint();
        require(source.exchanges().size()==2&&source.exchanges()[0].pressure_pa==p0&&
                source.exchanges()[1].pressure_pa==p1,"held source pressure mismatch");
        const auto source_generation=source.checkpoint_directory();
        std::ofstream meta(dest/"node_ids.txt");
        for(const auto& n:mesh->nodes)meta<<n.global_id<<'\n';
        meta.close();require(bool(meta),"node identity output failed");
        std::ofstream out(dest/"trials.jsonl");out<<std::setprecision(17);
        std::ifstream candidate(candidate_path);double c0=0.,c1=0.;
        require(bool(candidate>>c0>>c1),"missing new candidate pressure");
        candidate>>std::ws;
        require(candidate.eof()&&std::isfinite(c0)&&std::isfinite(c1),"invalid candidate pressure");
        struct Arm{std::string name;};
        const std::vector<Arm> arms{{"candidate"}};
        for(const auto& arm:arms){
            Vector p{c0,c1};
            auto trial=source.clone();
            auto& fsi=dynamic_cast<EonSimFsiAdapter&>(*trial);
            require(fsi.checkpoint()==original,"clone source differs");
            out<<"{\"arm\":"<<std::quoted(arm.name)<<",\"start_s\":"<<t<<",\"duration_s\":"<<h
               <<",\"pressure_pa\":["<<p[0]<<','<<p[1]<<']';
            try{
                const auto v=fsi.advance(t,h,p);
                const auto& x=fsi.exchanges();
                require(x.size()==2&&v.size()==2&&fsi.time_s()==t+h&&fsi.accepted_step()==2&&
                        fsi.checkpoint_directory()!=source_generation,"isolated trial did not advance correctly");
                const auto relative=fsi.checkpoint_directory().lexically_relative(work);
                out<<",\"state\":\"ACCEPTED\",\"generation\":"<<std::quoted(relative.generic_string())
                   <<",\"ports\":[";
                for(int i=0;i<2;++i){
                    if(i)out<<',';
                    out<<"{\"tag\":"<<x[i].tag<<",\"area_m2\":"<<x[i].area_m2
                       <<",\"outward_flow_m3_s\":"<<x[i].outward_flow_m3_s
                       <<",\"inward_volume_m3\":"<<v[i]
                       <<",\"outward_work_j\":"<<x[i].outward_pressure_work_j
                       <<",\"volume_before_m3\":"<<x[i].volume_before_m3
                       <<",\"volume_after_m3\":"<<x[i].volume_after_m3<<'}';
                }
                out<<']';
                std::ofstream endpoint(dest/"endpoint.txt",std::ios::binary);
                endpoint<<fsi.checkpoint();endpoint.close();require(bool(endpoint),"cannot save native endpoint descriptor");
            }catch(const TrialFailure& error){
                require(fsi.checkpoint()==original,"failed trial changed accepted descriptor");
                std::cerr<<arm.name<<": "<<error.what()<<'\n';
                out<<",\"state\":\"NATIVE_TRIAL_REJECTED\"";
            }
            require(source.checkpoint()==original&&source.checkpoint_directory()==source_generation,
                    "source mutated during pressure trial");
            out<<"}\n";out.flush();require(bool(out),"trial receipt write failed");
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';status=1;}
    PetscFinalize();return status;
}
