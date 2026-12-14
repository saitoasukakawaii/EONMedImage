#include <eoncardiocoupling/cardio0d_adapter.hpp>
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
using namespace eon::cardio::coupling;
namespace fs=std::filesystem;
static void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
static std::string read(const fs::path& p){
    std::ifstream in(p,std::ios::binary);require(bool(in),"missing source");
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
static void write(const fs::path& p,const std::string& s){
    std::ofstream out(p,std::ios::binary);out<<s;out.close();require(bool(out),"cannot write evidence");
}
// Exact reviewed synthetic ring construction, as in native_active_multiscale.
static eon::cardio::Config config(const YAML::Node& f){
    using namespace eon::cardio;
    Config c;const double period=f["period_s"].as<double>();c.hr=60./period;
    auto pressure=[&](const char* name,double p){Node n;n.name=name;n.activation=Activation::pressure;n.pext=p/pa_per_mmhg;c.nodes.push_back(n);};
    auto storage=[&](const char* name,const YAML::Node& s,bool active){
        Node n;n.name=name;
        const double C=s["compliance_m3_pa"].as<double>(),V=s["reference_volume_m3"].as<double>(),p=s["initial_pressure_pa"].as<double>();
        require(C>0&&V>0&&p>0&&std::isfinite(C+V+p),"positive synthetic storage data");
        n.ep=1./(C*pa_per_mmhg*1e6);n.v0=V*1e6;n.vinit=n.v0+C*p*1e6;
        if(active){
            n.activation=Activation::cosine;n.ea=n.ep*s["active_to_passive_elastance_ratio"].as<double>();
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
        require(std::isfinite(x.r)&&x.r>0,"positive resistance");c.branches.push_back(x);
    };
    R("proximal","arterial","upstream","proximal_resistance_pa_s_m3");
    R("distal","downstream","venous","distal_resistance_pa_s_m3");
    R("mitral","venous","ventricle","mitral_resistance_pa_s_m3",true);
    R("aortic","ventricle","arterial","aortic_resistance_pa_s_m3",true);
    return c;
}
static double volume(const Cardio0DAdapter& z){
    return m3_per_ml*std::accumulate(z.state().v.begin(),z.state().v.end(),0.);
}
int main(int argc,char** argv){
    if(argc!=5)return 2;
    try{
        const auto f=YAML::LoadFile(argv[1]);const auto cfg=config(f);
        const double max_h=f["max_0d_substep_s"].as<double>();
        const auto raw=read(argv[2]);
        const std::vector<std::string> ports{"upstream","downstream"};
        Cardio0DAdapter source(cfg,ports,max_h);
        source.restore_checkpoint(raw);
        require(source.checkpoint()==raw,"source roundtrip differs");
        std::ifstream in(argv[3]);double t,p0,p1;Vector v(3);
        require(bool(in>>t>>p0>>p1>>v[0]>>v[1]>>v[2]),"truncated candidate");
        in>>std::ws;require(in.eof(),"trailing candidate");
        source.validate_checkpoint_time(t);
        require(std::isfinite(p0)&&std::isfinite(p1)&&
                std::abs(source.state().p[0]*pa_per_mmhg-p0)<1e-9&&
                std::abs(source.state().p[1]*pa_per_mmhg-p1)<1e-9,"wrong source pressure");
        auto reject=[&](const Vector& bad){
            bool failed=false;
            try{auto unexpected=source.forkElasticStorage(bad);}
            catch(const std::invalid_argument&){failed=true;}
            require(failed&&source.checkpoint()==raw,"negative fork accepted or source changed");
        };
        reject(Vector{v[0],v[1]});
        auto bad=v;bad[0]=-1.;reject(bad);
        bad=v;bad[0]*=1.001;reject(bad);
        bad=v;bad[0]=std::numeric_limits<double>::infinity();reject(bad);
        auto fork=source.forkElasticStorage(v);
        fork->validate_checkpoint_time(t);
        require(source.checkpoint()==raw,"source changed by fork");
        const auto cp=fork->checkpoint();
        Cardio0DAdapter replay(cfg,ports,max_h);
        replay.restore_checkpoint(cp);
        require(replay.checkpoint()==cp,"fork roundtrip differs");
        const double before=volume(replay),h=.1*max_h;
        const auto inward=replay.advance(t,h,{p0,p1});
        const double after=volume(replay);
        replay.validate_checkpoint_time(t+h);
        require(inward.size()==2&&std::isfinite(inward[0])&&std::isfinite(inward[1])&&
                replay.other_external_inward_m3()==0.&&
                std::abs(after-before-inward[0]-inward[1])<=1e-16+1e-10*before,
                "isolated 0D trial balance failure");
        const auto final=replay.checkpoint();
        // The adapter is advanced on a disposable clone: restore the accepted
        // fork exactly, rather than pretending the historic ledger was replayed.
        replay.restore_checkpoint(cp);
        require(replay.checkpoint()==cp&&fork->checkpoint()==cp&&source.checkpoint()==raw,
                "rollback or source identity failed");
        const auto dest=fs::path(argv[4]);require(fs::create_directory(dest),"refuse overwrite");
        write(dest/"fork.txt",cp);write(dest/"trial-final.txt",final);
        std::ofstream report(dest/"trial.json");
        report<<std::setprecision(17)
              <<"{\"start_s\":"<<t<<",\"end_s\":"<<t+h
              <<",\"volume_before_m3\":"<<before<<",\"volume_after_m3\":"<<after
              <<",\"inward_m3\":["<<inward[0]<<","<<inward[1]<<"]"
              <<",\"source_and_fork_unchanged\":true,\"native_restore_exact\":true,\"rollback_exact\":true}\n";
        report.close();require(bool(report),"cannot write trial receipt");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
