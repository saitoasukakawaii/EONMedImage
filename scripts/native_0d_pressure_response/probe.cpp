#include <eoncardiocoupling/cardio0d_adapter.hpp>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <locale>
#include <numeric>
#include <stdexcept>
#include <string>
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
        const auto fixture=YAML::LoadFile(argv[1]);
        const auto cfg=config(fixture);
        const double max_h=fixture["max_0d_substep_s"].as<double>();
        const auto raw=read(argv[2]);
        const std::vector<std::string> names{"upstream","downstream"};
        Cardio0DAdapter source(cfg,names,max_h);
        source.restore_checkpoint(raw);
        require(source.checkpoint()==raw,"source roundtrip differs");
        std::ifstream in(argv[3]);in.imbue(std::locale::classic());
        double t,h;Vector p(2);
        require(bool(in>>t>>h>>p[0]>>p[1]),"truncated pressure command");
        in>>std::ws;require(in.eof(),"trailing pressure command");
        source.validate_checkpoint_time(t);
        const double end=t+h;
        require(std::isfinite(h)&&h>0&&std::isfinite(end)&&end>t&&
                std::isfinite(p[0])&&std::isfinite(p[1]),"invalid pressure command");
        const double slack=8*std::numeric_limits<double>::epsilon()*std::max({std::abs(t),std::abs(end),max_h});
        const double count=std::max(1.,std::ceil((end-t-slack)/max_h));
        require(slack<=1e-6*max_h&&std::isfinite(count)&&count<=1000000,"invalid native substep count");
        const auto n=static_cast<std::size_t>(count);
        const auto dest=fs::path(argv[4]);
        require(fs::create_directory(dest),"refuse overwrite");
        Cardio0DAdapter full(cfg,names,max_h);full.restore_checkpoint(raw);
        Vector inward;
        try{inward=full.advance(t,h,p);}
        catch(const TrialFailure& e){
            require(full.checkpoint()==raw&&source.checkpoint()==raw,"rejected native trial mutated source");
            write(dest/"receipt.json","{\"state\":\"NATIVE_TRIAL_REJECTED\",\"source_unchanged\":true}\n");
            std::cerr<<e.what()<<'\n';
            return 0;
        }
        full.validate_checkpoint_time(end);
        require(inward.size()==2&&std::isfinite(inward[0])&&std::isfinite(inward[1])&&
                full.other_external_inward_m3()==0.,"invalid native macrostep flux");
        const auto final=full.checkpoint();
        write(dest/"macro-final.txt",final);

        // Re-run only these NEW isolated 0D arms on a disposable clone, exposing
        // every native BE endpoint at the identical macrostep subdivision.
        Cardio0DAdapter trace(cfg,names,max_h);trace.restore_checkpoint(raw);
        double previous=t;
        Vector sum(2,0.);
        for(std::size_t k=0;k<n;++k){
            const double next=(k+1==n)?end:t+(end-t)*(static_cast<double>(k+1)/static_cast<double>(n));
            const double dt=next-previous;
            require(dt>0&&dt<=max_h+slack&&previous+dt==next,"trace clock mismatch");
            const auto q=trace.advance(previous,dt,p);
            trace.validate_checkpoint_time(next);
            require(q.size()==2&&std::isfinite(q[0])&&std::isfinite(q[1]),"invalid trace flux");
            for(std::size_t j=0;j<2;++j)sum[j]+=q[j];
            write(dest/("step-"+std::to_string(k+1)+".txt"),trace.checkpoint());
            previous=next;
        }
        require(trace.checkpoint()==final&&source.checkpoint()==raw&&
                trace.other_external_inward_m3()==0.,"trace/macro endpoint or source differs");
        for(std::size_t j=0;j<2;++j)
            require(std::abs(sum[j]-inward[j])<=1e-18+1e-9*std::max(std::abs(sum[j]),std::abs(inward[j])),
                    "trace/macro integrated flux differs");
        full.restore_checkpoint(raw);trace.restore_checkpoint(raw);
        require(full.checkpoint()==raw&&trace.checkpoint()==raw,"native rollback differs");
        std::ofstream out(dest/"receipt.json");out.imbue(std::locale::classic());
        out<<std::setprecision(17)<<"{\"state\":\"ACCEPTED\",\"start_s\":"<<t
           <<",\"duration_s\":"<<h<<",\"end_s\":"<<end<<",\"substeps\":"<<n
           <<",\"pressure_pa\":["<<p[0]<<","<<p[1]<<"],\"native_inward_m3\":["
           <<inward[0]<<","<<inward[1]<<"],\"trace_inward_m3\":["<<sum[0]<<","<<sum[1]
           <<"],\"source_unchanged\":true,\"rollback_exact\":true,\"trace_endpoint_exact\":true}\n";
        out.close();require(bool(out),"cannot write receipt");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
