#include <eoncardio1d/Cardio0DBridge.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <cmath>
#include <stdexcept>
using namespace eon::cardio1d;
int main(int argc,char** argv)try {
    if(argc!=3)throw std::runtime_error("case directory and new CSV required");
    namespace fs=std::filesystem;
    fs::path root(argv[1]);auto cfg=eon::cardio::load_config(root/"cardio0d.json");
    CoupledNetwork one(YAML::LoadFile((root/"cardio1d.yaml").string()));
    auto doc=YAML::LoadFile((root/"bindings.json").string());
    std::vector<JunctionBinding> bindings;
    for(auto x:doc["bindings"]) bindings.push_back({x["native_node"].as<size_t>(),x["node0d"].as<std::string>()});
    Cardio0DBridge zero(cfg,one.ports(),bindings);
    std::vector<size_t> nodes;
    for(auto p:one.ports()){
        auto b=std::find_if(bindings.begin(),bindings.end(),[&](auto a){return a.port==p.node;});
        auto n=std::find_if(cfg.nodes.begin(),cfg.nodes.end(),[&](auto a){return a.name==b->node0d;});
        if(n==cfg.nodes.end())throw std::runtime_error("missing native binding");
        nodes.push_back(n-cfg.nodes.begin());
    }
    if(fs::exists(argv[2]))throw std::runtime_error("refuse overwrite");
    std::ofstream f(argv[2]);f<<std::setprecision(17)<<"window,node,t0,t1,v1_before,v1_after,v0_before,v0_after,v1_out,v0_in,p1_pa,p0_pa,w1_out,w0_in\n";
    Vector guess(nodes.size(),0.); const double total=one.volume()+zero.volume();double maxq=0;
    for(int k=1;k<=24;++k){
        double t=one.time(),v1=one.volume(),v0=zero.volume(),dt=std::min(.00025,1.1*one.maxDt());
        auto step=advanceClosedLoop(one,zero,dt,guess,Vector(nodes.size(),1e-7),Vector(nodes.size(),1e4),.5,1e-9,1e-12);
        guess=step.nonlinear.x;
        if(one.time()!=zero.time()||std::abs(one.volume()+zero.volume()-total)>1e-12)throw std::runtime_error("accepted native storage mismatch");
        for(size_t i=0;i<nodes.size();++i){
            auto& port=step.distributed.ports[i];
            const auto& state=zero.state(); auto name=cfg.nodes[nodes[i]].name;
            double flow=0;
            for(size_t b=0;b<cfg.branches.size();++b){
                if(cfg.branches[b].from==name)flow+=state.q[b];
                if(cfg.branches[b].to==name)flow-=state.q[b];
            }
            double vin=dt*flow*1e-6,p0=pressureToSI(state.p[nodes[i]]);
            maxq=std::max(maxq,std::abs(flow*1e-6));
            f<<k<<','<<port.node<<','<<t<<','<<one.time()<<','<<v1<<','<<one.volume()<<','<<v0<<','<<zero.volume()<<','
              <<port.outwardVolume<<','<<vin<<','<<port.meanPressure<<','<<p0<<','<<port.outwardPressureWork<<','<<p0*vin<<'\n';
        }
    }
    f.close();if(!f||maxq<=1e-12)throw std::runtime_error("missing nonzero exchange or write failure");
    std::cout<<std::setprecision(17)<<"NATIVE_0D1D_PASS time="<<one.time()<<" max_flow="<<maxq<<" volume_drift="<<std::abs(one.volume()+zero.volume()-total)<<'\n';
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
