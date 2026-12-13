#include <eoncardio1d/CoupledNetwork.hpp>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace eon::cardio1d;
int main(int argc,char** argv) try {
    if(argc!=4) throw std::runtime_error("expected config, ports, receipt");
    auto cfg=YAML::LoadFile(argv[1]); auto meta=YAML::LoadFile(argv[2]);
    CoupledNetwork net(cfg);
    const double V0=net.volume(), expected=meta["reference_volume_m3"].as<double>(), p=meta["initial_luminal_pressure_pa"].as<double>();
    if(!(V0>0)||std::abs(V0/expected-1)>1e-10) throw std::runtime_error("native initial reference volume differs");
    std::vector<PortCommand> rest, pulse;
    if(net.ports().size()!=meta["ports"].size()) throw std::runtime_error("native port count differs");
    int inlets=0;
    for(auto info: net.ports()){
        bool found=false;
        for(auto item:meta["ports"]){
            if(item["native_node"].as<std::size_t>()!=info.node) continue;
            if(item["branch_id"].as<std::string>()!=info.vessel ||
                item["end"].as<std::string>()!=(info.end==End::inlet?"inlet":"outlet"))
                throw std::runtime_error("native port identity differs");
            found=true;
        }
        if(!found) throw std::runtime_error("missing native port");
        rest.push_back({info.node,Control::pressure,p});
        if(info.end==End::inlet) ++inlets;
        pulse.push_back({info.node,Control::outflow,info.end==End::inlet?-2e-8:5e-9});
    }
    if(inlets!=1 || pulse.size()!=3) throw std::runtime_error("expected Y fixture");
    const double dt=.5*net.maxDt();
    auto still=net.trialWindow(dt,rest,.6);
    double maxRest=0;
    for(auto q:still.ports) maxRest=std::max(maxRest,std::abs(q.outwardVolume));
    std::cout<<std::setprecision(17)<<"REST_DIAGNOSTIC max_transfer_m3="<<maxRest<<" volume_change_m3="<<still.volumeAfter-V0<<std::endl;
    if(maxRest>1e-15 || std::abs(still.volumeAfter-V0)>1e-12*V0)
        throw std::runtime_error("native reference rest state changed");
    net.rollback();
    if(net.volume()!=V0 || net.time()!=0) throw std::runtime_error("rollback changed accepted state");
    double sum=0,maxResidual=0,maxTransfer=0,minArea=1e100,maxFlow=0;
    std::size_t substeps=0;
    for(int step=0;step<16;++step){
        const double window=1.2*net.maxDt();
        auto r=net.trialWindow(window,pulse,.5);
        if(net.time()!=r.startTime) throw std::runtime_error("trial advanced accepted time");
        for(auto port:r.ports){
            auto cmd=std::find_if(pulse.begin(),pulse.end(),[&](auto c){return c.node==port.node;});
            if(cmd==pulse.end()) throw std::runtime_error("unexpected native output port");
            maxTransfer=std::max(maxTransfer,std::abs(port.outwardVolume-window*cmd->value));
            sum+=window*cmd->value;
        }
        maxResidual=std::max(maxResidual,std::abs(r.volumeResidual));
        substeps+=r.substeps;
        net.commit();
        for(auto v:net.committedFields()){
            for(auto a:v.area){if(!std::isfinite(a)||a<=0) throw std::runtime_error("nonpositive native area"); minArea=std::min(minArea,a);}
            for(auto q:v.flow){if(!std::isfinite(q))throw std::runtime_error("nonfinite native flow");maxFlow=std::max(maxFlow,std::abs(q));}
        }
    }
    double independent=std::abs(net.volume()-V0+sum);
    if(maxTransfer>1e-17 || maxResidual>1e-12*V0 || independent>1e-11*V0 || maxFlow<=1e-12)
        throw std::runtime_error("native flow/volume qualification failed");
    std::ofstream f(argv[3]); f<<std::setprecision(17)
       <<"{\"accepted_windows\":16,\"native_substeps\":"<<substeps
       <<",\"native_ports\":"<<net.ports().size()<<",\"reference_volume_m3\":"<<expected
       <<",\"native_initial_volume_m3\":"<<V0<<",\"rest_max_transfer_m3\":"<<maxRest
       <<",\"max_port_transfer_error_m3\":"<<maxTransfer<<",\"max_window_balance_m3\":"<<maxResidual
       <<",\"independent_global_balance_m3\":"<<independent<<",\"min_area_m2\":"<<minArea
       <<",\"max_cell_flow_m3_s\":"<<maxFlow<<"}\n";
    if(!f) throw std::runtime_error("receipt write failed");
    std::cout<<"NATIVE_MEDIMG_1D_PASS "<<substeps<<" substeps\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
