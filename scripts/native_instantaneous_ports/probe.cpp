#include <eoncardio1d/CoupledNetwork.hpp>
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

using namespace eon::cardio1d;
namespace fs=std::filesystem;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static std::string read(const fs::path& p){
    std::ifstream in(p,std::ios::binary);require(bool(in),"cannot read source");
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
static std::string encode(const std::vector<InstantaneousPortObservation>& ports,double time){
    require(ports.size()==2,"wrong observation count");
    std::ostringstream out;out.imbue(std::locale::classic());out<<std::setprecision(17);
    out<<"{\"time_s\":"<<time<<",\"ports\":[";
    for(std::size_t k=0;k<ports.size();++k){
        if(k)out<<',';
        const auto& p=ports[k];const auto& s=p.sample;
        for(double x:{p.interiorArea,p.interiorAxialFlow,p.faceA0,p.faceBeta,p.density,
                       p.externalPressure,p.diastolicPressure,p.c0,p.cellA0,p.cellBeta,
                       p.neighbourA0,p.neighbourBeta,s.area,s.pressure,s.outflow,
                       s.waveSpeed,s.dPressureDOutflow})
            require(std::isfinite(x),"nonfinite observation");
        out<<"{\"node\":"<<p.node<<",\"end\":\""<<(p.end==End::inlet?"inlet":"outlet")
           <<"\",\"pressure_balanced\":"<<(p.pressureBalanced?"true":"false")
           <<",\"interior_area_m2\":"<<p.interiorArea<<",\"interior_axial_flow_m3_s\":"<<p.interiorAxialFlow
           <<",\"face_reference_area_m2\":"<<p.faceA0<<",\"face_beta_pa\":"<<p.faceBeta
           <<",\"density_kg_m3\":"<<p.density<<",\"external_pressure_pa\":"<<p.externalPressure
           <<",\"diastolic_pressure_pa\":"<<p.diastolicPressure<<",\"reference_wave_speed_m_s\":"<<p.c0
           <<",\"cell_reference_area_m2\":"<<p.cellA0<<",\"cell_beta_pa\":"<<p.cellBeta
           <<",\"neighbour_reference_area_m2\":"<<p.neighbourA0<<",\"neighbour_beta_pa\":"<<p.neighbourBeta
           <<",\"area_m2\":"<<s.area<<",\"pressure_pa\":"<<s.pressure
           <<",\"outward_flow_m3_s\":"<<s.outflow<<",\"wave_speed_m_s\":"<<s.waveSpeed
           <<",\"dp_doutflow_pa_s_m3\":"<<s.dPressureDOutflow<<"}";
    }
    out<<"],\"checkpoint_unchanged\":true,\"repeat_exact\":true,\"invalid_command_rejected\":true,"
         "\"no_time_advance\":true,\"no_trial\":true}\n";
    return out.str();
}
int main(int argc,char** argv){
    if(argc!=5)return 2;
    try{
        CoupledNetwork network(YAML::LoadFile(argv[1]));
        const auto bytes=read(argv[2]);
        network.restoreCommitted(bytes);
        require(network.checkpointCommitted()==bytes,"source restore not byte exact");
        require(network.ports().size()==2 && network.ports()[0].node==1 &&
                network.ports()[1].node==2 && network.ports()[0].end==End::inlet &&
                network.ports()[1].end==End::outlet,"unexpected reviewed port topology");
        std::ifstream in(argv[3]);double p0,p1;
        require(bool(in>>p0>>p1)&&std::isfinite(p0)&&std::isfinite(p1),"invalid pressure input");
        in>>std::ws;require(in.eof(),"trailing pressure input");
        const double t=network.time();
        const std::vector<PortCommand> commands{{1,Control::pressure,p0},{2,Control::pressure,p1}};
        const auto first=encode(network.observeElasticPorts(commands),t);
        require(!network.hasTrial() && network.time()==t &&
                network.checkpointCommitted()==bytes,"observer modified accepted source");
        const auto again=encode(network.observeElasticPorts(commands),t);
        require(first==again && !network.hasTrial() && network.time()==t &&
                network.checkpointCommitted()==bytes,"observer is not repeatable");
        auto bad=commands;bad[0].value=std::numeric_limits<double>::quiet_NaN();
        bool rejected=false;
        try{network.observeElasticPorts(bad);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected && !network.hasTrial() && network.time()==t &&
                network.checkpointCommitted()==bytes,"invalid command or failed observer mutated state");
        require(!fs::exists(argv[4])&&!fs::is_symlink(argv[4]),"refuse overwrite output");
        std::ofstream out(argv[4],std::ios::binary);out<<first;out.close();
        require(bool(out),"cannot write observation");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
