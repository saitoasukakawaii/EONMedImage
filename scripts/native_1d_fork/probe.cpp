#include <eoncardio1d/CoupledNetwork.hpp>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>

using namespace eon::cardio1d;
namespace fs=std::filesystem;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static std::string read(const fs::path& p){
    std::ifstream in(p,std::ios::binary);require(bool(in),"cannot read source");
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
static void write(const fs::path& p,const std::string& s){
    std::ofstream out(p,std::ios::binary);out<<s;out.close();require(bool(out),"cannot write checkpoint");
}
int main(int argc,char** argv){
    if(argc!=5)return 2;
    try{
        const auto cfg=YAML::LoadFile(argv[1]);
        const auto raw=read(argv[2]);
        CoupledNetwork source(cfg);
        source.restoreCommitted(raw);
        require(source.checkpointCommitted()==raw,"source roundtrip differs");
        const auto old=source.committedFields();
        require(old.size()==1 && source.ports().size()==2 &&
            source.ports()[0].node==1 && source.ports()[1].node==2 &&
            source.ports()[0].end==End::inlet && source.ports()[1].end==End::outlet,
            "unexpected reviewed port topology");
        std::ifstream in(argv[3]);
        std::size_t m=0;double p0=0.,p1=0.;
        require(bool(in>>m>>p0>>p1) && m==old[0].area.size() && m>=4 &&
            std::isfinite(p0) && std::isfinite(p1),"invalid candidate header");
        Vector a(m),q(m);
        for(std::size_t j=0;j<m;++j)require(bool(in>>a[j]>>q[j]),"truncated candidate");
        in>>std::ws;require(in.eof(),"trailing candidate");
        // Negative paths must leave the source intact.
        auto reject=[&](const Vector& aa,const Vector& qq){
            bool failed=false;
            try{auto unexpected=source.forkInteriorElasticState(aa,qq);}
            catch(const std::invalid_argument&){failed=true;}
            require(failed && source.checkpointCommitted()==raw,"invalid fork accepted or source modified");
        };
        auto bad=a;bad[0]*=1.001;reject(bad,q);
        bad=a;bad[1]=-1.;reject(bad,q);
        bad=a;bad[1]*=1.01;reject(bad,q);
        auto badq=q;badq[1]=std::numeric_limits<double>::infinity();reject(a,badq);
        auto fork=source.forkInteriorElasticState(a,q);
        require(source.checkpointCommitted()==raw,"source mutated by fork");
        require(fork->time()==source.time(),"fork clock changed");
        const auto actual=fork->committedFields();
        require(actual.size()==1 && actual[0].area==a && actual[0].flow==q,"fork fields differ");
        const auto initial=fork->checkpointCommitted();
        CoupledNetwork replay(cfg);replay.restoreCommitted(initial);
        require(replay.checkpointCommitted()==initial,"fork native restore not byte-exact");
        require(replay.volume()==fork->volume() && replay.maxDt()==fork->maxDt(),"fork volume/CFL differs");
        const auto dest=fs::path(argv[4]);require(fs::create_directory(dest),"refuse overwrite output");
        write(dest/"fork.txt",initial);
        // A NEW isolated 1D trial, not a repeat of a solved three-domain window.
        // Hold the previously observed port pressures; the next reconstruction
        // refreshes historical predictor arrays and star states before flux use.
        const double h=.1*std::min(source.maxDt(),fork->maxDt());
        const std::vector<PortCommand> commands{{1,Control::pressure,p0},{2,Control::pressure,p1}};
        auto step=replay.trialWindow(h,commands,.5,100);
        require(step.substeps>0 && step.ports.size()==2 && step.volumeBefore==fork->volume()
                && step.endTime>step.startTime && std::isfinite(step.volumeResidual)
                && std::abs(step.volumeResidual)<=1e-18+1e-10*step.volumeBefore,
                "new isolated 1D trial conservation failure");
        replay.rollback();
        require(replay.checkpointCommitted()==initial && source.checkpointCommitted()==raw,
                "rollback or source identity failure");
        std::ofstream report(dest/"trial.json");
        report<<std::setprecision(17)
              <<"{\"start_s\":"<<step.startTime<<",\"end_s\":"<<step.endTime
              <<",\"volume_before_m3\":"<<step.volumeBefore<<",\"volume_after_m3\":"<<step.volumeAfter
              <<",\"outward_volume_m3\":"<<step.outwardVolume
              <<",\"volume_residual_m3\":"<<step.volumeResidual
              <<",\"substeps\":"<<step.substeps<<",\"rollback_exact\":true,\"native_restore_exact\":true}\n";
        report.close();require(bool(report),"cannot write trial evidence");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
