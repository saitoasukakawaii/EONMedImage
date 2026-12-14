#include <eoncardio1d/CoupledNetwork.hpp>
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <locale>
#include <stdexcept>
using namespace eon::cardio1d;
namespace fs=std::filesystem;
static void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
static std::string read(const fs::path& p){
    std::ifstream in(p,std::ios::binary);require(bool(in),"missing source");
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
static void write(const fs::path& p,const std::string& s){
    std::ofstream out(p,std::ios::binary);out<<s;out.close();require(bool(out),"cannot write evidence");
}
int main(int argc,char** argv){
    if(argc!=5)return 2;
    try{
        const auto cfg=YAML::LoadFile(argv[1]);
        const auto raw=read(argv[2]);
        CoupledNetwork source(cfg),trial(cfg);
        source.restoreCommitted(raw);trial.restoreCommitted(raw);
        require(source.checkpointCommitted()==raw&&trial.checkpointCommitted()==raw,
                "source native checkpoint roundtrip differs");
        std::ifstream in(argv[3]);in.imbue(std::locale::classic());
        double t,h,p0,p1;
        require(bool(in>>t>>h>>p0>>p1),"invalid command");
        in>>std::ws;
        require(in.eof()&&t==source.time()&&std::isfinite(h)&&h>0&&
                std::isfinite(t+h)&&t+h>t&&std::isfinite(p0)&&std::isfinite(p1),
                "wrong pressure window");
        require(source.ports().size()==2&&source.ports()[0].node==1&&source.ports()[1].node==2,
                "wrong reviewed ports");
        const std::vector<PortCommand> cmd{{1,Control::pressure,p0},{2,Control::pressure,p1}};
        const auto dest=fs::path(argv[4]);require(fs::create_directory(dest),"refuse overwrite");
        StepResult result;
        try{result=trial.trialWindow(h,cmd,.5,10000);}
        catch(const std::runtime_error& e){
            trial.rollback();
            require(trial.checkpointCommitted()==raw&&source.checkpointCommitted()==raw,
                    "rejected trial mutated source");
            write(dest/"receipt.json","{\"state\":\"NATIVE_TRIAL_REJECTED\",\"source_unchanged\":true}\n");
            std::cerr<<e.what()<<'\n';return 0;
        }
        require(result.startTime==t&&result.endTime==t+h&&result.volumeBefore==source.volume()
                &&result.ports.size()==2&&result.substeps>0&&
                result.researchTrace.size()==result.substeps&&trial.hasTrial(),"invalid trace receipt");
        trial.commit();
        require(trial.time()==t+h&&trial.volume()==result.volumeAfter&&source.checkpointCommitted()==raw,
                "wrong native committed endpoint");
        const auto endpoint=trial.checkpointCommitted();
        write(dest/"final.txt",endpoint);
        CoupledNetwork check(cfg);check.restoreCommitted(endpoint);
        require(check.checkpointCommitted()==endpoint,"endpoint restore mismatch");
        trial.restoreCommitted(raw);
        require(trial.checkpointCommitted()==raw,"source restore mismatch");
        std::ofstream rows(dest/"substeps.jsonl");rows.imbue(std::locale::classic());
        rows<<std::setprecision(17);
        for(const auto& step:result.researchTrace){
            rows<<"{\"start_s\":"<<step.start<<",\"end_s\":"<<step.end<<",\"dt_s\":"<<step.h
                <<",\"next_limit_s\":"<<step.nextLimit<<",\"end_area_m2\":[";
            for(std::size_t i=0;i<step.endArea.size();++i){if(i)rows<<',';rows<<step.endArea[i];}
            rows<<"],\"ports\":[";
            for(std::size_t k=0;k<step.ports.size();++k){
                if(k)rows<<',';
                const auto& p=step.ports[k];
                rows<<"{\"node\":"<<p.node<<",\"interior_area_m2\":"<<p.interiorArea
                    <<",\"interior_axial_flow_m3_s\":"<<p.interiorAxialFlow
                    <<",\"star_area_m2\":"<<p.starArea<<",\"star_axial_flow_m3_s\":"<<p.starAxialFlow
                    <<",\"face_reference_area_m2\":"<<p.faceA0<<",\"beta_pa\":"<<p.beta
                    <<",\"rho_kg_m3\":"<<p.rho<<",\"external_pressure_pa\":"<<p.externalPressure
                    <<",\"diastolic_pressure_pa\":"<<p.diastolicPressure
                    <<",\"native_outward_flow_m3_s\":"<<p.nativeOutflow
                    <<",\"native_pressure_pa\":"<<p.nativePressure<<"}";
            }
            rows<<"]}\n";
        }
        rows.close();require(bool(rows),"cannot write substeps");
        std::ofstream out(dest/"receipt.json");out.imbue(std::locale::classic());
        out<<std::setprecision(17)<<"{\"state\":\"ACCEPTED\",\"start_s\":"<<t
           <<",\"duration_s\":"<<h<<",\"end_s\":"<<result.endTime
           <<",\"pressure_pa\":["<<p0<<","<<p1<<"],\"substeps\":"<<result.substeps
           <<",\"volume_before_m3\":"<<result.volumeBefore<<",\"volume_after_m3\":"<<result.volumeAfter
           <<",\"native_volume_residual_m3\":"<<result.volumeResidual<<",\"native_total_outward_m3\":"<<result.outwardVolume
           <<",\"native_ports\":[";
        for(std::size_t k=0;k<result.ports.size();++k){
            if(k)out<<',';
            const auto& p=result.ports[k];
            out<<"{\"node\":"<<p.node<<",\"outward_m3\":"<<p.outwardVolume
               <<",\"mean_pressure_pa\":"<<p.meanPressure<<",\"outward_work_j\":"<<p.outwardPressureWork<<"}";
        }
        out<<"],\"source_unchanged\":true,\"endpoint_restore_exact\":true,\"source_restore_exact\":true}\n";
        out.close();require(bool(out),"cannot write receipt");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
