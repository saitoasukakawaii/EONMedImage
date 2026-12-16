#include <eonmed/itk_bridge.hpp>
#include <eonmed/vtk_bridge.hpp>
#include <iostream>

using namespace eonmed;
template<class F> void rejects(F f) {
    try { f(); } catch(const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input was accepted");
}

int main(int argc,char** argv) {
    Image3D<short> src{{3,4,5},{12,-8,30},{.5,.75,2},{{{0,-1,0},{1,0,0},{0,0,-1}}},{}};
    for(short i=0;i<60;++i) src.data.push_back(i-24);
    auto image=to_itk(src);
    if(image->GetBufferPointer()[2+3*(1+4*3)]!=src.data[2*20+1*5+3]) return 1;
    auto region=image->GetBufferedRegion();
    itk::Index<3> start{{2,4,1}};
    region.SetIndex(start);
    image->SetRegions(region);
    if(from_itk(*image).origin!=Vec{9,-7,28}) return 2;
    for(std::string path:{"bridge.mha","bridge.nrrd","bridge.nii.gz"}) {
        write_image(src,path);
        auto copy=read_image<short>(path,60);
        if(copy.data!=src.data || copy.shape!=src.shape) return 3;
        for(int k=0;k<3;++k) {
            if(std::abs(copy.origin[k]-src.origin[k])>1e-5 ||
               std::abs(copy.spacing[k]-src.spacing[k])>1e-5) return 4;
            for(int j=0;j<3;++j)
                if(std::abs(copy.direction[k][j]-src.direction[k][j])>1e-6) return 5;
        }
        rejects([&] { read_image<short>(path,59); });
        rejects([&] { read_image<float>(path,60); });
    }
    constexpr auto label=(std::uint64_t{1}<<63)+17;
    TaggedMesh surface{{{{0,0,0},{1,0,0},{1,1,0},{0,1,0}},{{0,1,2},{0,2,3}}},
                       {label,label},{0,3}};
    write_vtp(surface,"bridge.vtp");
    for(auto path:{"bridge.vtp",argc>1?argv[1]:"bridge.vtp"}) {
        auto result=read_vtp(path);
        if(result.labels!=surface.labels || result.regions!=surface.regions ||
           result.mesh.points!=surface.mesh.points || result.mesh.faces!=surface.mesh.faces) return 6;
    }
    auto poly=to_vtk(surface);
    poly->GetFieldData()->RemoveArray("EONMedImage_LPS_mm");
    rejects([&] { from_vtk(*poly); });
    auto invalid=surface;
    invalid.mesh.faces[1]={2,1,0};
    rejects([&] { to_vtk(invalid); });
    surface.regions.pop_back();
    rejects([&] { to_vtk(surface); });
    std::cout<<"Native image and tagged polydata checks passed\n";
}
