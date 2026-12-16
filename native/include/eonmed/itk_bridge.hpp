#pragma once
#include "image.hpp"
#include <itkImage.h>
#include <itkImageFileReader.h>
#include <itkImageFileWriter.h>
#include <itkMetaImageIO.h>
#include <itkNiftiImageIO.h>
#include <itkNrrdImageIO.h>
#include <string>
#include <type_traits>
#include <vector>

namespace eonmed {
template<class T> struct Image3D {
    Shape shape;
    Vec origin,spacing;
    Matrix direction;
    std::vector<T> data; // C order XYZ, z changes fastest.

    void check() const {
        if(volume_size(shape)!=data.size() || !finite(origin) || !finite(spacing))
            throw std::invalid_argument("invalid image geometry");
        for(int i=0;i<3;++i) {
            if(spacing[i]<=0 || !finite(direction[i]))
                throw std::invalid_argument("invalid spacing or direction");
            for(int j=0;j<3;++j)
                if(std::abs(dot(direction[i],direction[j])-double(i==j))>1e-6)
                    throw std::invalid_argument("nonorthogonal direction");
        }
        if constexpr(std::is_floating_point_v<T>)
            for(auto v:data) if(!std::isfinite(v)) throw std::invalid_argument("nonfinite image");
    }
};

template<class T> Image3D<T> from_itk(const itk::Image<T,3>& image) {
    auto region=image.GetBufferedRegion();
    if(region!=image.GetLargestPossibleRegion() || !image.GetBufferPointer())
        throw std::invalid_argument("expected fully buffered image");
    // Local index zero is the first buffered voxel, even for a nonzero ITK start.
    typename itk::Image<T,3>::PointType first;
    image.TransformIndexToPhysicalPoint(region.GetIndex(),first);
    Image3D<T> out{};
    for(int i=0;i<3;++i) {
        out.shape[i]=region.GetSize()[i];
        out.origin[i]=first[i];
        out.spacing[i]=image.GetSpacing()[i];
        for(int j=0;j<3;++j) out.direction[i][j]=image.GetDirection()[i][j];
    }
    out.data.resize(volume_size(out.shape));
    const auto [nx,ny,nz]=out.shape;
    for(std::size_t i=0;i<nx;++i) for(std::size_t j=0;j<ny;++j) for(std::size_t k=0;k<nz;++k)
        out.data[(i*ny+j)*nz+k]=image.GetBufferPointer()[(k*ny+j)*nx+i];
    out.check();
    return out;
}

template<class T> typename itk::Image<T,3>::Pointer to_itk(const Image3D<T>& src) {
    src.check();
    using Image=itk::Image<T,3>;
    auto image=Image::New();
    typename Image::SizeType size;
    typename Image::DirectionType direction;
    for(int i=0;i<3;++i) {
        size[i]=src.shape[i];
        for(int j=0;j<3;++j) direction[i][j]=src.direction[i][j];
    }
    image->SetRegions(size);
    image->SetOrigin(src.origin.data());
    image->SetSpacing(src.spacing.data());
    image->SetDirection(direction);
    image->Allocate();
    const auto [nx,ny,nz]=src.shape;
    for(std::size_t i=0;i<nx;++i) for(std::size_t j=0;j<ny;++j) for(std::size_t k=0;k<nz;++k)
        image->GetBufferPointer()[(k*ny+j)*nx+i]=src.data[(i*ny+j)*nz+k];
    return image;
}

inline itk::ImageIOBase::Pointer medical_io(const std::string& path) {
    if(path.ends_with(".mha")) return itk::MetaImageIO::New().GetPointer();
    if(path.ends_with(".nrrd")) return itk::NrrdImageIO::New().GetPointer();
    if(path.ends_with(".nii") || path.ends_with(".nii.gz")) return itk::NiftiImageIO::New().GetPointer();
    throw std::invalid_argument("expected MHA, NRRD or NIfTI path");
}

template<class T> Image3D<T> read_image(const std::string& path,std::size_t max_voxels) {
    auto io=medical_io(path);
    io->SetFileName(path);
    io->ReadImageInformation();
    using C=itk::IOComponentEnum;
    auto type=io->GetComponentType();
    bool exact=(std::is_same_v<T,float> && type==C::FLOAT) ||
               (std::is_same_v<T,double> && type==C::DOUBLE) ||
               (std::is_same_v<T,short> && type==C::SHORT) ||
               (std::is_same_v<T,unsigned short> && type==C::USHORT) ||
               (std::is_same_v<T,unsigned char> && type==C::UCHAR) ||
               (std::is_same_v<T,unsigned int> && type==C::UINT) ||
               (std::is_unsigned_v<T> && sizeof(T)==8 &&
                (type==C::ULONGLONG || (sizeof(unsigned long)==8 && type==C::ULONG)));
    if(!exact || io->GetNumberOfDimensions()!=3 || io->GetNumberOfComponents()!=1 ||
       io->GetPixelType()!=itk::IOPixelEnum::SCALAR)
        throw std::invalid_argument("expected matching scalar type and a 3D image");
    Shape size{io->GetDimensions(0),io->GetDimensions(1),io->GetDimensions(2)};
    if(volume_size(size)>max_voxels) throw std::invalid_argument("image exceeds voxel budget");
    auto reader=itk::ImageFileReader<itk::Image<T,3>>::New();
    reader->SetImageIO(io);
    reader->SetFileName(path);
    reader->Update();
    return from_itk(*reader->GetOutput());
}

template<class T> void write_image(const Image3D<T>& src,const std::string& path) {
    auto writer=itk::ImageFileWriter<itk::Image<T,3>>::New();
    writer->SetImageIO(medical_io(path));
    writer->SetFileName(path);
    writer->SetInput(to_itk(src));
    writer->Update();
}
} // namespace eonmed
