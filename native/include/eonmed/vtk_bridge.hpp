#pragma once
#include "surface.hpp"
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkFieldData.h>
#include <vtkIntArray.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>
#include <vtkUnsignedLongLongArray.h>
#include <vtkVariant.h>
#include <vtkXMLPolyDataReader.h>
#include <vtkXMLPolyDataWriter.h>
#include <string>
#include <set>

namespace eonmed {
// A scalar field named EONMedImage_LPS_mm identifies the frame and schema.
// Each triangle carries an exact unsigned label and a wall/port identifier.
struct TaggedMesh {
    Mesh mesh;
    std::vector<std::uint64_t> labels;
    std::vector<int> regions;

    void check() const {
        mesh.check();
        if(labels.size()!=mesh.faces.size() || regions.size()!=labels.size() ||
           mesh.points.size()>std::size_t(std::numeric_limits<vtkIdType>::max()) ||
           labels.size()>std::size_t(std::numeric_limits<vtkIdType>::max())/3)
            throw std::invalid_argument("tagged mesh size mismatch");
        std::set<Face> faces;
        std::vector<bool> used(mesh.points.size());
        for(auto f:mesh.faces) {
            for(auto i:f) used[i]=true;
            std::sort(f.begin(),f.end());
            if(!faces.insert(f).second) throw std::invalid_argument("duplicate face");
        }
        if(std::find(used.begin(),used.end(),false)!=used.end())
            throw std::invalid_argument("unused vertex");
        for(auto tag:regions) if(tag<0) throw std::invalid_argument("negative region");
    }
};

inline vtkSmartPointer<vtkPolyData> to_vtk(const TaggedMesh& src) {
    src.check();
    auto poly=vtkSmartPointer<vtkPolyData>::New();
    vtkNew<vtkPoints> points;
    points->SetDataTypeToDouble();
    for(auto p:src.mesh.points) points->InsertNextPoint(p.data());
    vtkNew<vtkCellArray> triangles;
    for(auto face:src.mesh.faces) {
        vtkIdType ids[]={vtkIdType(face[0]),vtkIdType(face[1]),vtkIdType(face[2])};
        triangles->InsertNextCell(3,ids);
    }
    poly->SetPoints(points);
    poly->SetPolys(triangles);
    vtkNew<vtkUnsignedLongLongArray> labels;
    labels->SetName("LabelID");
    for(auto id:src.labels) labels->InsertNextValue(id);
    poly->GetCellData()->SetScalars(labels);
    vtkNew<vtkIntArray> regions;
    regions->SetName("ModelFaceID");
    for(auto id:src.regions) regions->InsertNextValue(id);
    poly->GetCellData()->AddArray(regions);
    vtkNew<vtkIntArray> version;
    version->SetName("EONMedImage_LPS_mm");
    version->InsertNextValue(1);
    poly->GetFieldData()->AddArray(version);
    return poly;
}

inline TaggedMesh from_vtk(vtkPolyData& poly) {
    auto version=vtkIntArray::SafeDownCast(poly.GetFieldData()->GetArray("EONMedImage_LPS_mm"));
    auto labels=poly.GetCellData()->GetArray("LabelID");
    auto regions=vtkIntArray::SafeDownCast(poly.GetCellData()->GetArray("ModelFaceID"));
    const auto n=poly.GetNumberOfPolys();
    if(!version || version->GetNumberOfValues()!=1 || version->GetValue(0)!=1 ||
       !n || n!=poly.GetNumberOfCells() || !poly.GetPoints() ||
       poly.GetPoints()->GetDataType()!=VTK_DOUBLE || !labels || !regions ||
       !(labels->GetDataType()==VTK_UNSIGNED_LONG_LONG ||
         (sizeof(unsigned long)==8 && labels->GetDataType()==VTK_UNSIGNED_LONG)) ||
       labels->GetNumberOfComponents()!=1 || regions->GetNumberOfComponents()!=1 ||
       labels->GetNumberOfTuples()!=n || regions->GetNumberOfTuples()!=n)
        throw std::invalid_argument("invalid LPS surface schema or cell tags");
    TaggedMesh out;
    out.mesh.points.resize(poly.GetNumberOfPoints());
    for(vtkIdType i=0;i<poly.GetNumberOfPoints();++i) poly.GetPoint(i,out.mesh.points[i].data());
    auto cells=poly.GetPolys();
    for(vtkIdType i=0;i<n;++i) {
        vtkIdType count=0;
        const vtkIdType* ids=nullptr;
        cells->GetCellAtId(i,count,ids);
        if(count!=3 || !ids) throw std::invalid_argument("expected triangles");
        out.mesh.faces.push_back({ids[0],ids[1],ids[2]});
        out.labels.push_back(labels->GetVariantValue(i).ToUnsignedLongLong());
        out.regions.push_back(regions->GetValue(i));
    }
    out.check();
    return out;
}

inline void write_vtp(const TaggedMesh& src,const std::string& path) {
    vtkNew<vtkXMLPolyDataWriter> writer;
    writer->SetFileName(path.c_str());
    writer->SetInputData(to_vtk(src));
    if(writer->Write()!=1 || writer->GetErrorCode()) throw std::runtime_error("VTP write failed");
}

inline TaggedMesh read_vtp(const std::string& path) {
    vtkNew<vtkXMLPolyDataReader> reader;
    reader->SetFileName(path.c_str());
    reader->Update();
    if(reader->GetErrorCode()) throw std::runtime_error("VTP read failed");
    return from_vtk(*reader->GetOutput());
}
} // namespace eonmed
