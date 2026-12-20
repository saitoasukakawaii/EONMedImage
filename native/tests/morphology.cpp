#include <eonmed/morphology.hpp>
#include <vector>

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

int main() {
    using namespace eonmed;
    const Shape shape{11,9,5};
    const Vec spacing{.5,1.,2.};
    const auto n = volume_size(shape);
    auto index = [](int x, int y, int z) { return (x*9+y)*5+z; };
    std::vector<std::uint8_t> point(n), out(n), next(n);
    std::vector<double> distance(n);
    point[index(5,4,2)] = 1;
    for (double r : {0.,.5,1.,1.5,2.,std::sqrt(5.),200.}) {
        binary_morphology(point, shape, spacing, Morphology::dilate, r, out);
        for (int x=0; x<11; ++x) for (int y=0; y<9; ++y) for (int z=0; z<5; ++z)
            CHECK(out[index(x,y,z)] == (std::hypot(.5*(x-5),y-4.,2.*(z-2))<=r+1e-12));
        binary_morphology(out, shape, spacing, Morphology::erode, r, next);
        if (r<2.5) CHECK(next==point);
        binary_morphology(point, shape, spacing, Morphology::close, r, out);
        CHECK(out==next);
        binary_morphology(point, shape, spacing, Morphology::open, r, out);
        CHECK(std::count(out.begin(),out.end(),1)==(r==0.));
    }
    distance_map(point,shape,spacing,DistanceMode::signed_distance,distance);
    CHECK(distance[index(5,4,2)]==.5 && distance[index(5,4,3)]==-2.);
    std::fill(point.begin(),point.end(),1);
    distance_map(point,shape,spacing,DistanceMode::inside,distance);
    CHECK(distance[index(5,4,2)]==3. && distance[index(0,4,2)]==.5);
    try {
        binary_morphology(point,shape,spacing,Morphology::erode,.5,point);
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    return 0;
}
