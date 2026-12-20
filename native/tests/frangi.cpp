#include <eonmed/frangi.hpp>

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

int main() {
    using namespace eonmed;
    using frangi_detail::score;
    // A partial-volume sheet and a sign tie must not acquire polarity
    // from the incidental order of equal-magnitude eigenvalues.
    for (double sign : {1., -1.}) {
        CHECK(score(-2*sign, -sign, sign, 0, 0, 0, sign > 0, 1) == 0);
        CHECK(score(-sign, -sign, 0, -sign, 0, 0, sign > 0, 1) == 0);
        CHECK(score(0, 0, -2*sign, sign, 0, 0, sign > 0, 1) == 0);
        // Repeated transverse eigenvalues (-1,-1,0) after a 3D rotation.
        auto value = score(-2*sign/3, -2*sign/3, -2*sign/3,
                           sign/3, sign/3, sign/3, sign > 0, 1);
        CHECK(std::abs(value - std::expm1(-2.)*std::expm1(-1.)) < 1e-7);
    }

    // A quadratic field with equal physical transverse curvature. The
    // x spacing is half the y spacing and the padded box is asymmetric.
    const Shape shape{19, 11, 5};
    std::vector<double> data;
    for (int x=0; x<19; ++x) for (int y=0; y<11; ++y) for (int z=0; z<5; ++z)
        data.push_back(1 - .01*(.25*(x-9)*(x-9)+(y-5)*(y-5)));
    const Shape start{8,4,1}, size{3,3,3};
    const Vec sigma{2,1,.5};
    std::vector<std::uint8_t> roi(27,1);
    roi[13] = 0;
    auto result = frangi_block(data,shape,start,size,sigma,true,.02,roi);
    CHECK(result.size() == 27 && result[13] == 0);
    for (int i=0; i<27; ++i) if (i != 13)
        CHECK(std::abs(result[i] - std::expm1(-2.)*std::expm1(-1.)) < 1e-7);
    try {
        frangi_block(data,shape,{18,4,1},size,sigma,true,.02);
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    return 0;
}
