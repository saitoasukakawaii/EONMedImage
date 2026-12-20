#include <eonmed/hysteresis.hpp>
#include <vector>

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

int main() {
    using namespace eonmed;
    // A ring with a branch and a separate strong component. The low
    // values next to a row or plane boundary are not face neighbors.
    const Shape shape{4, 5, 6};
    std::vector<float> response(volume_size(shape));
    std::vector<std::uint8_t> output(response.size(), 99), expected(response.size());
    auto index = [](int x, int y, int z) { return (x*5+y)*6+z; };
    for (int y=1; y<=3; ++y) for (int z=1; z<=3; ++z)
        if (y != 2 || z != 2) expected[index(1,y,z)] = 1;
    expected[index(0,2,1)] = expected[index(2,1,2)] = expected[index(3,1,2)] = 1;
    for (std::size_t i=0; i<expected.size(); ++i) if (expected[i]) response[i] = .2f;
    response[index(3,1,2)] = .8f;
    response[index(2,4,5)] = .9f;
    response[index(2,3,5)] = .8f;
    response[index(2,4,0)] = response[index(3,0,5)] = .2f;
    response[index(3,0,0)] = .2f;
    const Shape seeds[] = {{0,2,1}, {1,3,3}, {0,2,1}};
    candidate_mask(response, shape, .2f, .8f, output, seeds);
    CHECK(output == expected);
    expected[index(2,4,5)] = expected[index(2,3,5)] = 1;
    candidate_mask(response, shape, .2f, .8f, output);
    CHECK(output == expected);
    candidate_mask(response, shape, .8f, .8f, output);
    CHECK(std::count(output.begin(), output.end(), 1) == 3);

    for (Shape bad : {Shape{3,0,0}, Shape{2,1,4}, Shape{4,0,0}}) {
        const Shape mixed[] = {seeds[0], bad};
        try {
            candidate_mask(response, shape, .2f, .8f, output, mixed);
            return __LINE__;
        } catch (const std::invalid_argument&) {}
    }
    try {
        candidate_mask(response, shape, .2f, .8f, std::span(output).subspan(1));
        return __LINE__;
    } catch (const std::invalid_argument&) {}

    // A recursive flood would exhaust the call stack on this path.
    std::vector<float> line(250000, .5f);
    line.back() = 1;
    output.resize(line.size());
    const Shape first[] = {{0,0,0}};
    candidate_mask(line, {1,1,line.size()}, .5f, 1.f, output, first);
    CHECK(std::all_of(output.begin(), output.end(), [](auto v) { return v == 1; }));
    return 0;
}
