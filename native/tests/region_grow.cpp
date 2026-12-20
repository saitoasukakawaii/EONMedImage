#include <eonmed/region_grow.hpp>
#include <vector>

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

int main() {
    using namespace eonmed;
    // The ends of adjacent rows are not neighbors. Two seeds select two
    // separate components, while a diagonal voxel remains unselected.
    const Shape shape{1,3,5};
    const std::array<std::int16_t,15> source{
        0,0,-10,15,20,
        10,0,0,0,0,
        0,20,0,0,0};
    const Shape seeds[]{{0,0,3}, {0,1,0}, {0,0,3}};
    std::array<std::uint8_t,15> mask{};
    region_grow<std::int16_t>(source, shape, seeds, -10, 20, mask);
    CHECK(std::count(mask.begin(), mask.end(), 1)==15);
    region_grow<std::int16_t>(source, shape, std::span(seeds).first(1), 10, 20, mask);
    CHECK(!mask[5] && mask[3] && mask[4]);
    region_grow<std::int16_t>(source, shape, seeds, 10, 20, mask);
    CHECK(std::count(mask.begin(), mask.end(), 1)==3);
    CHECK(mask[3] && mask[4] && mask[5] && !mask[11]);

    const std::uint64_t id = (std::uint64_t{1}<<63)+21;
    std::vector<std::uint64_t> line(200000, id);
    line[0] = id+1;
    const Shape first[]{{0,0,1}};
    std::vector<std::uint8_t> selected(line.size());
    region_grow<std::uint64_t>(line, {1,1,line.size()}, first, id, id, selected);
    CHECK(!selected[0] && std::count(selected.begin(), selected.end(), 1)==199999);

    for (Shape p : {Shape{0,2,4}, Shape{1,0,0}}) {
        const Shape bad[]{{0,1,0}, p};
        try {
            region_grow<std::int16_t>(source, shape, bad, 10, 20, mask);
            return __LINE__;
        } catch (const std::invalid_argument&) {}
    }
    try {
        region_grow<std::int16_t>(source, shape, seeds, 10, 20, std::span(mask).subspan(1));
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    try {
        region_grow<std::int16_t>(source, shape, {}, 10, 20, mask);
        return __LINE__;
    } catch (const std::invalid_argument&) {}
    return 0;
}
