#include <app/app.h>
#include <inter_primitive_effect_system/constitutions/soft_vertex_stitch_breaking.h>
#include <limits>

using namespace uipc;
using namespace uipc::backend::cuda::soft_vertex_stitch;

namespace
{
// A seam of n stitches between the vertices [0, n) and [n, 2n), where
// consecutive vertices of the first side are joined by mesh edges.
SeamNeighbors straight_seam(IndexT n)
{
    vector<Vector2i> stitches;
    vector<Vector2i> edges;
    for(IndexT i = 0; i < n; ++i)
        stitches.push_back(Vector2i{i, n + i});
    for(IndexT i = 0; i + 1 < n; ++i)
        edges.push_back(Vector2i{i, i + 1});

    SeamNeighbors neighbors;
    neighbors.build(stitches, edges);
    return neighbors;
}

vector<IndexT> row(const SeamNeighbors& neighbors, SizeT i)
{
    auto r = neighbors[i];
    return vector<IndexT>(r.begin(), r.end());
}

vector<IndexT> breaking_of(const vector<Float>& load_ratios,
                           const SeamNeighbors& neighbors)
{
    vector<IndexT> breaking;
    select_breaking_stitches(load_ratios, neighbors, breaking);
    return breaking;
}
}  // namespace

TEST_CASE("soft_vertex_stitch_seam_neighbors", "[soft_vertex_stitch]")
{
    SECTION("joined_by_an_edge")
    {
        auto neighbors = straight_seam(4);
        CHECK(row(neighbors, 0) == vector<IndexT>{1});
        CHECK(row(neighbors, 1) == vector<IndexT>{0, 2});
        CHECK(row(neighbors, 2) == vector<IndexT>{1, 3});
        CHECK(row(neighbors, 3) == vector<IndexT>{2});
    }

    SECTION("sharing_a_vertex")
    {
        // 0 and 1 share vertex 0, 2 is apart
        vector<Vector2i> stitches = {Vector2i{0, 10}, Vector2i{0, 11}, Vector2i{5, 12}};
        SeamNeighbors    neighbors;
        neighbors.build(stitches, {});
        CHECK(row(neighbors, 0) == vector<IndexT>{1});
        CHECK(row(neighbors, 1) == vector<IndexT>{0});
        CHECK(row(neighbors, 2).empty());
    }

    SECTION("joined_on_both_sides_is_listed_once")
    {
        vector<Vector2i> stitches = {Vector2i{0, 2}, Vector2i{1, 3}};
        vector<Vector2i> edges    = {Vector2i{0, 1}, Vector2i{2, 3}, Vector2i{1, 7}};
        SeamNeighbors    neighbors;
        neighbors.build(stitches, edges);
        CHECK(row(neighbors, 0) == vector<IndexT>{1});
        CHECK(row(neighbors, 1) == vector<IndexT>{0});
    }
}

TEST_CASE("soft_vertex_stitch_select_breaking", "[soft_vertex_stitch]")
{
    auto neighbors = straight_seam(6);

    SECTION("below_or_at_the_limit_holds")
    {
        CHECK(breaking_of({0.0, 0.5, 0.99, 1.0, 1.0, 0.2}, neighbors).empty());
    }

    SECTION("only_the_peak_breaks")
    {
        CHECK(breaking_of({1.1, 1.2, 1.5, 1.4, 1.3, 0.9}, neighbors) == vector<IndexT>{2});
    }

    SECTION("separate_peaks_break_together")
    {
        CHECK(breaking_of({1.5, 1.2, 0.5, 0.5, 1.1, 1.6}, neighbors) == vector<IndexT>{0, 5});
    }

    SECTION("ties_go_to_the_lower_index")
    {
        CHECK(breaking_of({2.0, 2.0, 2.0, 2.0, 2.0, 2.0}, neighbors) == vector<IndexT>{0});
    }

    SECTION("a_broken_neighbor_does_not_hold_the_next_one")
    {
        CHECK(breaking_of({0.0, 0.0, 1.3, 1.2, 1.1, 0.5}, neighbors) == vector<IndexT>{2});
    }

    SECTION("nan_does_not_break")
    {
        constexpr Float nan = std::numeric_limits<Float>::quiet_NaN();
        CHECK(breaking_of({nan, nan, 0.5, 0.5, 0.5, 0.5}, neighbors).empty());
    }
}
