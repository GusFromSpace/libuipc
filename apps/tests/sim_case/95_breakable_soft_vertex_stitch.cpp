#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/neo_hookean_shell.h>
#include <uipc/constitution/particle.h>
#include <uipc/constitution/soft_position_constraint.h>
#include <uipc/constitution/soft_vertex_stitch.h>
#include <algorithm>
#include <filesystem>
#include <limits>
#include <optional>

namespace
{
using namespace uipc;
using namespace uipc::core;
using namespace uipc::geometry;
using namespace uipc::constitution;
namespace fs = std::filesystem;

constexpr Float Infinity = std::numeric_limits<Float>::infinity();
constexpr Float Kappa    = 1e4;

Json accurate_config()
{
    auto config = test::Scene::default_config();

    config["gravity"]                           = Vector3{0, 0, 0};
    config["dt"]                                = 0.01;
    config["contact"]["enable"]                 = false;
    config["newton"]["velocity_tol"]            = 1e-6;
    config["newton"]["semi_implicit"]["enable"] = 0;
    config["linear_system"]["tol_rate"]         = 1e-8;
    return config;
}

// An m x n grid of vertices in the plane z, vertex (i, j) has index i * n + j.
SimplicialComplex grid(IndexT m, IndexT n, Float cell, Float z)
{
    vector<Vector3>  Vs;
    vector<Vector3i> Fs;
    for(IndexT i = 0; i < m; ++i)
        for(IndexT j = 0; j < n; ++j)
            Vs.push_back(Vector3{i * cell, j * cell, z});
    for(IndexT i = 0; i + 1 < m; ++i)
        for(IndexT j = 0; j + 1 < n; ++j)
        {
            IndexT v = i * n + j;
            Fs.push_back(Vector3i{v, v + n, v + n + 1});
            Fs.push_back(Vector3i{v, v + n + 1, v + 1});
        }
    auto mesh = trimesh(Vs, Fs);
    label_surface(mesh);
    return mesh;
}

vector<IndexT> broken_state(GeometrySlot& stitch_slot)
{
    auto is_broken = stitch_slot.geometry().instances().find<IndexT>("is_broken");
    if(!is_broken)
        return {};
    auto v = is_broken->view();
    return vector<IndexT>(v.begin(), v.end());
}

SizeT broken_count(const vector<IndexT>& is_broken)
{
    return std::ranges::count(is_broken, 1);
}

// ---------------------------------------------------------------------------
// A weight hanging on one stitch
// ---------------------------------------------------------------------------
constexpr Float Weight = 0.1 * 9.8;  // N

struct HangingResult
{
    IndexT is_broken = 0;
    Float  distance  = 0.0;
};

HangingResult hang_weight(Float breaking_force)
{
    auto output_path = AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE);

    Engine engine{"cuda", output_path};
    World  world{engine};

    auto config                      = accurate_config();
    config["gravity"]                = Vector3{0, -9.8, 0};
    config["newton"]["velocity_tol"] = 1e-8;
    Scene scene{config};

    constexpr Float RestLength = 0.1;

    auto make_point = [](Float y, IndexT fixed)
    {
        vector<Vector3> Vs   = {Vector3{0, y, 0}};
        auto            mesh = pointcloud(Vs);
        label_surface(mesh);
        Particle{}.apply_to(mesh);
        mesh.vertices().create<Float>("mass", 0.1);
        view(*mesh.vertices().find<IndexT>(builtin::is_fixed))[0] = fixed;
        // without inertia from frame to frame the weight settles on its static
        // position from one side, so the tension never exceeds the weight
        view(*mesh.vertices().find<IndexT>(builtin::is_dynamic))[0] = 0;
        return mesh;
    };

    auto object               = scene.objects().create("points");
    auto anchor               = make_point(0.0, 1);
    auto weight               = make_point(-RestLength, 0);
    auto [anchor_slot, rest0] = object->geometries().create(anchor);
    auto [weight_slot, rest1] = object->geometries().create(weight);

    vector<Vector2i> pairs = {Vector2i{0, 0}};
    auto             geo   = SoftVertexStitch{}.create_geometry(
        {anchor_slot, weight_slot}, pairs, Kappa, RestLength, breaking_force);
    auto [stitch_slot, rest2] = scene.objects().create("stitch")->geometries().create(geo);

    world.init(scene);
    REQUIRE(world.is_valid());
    while(world.frame() < 50)
    {
        world.advance();
        REQUIRE(world.is_valid());
    }
    world.retrieve();

    auto sc = weight_slot->geometry().as<SimplicialComplex>();
    return {broken_state(*stitch_slot)[0], -sc->positions().view()[0].y() - RestLength};
}

// ---------------------------------------------------------------------------
// A strip peeled off a fixed strip, starting from one end of the seam
// ---------------------------------------------------------------------------
constexpr IndexT SeamLength = 8;
constexpr Float  Gap        = 0.02;

struct PeelResult
{
    vector<vector<IndexT>> is_broken;  // per frame
    vector<Vector3>        final_positions;
    bool                   recovered = false;
};

PeelResult peel(const fs::path&      workspace,
                Float                breaking_force,
                SizeT                end_frame,
                bool                 dump          = false,
                std::optional<SizeT> recover_frame = std::nullopt)
{
    Engine engine{"cuda", workspace.string()};
    World  world{engine};
    Scene  scene{accurate_config()};

    NeoHookeanShell        nhs;
    SoftPositionConstraint spc;
    auto moduli = ElasticModuli2D::youngs_poisson(1.0_MPa, 0.49);

    auto lower = grid(SeamLength, 2, 0.1, 0.0);
    nhs.apply_to(lower, moduli, 1e3);
    std::ranges::fill(view(*lower.vertices().find<IndexT>(builtin::is_fixed)), 1);

    auto upper = grid(SeamLength, 2, 0.1, Gap);
    nhs.apply_to(upper, moduli, 1e3);
    spc.apply_to(upper, 100.0);

    auto lower_obj           = scene.objects().create("lower");
    auto upper_obj           = scene.objects().create("upper");
    auto [lower_slot, rest0] = lower_obj->geometries().create(lower);
    auto [upper_slot, rest1] = upper_obj->geometries().create(upper);

    // The peeled end is the last stitch, so that the order of breaking is the
    // opposite of the index order.
    vector<Vector2i> pairs;
    for(IndexT i = 0; i < SeamLength; ++i)
    {
        IndexT v = (SeamLength - 1 - i) * 2;
        pairs.push_back(Vector2i{v, v});
    }
    auto geo = SoftVertexStitch{}.create_geometry(
        {lower_slot, upper_slot}, pairs, Kappa, Gap, breaking_force);
    auto [stitch_slot, rest2] = scene.objects().create("stitch")->geometries().create(geo);

    // lift the first two vertices
    scene.animator().insert(
        *upper_obj,
        [](Animation::UpdateInfo& info)
        {
            auto sc = info.geo_slots()[0]->geometry().as<SimplicialComplex>();
            auto is_constrained =
                view(*sc->vertices().find<IndexT>(builtin::is_constrained));
            auto aim = view(*sc->vertices().find<Vector3>(builtin::aim_position));
            for(IndexT j = 0; j < 2; ++j)
            {
                is_constrained[j] = 1;
                aim[j] = Vector3{0, j * 0.1, Gap + 0.005 * info.frame()};
            }
        });

    world.init(scene);
    REQUIRE(world.is_valid());

    PeelResult result;
    if(recover_frame)
    {
        result.recovered = world.recover(*recover_frame);
        if(!result.recovered)
            return result;
        REQUIRE(world.frame() == *recover_frame);
        world.retrieve();
        result.is_broken.push_back(broken_state(*stitch_slot));
    }

    while(world.frame() < end_frame)
    {
        world.advance();
        REQUIRE(world.is_valid());
        if(dump)
            REQUIRE(world.dump());
        world.retrieve();
        result.is_broken.push_back(broken_state(*stitch_slot));
    }

    auto positions =
        upper_slot->geometry().as<SimplicialComplex>()->positions().view();
    result.final_positions.assign(positions.begin(), positions.end());
    return result;
}

Float max_position_diff(const vector<Vector3>& a, const vector<Vector3>& b)
{
    REQUIRE(a.size() == b.size());
    Float max_diff = 0.0;
    for(SizeT i = 0; i < a.size(); ++i)
        max_diff = std::max(max_diff, (a[i] - b[i]).norm());
    return max_diff;
}
}  // namespace

TEST_CASE("95_breakable_soft_vertex_stitch", "[fem][stitch][breaking]")
{
    SECTION("holds_just_below_the_limit")
    {
        auto result = hang_weight(1.05 * Weight);
        CHECK(result.is_broken == 0);
        CHECK(result.distance == Catch::Approx(Weight / Kappa).epsilon(1e-2));
    }

    SECTION("breaks_just_above_the_limit")
    {
        auto result = hang_weight(0.95 * Weight);
        CHECK(result.is_broken == 1);
        CHECK(result.distance > 10 * Weight / Kappa);
    }
}

TEST_CASE("95_peeled_soft_vertex_stitch", "[fem][stitch][breaking]")
{
    auto workspace = fs::path(AssetDir::output_path("apps/tests/sim_case/95_peel"));

    SECTION("breaks_in_order_from_the_peeled_end")
    {
        auto result = peel(workspace, 5.0, 60);

        SizeT last_count = 0;
        for(auto& is_broken : result.is_broken)
        {
            REQUIRE(is_broken.size() == SeamLength);
            // the broken stitches are one run from the peeled (last) end
            CHECK(std::ranges::is_sorted(is_broken));
            auto count = broken_count(is_broken);
            CHECK(count >= last_count);
            CHECK(count <= last_count + 1);
            last_count = count;
        }
        CHECK(last_count >= 3);
    }

    SECTION("unreached_limit_changes_nothing")
    {
        auto unbreakable = peel(workspace, Infinity, 20);
        auto strong      = peel(workspace, 1e12, 20);

        CHECK(unbreakable.is_broken.back().empty());
        CHECK(broken_count(strong.is_broken.back()) == 0);
        CHECK(max_position_diff(unbreakable.final_positions, strong.final_positions) < 1e-6);
    }
}

TEST_CASE("95_breakable_soft_vertex_stitch_recover", "[fem][stitch][breaking][recover]")
{
    // Leave room for the per-system checkpoint filenames in deep Windows checkouts.
    auto workspace = fs::path(AssetDir::output_path("apps/tests/sim_case/95_recover"));
    fs::remove_all(workspace / "dump");

    constexpr SizeT EndFrame     = 40;
    constexpr SizeT RecoverFrame = 25;

    auto baseline = peel(workspace, 5.0, EndFrame, true);
    auto resumed  = peel(workspace, 5.0, EndFrame, false, RecoverFrame);

    REQUIRE(resumed.recovered);

    // some are broken and some are not
    auto& at_recover = baseline.is_broken[RecoverFrame - 1];
    REQUIRE(broken_count(at_recover) > 0);
    REQUIRE(broken_count(at_recover) < SeamLength);

    CHECK(resumed.is_broken.front() == at_recover);
    CHECK(resumed.is_broken.back() == baseline.is_broken.back());
    CHECK(max_position_diff(baseline.final_positions, resumed.final_positions) < 1e-6);
}

TEST_CASE("95_broken_soft_vertex_stitch_contact", "[fem][stitch][breaking][contact]")
{
    auto output_path = AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE);

    Engine engine{"cuda", output_path};
    World  world{engine};

    auto config                             = test::Scene::default_config();
    config["gravity"]                       = Vector3{0, 0, 0};
    config["dt"]                            = 0.01;
    config["contact"]["enable"]             = true;
    config["contact"]["friction"]["enable"] = false;
    config["contact"]["d_hat"]              = 0.01;
    test::Scene::dump_config(config, output_path);

    Scene scene{config};
    scene.contact_tabular().default_model(0.0, 1.0_GPa);
    auto default_element = scene.contact_tabular().default_element();

    NeoHookeanShell        nhs;
    SoftPositionConstraint spc;
    auto moduli = ElasticModuli2D::youngs_poisson(1.0_MPa, 0.49);

    // The sheets start further apart than d_hat plus their thicknesses, and the
    // stitches are at rest there, so contact stays enabled between them.
    constexpr IndexT N = 4;

    auto lower = grid(N, N, 0.1, 0.0);
    nhs.apply_to(lower, moduli, 1e3);
    std::ranges::fill(view(*lower.vertices().find<IndexT>(builtin::is_fixed)), 1);
    default_element.apply_to(lower);

    auto upper = grid(N, N, 0.1, Gap);
    nhs.apply_to(upper, moduli, 1e3);
    spc.apply_to(upper, 100.0);
    default_element.apply_to(upper);

    auto lower_obj           = scene.objects().create("lower");
    auto upper_obj           = scene.objects().create("upper");
    auto [lower_slot, rest0] = lower_obj->geometries().create(lower);
    auto [upper_slot, rest1] = upper_obj->geometries().create(upper);

    vector<Vector2i> pairs;
    for(IndexT i = 0; i < N * N; ++i)
        pairs.push_back(Vector2i{i, i});
    auto geo = SoftVertexStitch{}.create_geometry(
        {lower_slot, upper_slot}, pairs, Kappa, Gap, 1.0);
    auto [stitch_slot, rest2] = scene.objects().create("stitch")->geometries().create(geo);

    // Lift the upper sheet to tear it off, then push it below the lower one.
    constexpr SizeT LiftEnd   = 20;
    constexpr SizeT PushBegin = 30;
    constexpr SizeT PushEnd   = 60;
    constexpr SizeT EndFrame  = 80;
    constexpr Float Lift      = 0.05;

    scene.animator().insert(
        *upper_obj,
        [](Animation::UpdateInfo& info)
        {
            auto sc = info.geo_slots()[0]->geometry().as<SimplicialComplex>();
            auto is_constrained =
                view(*sc->vertices().find<IndexT>(builtin::is_constrained));
            auto aim = view(*sc->vertices().find<Vector3>(builtin::aim_position));

            Float up = std::min(Float(info.frame()) / LiftEnd, 1.0);
            Float down = std::clamp(
                (Float(info.frame()) - PushBegin) / (PushEnd - PushBegin), 0.0, 1.0);
            Float z = Gap + Lift * up - (2 * Lift + Gap) * down;

            for(IndexT i = 0; i < N; ++i)
                for(IndexT j = 0; j < N; ++j)
                {
                    is_constrained[i * N + j] = 1;
                    aim[i * N + j]            = Vector3{i * 0.1, j * 0.1, z};
                }
        });

    world.init(scene);
    REQUIRE(world.is_valid());

    Float max_z = 0.0;
    while(world.frame() < EndFrame)
    {
        world.advance();
        REQUIRE(world.is_valid());
        world.retrieve();

        auto positions =
            upper_slot->geometry().as<SimplicialComplex>()->positions().view();
        Float min_z = Infinity;
        max_z       = -Infinity;
        for(auto& p : positions)
        {
            min_z = std::min(min_z, p.z());
            max_z = std::max(max_z, p.z());
        }

        CHECK(min_z > 0.0);                // not passed through
        CHECK(max_z < Gap + Lift + 0.01);  // not thrown away
        if(world.frame() == PushBegin)
            CHECK(broken_count(broken_state(*stitch_slot)) == N * N);
    }
    // pushed into contact
    CHECK(max_z < Gap);
}
