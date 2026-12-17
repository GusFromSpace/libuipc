/*
 * NVIDIA contributions: line-search energy launch on the provided stream.
 *
 * The NVIDIA notice applies to the contributions described above, not to the
 * pre-existing libuipc or other contributors' code.
 */

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <inter_primitive_effect_system/inter_primitive_constitution.h>
#include <inter_primitive_effect_system/constitutions/soft_vertex_stitch_function.h>
#include <inter_primitive_effect_system/constitutions/soft_vertex_stitch_breaking.h>
#include <global_geometry/global_vertex_manager.h>
#include <time_integrator/time_integrator.h>
#include <sim_engine.h>
#include <uipc/builtin/attribute_name.h>
#include <utils/dump_utils.h>
#include <utils/matrix_assembler.h>
#include <utils/make_spd.h>
#include <limits>

namespace uipc::backend::cuda
{
namespace
{
    __global__ void SoftVertexStitch_do_compute_energy_kernel(
        cuda_tool::CBufferView<Vector2i> topos,
        cuda_tool::CBufferView<Vector3>  xs,
        cuda_tool::CBufferView<Float>    kappas,
        cuda_tool::CBufferView<Float>    rest_lengths,
        cuda_tool::BufferView<Float>     Es,
        Float                            dt,
        int                              n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        const Vector2i& PP  = topos(I);
        Float           Kt2 = kappas(I) * dt * dt;
        Float           L0  = rest_lengths(I);
        Vector3         dx  = xs(PP[0]) - xs(PP[1]);
        if(L0 == 0.0)
        {
            Es(I) = 0.5 * Kt2 * dx.squaredNorm();
        }
        else
        {
            Float dist = dx.norm();
            Float diff = dist - L0;
            Es(I)      = 0.5 * Kt2 * diff * diff;
        }
    }

    template <SizeT StencilSize, SizeT HalfHessianSize>
    __global__ void SoftVertexStitch_do_compute_gradient_hessian_kernel(
        cuda_tool::CBufferView<Vector2i>          topos,
        cuda_tool::CBufferView<Vector3>           xs,
        cuda_tool::CBufferView<Float>             kappas,
        cuda_tool::CBufferView<Float>             rest_lengths,
        cuda_tool::DoubletVectorView<Float, 3>    G3s,
        cuda_tool::TripletMatrixView<Float, 3, 3> H3x3s,
        Float                                     dt,
        bool                                      gradient_only,
        bool                                      project_hessian,
        int                                       n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        namespace SVS = sym::soft_vertex_stitch;

        Vector6         X;
        const Vector2i& PP = topos(I);
        for(int i = 0; i < 2; ++i)
            X.segment<3>(3 * i) = xs(PP[i]);

        Float   Kt2 = kappas(I) * dt * dt;
        Float   L0  = rest_lengths(I);
        Vector3 dx  = X.head<3>() - X.tail<3>();

        Vector6   G;
        Matrix6x6 H;

        if(L0 == 0.0)
        {
            // Harmonic energy: E = 0.5 * k * ||dx||^2
            // G = k * [dx; -dx],  H = k * [[I,-I],[-I,I]]
            G.head<3>() = Kt2 * dx;
            G.tail<3>() = -Kt2 * dx;

            if(!gradient_only)
            {
                Matrix3x3 blk       = Kt2 * Matrix3x3::Identity();
                H.block<3, 3>(0, 0) = blk;
                H.block<3, 3>(0, 3) = -blk;
                H.block<3, 3>(3, 0) = -blk;
                H.block<3, 3>(3, 3) = blk;
            }
        }
        else if(dx.squaredNorm() == 0.0)
        {
            G.setZero();
            H.setZero();
        }
        else
        {
            SVS::dEdX(G, Kt2, X, L0);
            if(!gradient_only)
            {
                SVS::ddEddX(H, Kt2, X, L0);
            }
        }

        DoubletVectorAssembler VA{G3s};
        VA.segment<StencilSize>(I * StencilSize).write(PP, G);

        if(gradient_only)
            return;

        if(project_hessian)
            make_spd(H);
        TripletMatrixAssembler MA{H3x3s};
        MA.half_block<StencilSize>(I * HalfHessianSize).write(PP, H);
    }

    // Tension over breaking force. A compressed stitch carries no tension, and
    // a broken one has zero stiffness.
    __global__ void SoftVertexStitch_compute_load_ratios_kernel(
        cuda_tool::CBufferView<Vector2i> topos,
        cuda_tool::CBufferView<Vector3>  xs,
        cuda_tool::CBufferView<Float>    kappas,
        cuda_tool::CBufferView<Float>    rest_lengths,
        cuda_tool::CBufferView<Float>    breaking_forces,
        cuda_tool::BufferView<Float>     load_ratios,
        int                              n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        const Vector2i& PP      = topos(I);
        Float           dist    = (xs(PP[0]) - xs(PP[1])).norm();
        Float           stretch = dist - rest_lengths(I);
        Float           tension = stretch > 0.0 ? kappas(I) * stretch : 0.0;
        load_ratios(I)          = tension / breaking_forces(I);
    }
}  // namespace

class SoftVertexStitch : public InterPrimitiveConstitution
{
  public:
    static constexpr U64   ConstitutionUID = 22;
    static constexpr SizeT StencilSize     = 2;
    static constexpr SizeT HalfHessianSize = StencilSize * (StencilSize + 1) / 2;

    using InterPrimitiveConstitution::InterPrimitiveConstitution;

    U64 get_uid() const noexcept override { return ConstitutionUID; }

    void do_build(BuildInfo& info) override
    {
        on_write_scene([this] { write_scene(); });
    }

    cuda_tool::DeviceBuffer<Vector2i> topos;
    cuda_tool::DeviceBuffer<Float>    kappas;
    cuda_tool::DeviceBuffer<Float>    rest_lengths;

    vector<Vector2i> h_topos;
    vector<Float>    h_kappas;
    vector<Float>    h_rest_lengths;

    // Breaking, only used if some stitch geometry has `breaking_force`.
    // A broken stitch keeps its slot and gets zero stiffness in `kappas`,
    // while `h_kappas` keeps the authored value.
    struct BreakableGeometry
    {
        IndexT geo_id = -1;
        SizeT  offset = 0;
        SizeT  count  = 0;
    };

    bool                              breakable = false;
    vector<BreakableGeometry>         breakable_geos;
    vector<Float>                     h_breaking_forces;
    vector<IndexT>                    h_is_broken;
    vector<Float>                     h_load_ratios;
    vector<IndexT>                    h_breaking;
    soft_vertex_stitch::SeamNeighbors seam_neighbors;
    cuda_tool::DeviceBuffer<Float>    breaking_forces;
    cuda_tool::DeviceBuffer<Float>    load_ratios;
    BufferDump                        dump_is_broken;

    cuda_tool::CBufferView<Float>              energies;
    cuda_tool::CDoubletVectorView<Float, 3>    gradients;
    cuda_tool::CTripletMatrixView<Float, 3, 3> hessians;

    void do_init(FilteredInfo& info) override
    {
        list<Vector2i> topo_buffer;
        list<Float>    kappa_buffer;
        list<Float>    rest_length_buffer;
        list<Float>    breaking_force_buffer;
        list<IndexT>   is_broken_buffer;
        vector<IndexT> stitched_geo_ids;

        auto geo_slots    = world().scene().geometries();
        using ForEachInfo = InterPrimitiveConstitutionManager::ForEachInfo;
        info.for_each(
            geo_slots,
            [&](const ForEachInfo& I, geometry::Geometry& geo)
            {
                auto topo = geo.instances().find<Vector2i>(builtin::topo);
                UIPC_ASSERT(topo, "SoftVertexStitch requires attribute `topo` on instances()");
                auto geo_ids = geo.meta().find<Vector2i>("geo_ids");
                UIPC_ASSERT(geo_ids, "SoftVertexStitch requires attribute `geo_ids` on meta()");
                auto kappa = geo.instances().find<Float>("kappa");
                UIPC_ASSERT(kappa, "SoftVertexStitch requires attribute `kappa` on instances()");
                auto rest_length = geo.instances().find<Float>("rest_length");
                UIPC_ASSERT(rest_length, "SoftVertexStitch requires attribute `rest_length` on instances()");
                Vector2i ids = geo_ids->view()[0];

                auto l_slot = info.geo_slot(ids[0]);
                auto r_slot = info.geo_slot(ids[1]);

                auto l_geo = l_slot->geometry().as<geometry::SimplicialComplex>();
                UIPC_ASSERT(l_geo,
                            "SoftVertexStitch requires simplicial complex geometry, but yours {} ({})",
                            l_slot->geometry().type(),
                            l_slot->id());
                auto r_geo = r_slot->geometry().as<geometry::SimplicialComplex>();
                UIPC_ASSERT(r_geo,
                            "SoftVertexStitch requires simplicial complex geometry, but yours {} ({})",
                            r_slot->geometry().type(),
                            r_slot->id());

                auto l_offset = l_geo->meta().find<IndexT>(builtin::global_vertex_offset);
                UIPC_ASSERT(l_offset,
                            "SoftVertexStitch requires attribute `global_vertex_offset` on meta() of geometry {} ({})",
                            l_slot->geometry().type(),
                            l_slot->id());
                IndexT l_offset_v = l_offset->view()[0];
                auto r_offset = r_geo->meta().find<IndexT>(builtin::global_vertex_offset);
                UIPC_ASSERT(r_offset,
                            "SoftVertexStitch requires attribute `global_vertex_offset` on meta() of geometry {} ({})",
                            r_slot->geometry().type(),
                            r_slot->id());
                IndexT r_offset_v = r_offset->view()[0];

                auto topo_view = topo->view();
                for(auto& v : topo_view)
                {
                    topo_buffer.push_back(Vector2i{v[0] + l_offset_v, v[1] + r_offset_v});
                }

                auto kappa_view = kappa->view();
                for(auto kappa : kappa_view)
                {
                    kappa_buffer.push_back(kappa);
                }

                auto rest_length_view = rest_length->view();
                for(auto rl : rest_length_view)
                {
                    UIPC_ASSERT(rl >= 0, "rest_length must be non-negative");
                    rest_length_buffer.push_back(rl);
                }

                stitched_geo_ids.push_back(ids[0]);
                stitched_geo_ids.push_back(ids[1]);

                auto breaking_force = geo.instances().find<Float>("breaking_force");
                if(!breaking_force)
                {
                    // unbreakable
                    breaking_force_buffer.resize(
                        topo_buffer.size(), std::numeric_limits<Float>::infinity());
                    is_broken_buffer.resize(topo_buffer.size(), 0);
                    return;
                }

                // The adjoint does not replay which stitches were broken in a
                // recorded frame, its Hessian would use the final state.
                if(engine().has_diff_system())
                    throw SimEngineException(
                        "Differentiation with a breakable SoftVertexStitch is not implemented; "
                        "remove the `breaking_force` attribute or set diff_sim/enable to 0.");

                for(auto bf : breaking_force->view())
                {
                    UIPC_ASSERT_THROW(bf > 0,
                                      "SoftVertexStitch: `breaking_force` must be positive, but geometry {} has {}",
                                      I.geo_info().geo_id,
                                      bf);
                    breaking_force_buffer.push_back(bf);
                }

                auto is_broken = geo.instances().find<IndexT>("is_broken");
                if(!is_broken)
                    is_broken = geo.instances().create<IndexT>("is_broken", 0);
                for(auto broken : is_broken->view())
                    is_broken_buffer.push_back(broken ? 1 : 0);

                breakable = true;
                breakable_geos.push_back(
                    BreakableGeometry{.geo_id = I.geo_info().geo_id,
                                      .offset = topo_buffer.size() - topo_view.size(),
                                      .count = topo_view.size()});

                warn_if_contact_disabled(
                    *l_geo, *r_geo, topo_view, I.geo_info().geo_id);
            });

        h_topos.resize(topo_buffer.size());
        std::ranges::move(topo_buffer, h_topos.begin());
        topos.copy_from(h_topos);

        h_kappas.resize(kappa_buffer.size());
        std::ranges::move(kappa_buffer, h_kappas.begin());
        kappas.copy_from(h_kappas);

        h_rest_lengths.resize(rest_length_buffer.size());
        std::ranges::move(rest_length_buffer, h_rest_lengths.begin());
        rest_lengths.copy_from(h_rest_lengths);

        if(!breakable)
            return;

        h_breaking_forces.resize(breaking_force_buffer.size());
        std::ranges::move(breaking_force_buffer, h_breaking_forces.begin());
        breaking_forces.copy_from(h_breaking_forces);

        h_is_broken.resize(is_broken_buffer.size());
        std::ranges::move(is_broken_buffer, h_is_broken.begin());
        load_ratios.resize(h_topos.size());

        init_seam_neighbors(info, stitched_geo_ids);
        upload_kappas();
    }

    // Collect the mesh edges of the stitched geometries in global vertex ids.
    void init_seam_neighbors(FilteredInfo& info, vector<IndexT>& geo_ids)
    {
        std::ranges::sort(geo_ids);
        geo_ids.erase(std::unique(geo_ids.begin(), geo_ids.end()), geo_ids.end());

        vector<Vector2i> edges;
        for(auto geo_id : geo_ids)
        {
            auto geo_slot = info.geo_slot(geo_id);
            auto sc = geo_slot->geometry().as<geometry::SimplicialComplex>();
            if(sc->edges().size() == 0)
                continue;
            auto offset =
                sc->meta().find<IndexT>(builtin::global_vertex_offset)->view()[0];
            for(auto& e : sc->edges().topo().view())
                edges.push_back(Vector2i{e[0] + offset, e[1] + offset});
        }
        seam_neighbors.build(h_topos, edges);
    }

    // Contact between the two sides is what keeps them apart once a stitch is
    // broken. The contact tabular is fixed after init, so say it here.
    void warn_if_contact_disabled(const geometry::SimplicialComplex& l_geo,
                                  const geometry::SimplicialComplex& r_geo,
                                  span<const Vector2i>               topo,
                                  IndexT                             geo_id)
    {
        auto scene = world().scene();
        if(!scene.config().find<IndexT>("contact/enable")->view()[0])
            return;

        auto contact_element = [](const geometry::SimplicialComplex& sc, IndexT v) -> IndexT
        {
            if(auto vert_ce = sc.vertices().find<IndexT>(builtin::contact_element_id))
                return vert_ce->view()[v];
            if(auto meta_ce = sc.meta().find<IndexT>(builtin::contact_element_id))
                return meta_ce->view()[0];
            return 0;
        };

        SizeT disabled = 0;
        for(auto& v : topo)
        {
            auto model = scene.contact_tabular().at(contact_element(l_geo, v[0]),
                                                    contact_element(r_geo, v[1]));
            if(!model.is_enabled())
                ++disabled;
        }

        if(disabled > 0)
            logger::warn("SoftVertexStitch: {} of {} breakable stitches in geometry {} join vertices whose contact is disabled in the contact tabular. "
                         "The two sides can pass through each other after these stitches break.",
                         disabled,
                         topo.size(),
                         geo_id);
    }

    void upload_kappas()
    {
        auto active_kappas = h_kappas;
        for(SizeT i = 0; i < active_kappas.size(); ++i)
            if(h_is_broken[i])
                active_kappas[i] = 0.0;
        kappas.copy_from(active_kappas);
    }

    // Called once per frame, after the Newton loop, so the energy of a frame
    // does not change while it is minimized.
    void update_broken_state(cuda_tool::CBufferView<Vector3> positions)
    {
        using namespace cuda_tool;

        int n = (int)topos.size();
        if(!breakable || n == 0)
            return;

        auto k = SoftVertexStitch_compute_load_ratios_kernel;
        k<<<best_grid_dim(n, k), best_block_dim(k), 0, nullptr>>>(topos.cview(),
                                                                  positions,
                                                                  kappas.cview(),
                                                                  rest_lengths.cview(),
                                                                  breaking_forces.cview(),
                                                                  load_ratios.view(),
                                                                  n);
        CUDA_TOOL_CHECK(cudaGetLastError());
        load_ratios.copy_to(h_load_ratios);

        soft_vertex_stitch::select_breaking_stitches(h_load_ratios, seam_neighbors, h_breaking);
        if(h_breaking.empty())
            return;

        for(auto i : h_breaking)
            h_is_broken[i] = 1;
        upload_kappas();
        logger::info("SoftVertexStitch: {} stitches broke in this frame.",
                     h_breaking.size());
    }

    void write_scene()
    {
        if(!breakable)
            return;

        auto scene = world().scene();
        for(auto& info : breakable_geos)
        {
            auto geo_slot = scene.find_geometry(info.geo_id);
            if(!geo_slot)
                continue;
            auto is_broken = geo_slot->geometry().instances().find<IndexT>("is_broken");
            if(!is_broken || is_broken->size() != info.count)
                continue;
            auto src = span{h_is_broken}.subspan(info.offset, info.count);
            std::ranges::copy(src, view(*is_broken).begin());
        }
    }

    bool do_dump(DumpInfo& info) override
    {
        if(!breakable)
            return true;

        auto path = info.dump_path(UIPC_RELATIVE_SOURCE_FILE);
        return dump_is_broken.dump(fmt::format("{}is_broken.{}", path, info.frame()),
                                   span<const IndexT>{h_is_broken});
    }

    bool do_try_recover(RecoverInfo& info) override
    {
        if(!breakable)
            return true;

        auto path = info.dump_path(UIPC_RELATIVE_SOURCE_FILE);
        return dump_is_broken.load<IndexT>(
                   fmt::format("{}is_broken.{}", path, info.frame()))
               && dump_is_broken.view<IndexT>().size() == h_is_broken.size();
    }

    void do_apply_recover(RecoverInfo& info) override
    {
        if(!breakable)
            return;

        dump_is_broken.apply_to(h_is_broken);
        upload_kappas();
    }

    void do_clear_recover(RecoverInfo& info) override
    {
        dump_is_broken.clean_up();
    }

    void do_report_energy_extent(EnergyExtentInfo& info) override
    {
        info.energy_count(topos.size());
    }

    void do_compute_energy(ComputeEnergyInfo& info) override
    {
        using namespace cuda_tool;

        energies = info.energies();

        auto k = SoftVertexStitch_do_compute_energy_kernel;
        int  n = (int)topos.size();
        if(n > 0)
        {
            k<<<best_grid_dim(n, k), best_block_dim(k), 0, info.stream()>>>(
                topos.cview(),
                info.positions().cviewer(),
                kappas.cview(),
                rest_lengths.cview(),
                info.energies().viewer(),
                info.dt(),
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }

    void do_report_gradient_hessian_extent(GradientHessianExtentInfo& info) override
    {
        info.gradient_count(StencilSize * topos.size());

        if(info.gradient_only())
            return;

        info.hessian_count(HalfHessianSize * topos.size());
    }

    void do_compute_gradient_hessian(ComputeGradientHessianInfo& info) override
    {
        using namespace cuda_tool;
        namespace SVS = sym::soft_vertex_stitch;

        gradients = info.gradients();
        hessians  = info.hessians();

        auto k = SoftVertexStitch_do_compute_gradient_hessian_kernel<StencilSize, HalfHessianSize>;
        int n = (int)topos.size();
        if(n > 0)
        {
            k<<<best_grid_dim(n, k), best_block_dim(k), 0, nullptr>>>(
                topos.cview(),
                info.positions().cviewer(),
                kappas.cview(),
                rest_lengths.cview(),
                info.gradients().viewer(),
                info.hessians().viewer(),
                info.dt(),
                info.gradient_only(),
                info.project_hessian(),
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }
};

REGISTER_SIM_SYSTEM(SoftVertexStitch);

class SoftVertexStitchTimeIntegrator final : public TimeIntegrator
{
  public:
    using TimeIntegrator::TimeIntegrator;

    SimSystemSlot<SoftVertexStitch>    stitch;
    SimSystemSlot<GlobalVertexManager> global_vertex_manager;

    void do_build(BuildInfo& info) override
    {
        stitch                = require<SoftVertexStitch>();
        global_vertex_manager = require<GlobalVertexManager>();
    }

    void do_init(InitInfo& info) override {}

    void do_predict_dof(PredictDofInfo& info) override {}

    void do_update_state(UpdateVelocityInfo& info) override
    {
        stitch->update_broken_state(global_vertex_manager->positions());
    }
};

REGISTER_SIM_SYSTEM(SoftVertexStitchTimeIntegrator);
}  // namespace uipc::backend::cuda
