#pragma once
#include <uipc/common/type_define.h>
#include <uipc/common/span.h>
#include <uipc/common/unordered_map.h>
#include <uipc/common/vector.h>
#include <algorithm>

namespace uipc::backend::cuda::soft_vertex_stitch
{
/**
 * @brief Neighbors of every stitch along its seam, in compressed row storage.
 *
 * Two stitches are neighbors if they share a vertex, or if a mesh edge joins
 * a vertex of one to a vertex of the other. Vertex ids are global, so stitches
 * of different stitch geometries can be neighbors too.
 */
class SeamNeighbors
{
  public:
    void build(span<const Vector2i> stitches, span<const Vector2i> edges)
    {
        const auto count = static_cast<IndexT>(stitches.size());

        unordered_map<IndexT, vector<IndexT>> vertex_to_stitches;
        for(IndexT i = 0; i < count; ++i)
        {
            vertex_to_stitches[stitches[i][0]].push_back(i);
            vertex_to_stitches[stitches[i][1]].push_back(i);
        }

        vector<vector<IndexT>> adjacency(stitches.size());

        auto connect = [&](const vector<IndexT>& ls, const vector<IndexT>& rs)
        {
            for(IndexT l : ls)
                for(IndexT r : rs)
                    if(l != r)
                    {
                        adjacency[l].push_back(r);
                        adjacency[r].push_back(l);
                    }
        };

        for(auto&& [vertex, incident] : vertex_to_stitches)
            connect(incident, incident);

        for(const Vector2i& edge : edges)
        {
            auto l = vertex_to_stitches.find(edge[0]);
            auto r = vertex_to_stitches.find(edge[1]);
            if(l != vertex_to_stitches.end() && r != vertex_to_stitches.end())
                connect(l->second, r->second);
        }

        m_offsets.assign(1, 0);
        m_neighbors.clear();
        for(auto& row : adjacency)
        {
            std::ranges::sort(row);
            row.erase(std::unique(row.begin(), row.end()), row.end());
            m_neighbors.insert(m_neighbors.end(), row.begin(), row.end());
            m_offsets.push_back(static_cast<IndexT>(m_neighbors.size()));
        }
    }

    span<const IndexT> operator[](SizeT i) const
    {
        return span<const IndexT>{m_neighbors}.subspan(
            m_offsets[i], m_offsets[i + 1] - m_offsets[i]);
    }

  private:
    vector<IndexT> m_offsets;
    vector<IndexT> m_neighbors;
};

/**
 * @brief Select the stitches that break at the end of a frame.
 *
 * A load ratio is the tension of a stitch divided by its breaking force. An
 * overloaded stitch (ratio > 1) breaks only if no neighbor has a larger ratio;
 * equal ratios are resolved in favor of the lower index. The others are
 * evaluated again after the load has been redistributed, so a crack runs from
 * the peak of the load instead of the whole seam failing in one frame.
 *
 * Broken stitches carry no load, so their ratio must be 0.
 */
inline void select_breaking_stitches(span<const Float>    load_ratios,
                                     const SeamNeighbors& neighbors,
                                     vector<IndexT>&      breaking)
{
    breaking.clear();
    for(SizeT i = 0; i < load_ratios.size(); ++i)
    {
        const Float ratio = load_ratios[i];
        if(!(ratio > 1.0))
            continue;

        const bool is_peak = std::ranges::none_of(
            neighbors[i],
            [&](IndexT j)
            {
                return load_ratios[j] > ratio
                       || (load_ratios[j] == ratio && j < static_cast<IndexT>(i));
            });

        if(is_peak)
            breaking.push_back(static_cast<IndexT>(i));
    }
}
}  // namespace uipc::backend::cuda::soft_vertex_stitch
