# Soft Vertex Stitch

**Soft Vertex Stitch** is an inter-primitive constitutive model that connects pairs of vertices from two separate meshes using spring-like energy. Each (vertex, vertex) pair forms a 2-point stencil with either a harmonic potential or a distance-based spring potential.

The first mesh provides a set of vertices and the second mesh provides a corresponding set of vertices. For each paired vertex $\mathbf{x}_0$ (from the first mesh) and $\mathbf{x}_1$ (from the second mesh), a soft constraint is created.

## #22 SoftVertexStitch

### Harmonic Energy (rest length $L_0 = 0$)

When the rest length is zero, a simple harmonic energy is used:

$$
E = \frac{\kappa}{2} \|\mathbf{x}_0 - \mathbf{x}_1\|^2
$$

This form has no singularity at zero distance, making it ideal for stitching vertices that should coincide.

### Distance-Based Energy (rest length $L_0 > 0$)

When a nonzero rest length is specified, the energy penalizes deviations from the rest length:

$$
E = \frac{\kappa}{2} \left(\|\mathbf{x}_0 - \mathbf{x}_1\| - L_0\right)^2
$$

where:

- $\kappa$ is the stiffness parameter
- $L_0$ is the rest length of the spring
- $\mathbf{x}_0$, $\mathbf{x}_1$ are the vertex positions from the two meshes

### Gradient and Hessian

For the harmonic case ($L_0 = 0$), the gradient and Hessian have simple closed forms:

$$
\mathbf{G} = \kappa
\begin{bmatrix}
\mathbf{x}_0 - \mathbf{x}_1 \\
\mathbf{x}_1 - \mathbf{x}_0
\end{bmatrix}, \quad
\mathbf{H} = \kappa
\begin{bmatrix}
\mathbf{I} & -\mathbf{I} \\
-\mathbf{I} & \mathbf{I}
\end{bmatrix}
$$

For the distance-based case ($L_0 > 0$), the gradient and Hessian are computed symbolically (generated via SymPy) and projected to positive semi-definite form.

### Breaking

A stitch can have an optional breaking force $F_{\max}$. Its load ratio is its tension divided by this force:

$$
r = \frac{\kappa \max\left(\|\mathbf{x}_0 - \mathbf{x}_1\| - L_0, 0\right)}{F_{\max}}
$$

$\kappa$ times the stretch is a force, so $F_{\max}$ is in newtons and does not depend on the time step. A compressed stitch has no tension and never breaks.

The load ratios are evaluated once per frame, after the Newton iterations of the frame have finished, so the energy never changes while it is being minimized. A stitch with $r > 1$ breaks if no neighbor has a larger load ratio; if two ratios are equal, the stitch with the lower index breaks. Two stitches are neighbors if they share a vertex, or if an edge of one of the stitched meshes joins a vertex of one to a vertex of the other. The remaining stitches are evaluated again in the next frame, after the load has been redistributed.

A broken stitch has zero stiffness from the next frame on and never heals.

- A crack front advances by about one stitch per frame at most, so its largest speed depends on the distance between the stitches and on `dt`. Use a smaller `dt` for a faster crack.
- If the stitched vertices are not joined by mesh edges, for example when only every second vertex of a seam is stitched, the stitches are not neighbors and break independently of each other.
- The tension is as accurate as the solution of the frame. With a large $\kappa$, reduce `newton/velocity_tol` if the breaking force has to be met precisely: a position error $\delta$ changes the tension by up to $\kappa\delta$ for each of the two vertices.

#### Contact after breaking

Breaking a stitch does not change the contact between the two sides. The contact tabular is read when the world is initialized, so contact that is disabled for the stitched vertices **stays disabled after their stitches break**, and the two sides can pass through each other there. The backend logs a warning in this case.

For stitches that can break, keep contact enabled between the two meshes:

1. Place the stitched vertices further apart than `d_hat` plus the thicknesses of both sides. Vertices that coincide or are closer than their thicknesses are rejected by the sanity check when contact is enabled.
2. Set `rest_length` to that distance.

The stitches and the contact are then both free of load in the initial state. With `rest_length` 0 the stitches would pull the sides against the contact barrier instead, and that standing tension, about $\kappa$ times the gap, counts toward the breaking force.

## Attributes

On `instances`:

- `topo`: vertex index pairs $(\mathbf{x}_0, \mathbf{x}_1)$ identifying stitched vertices
- `kappa`: $\kappa$, the stiffness of the stitch constraint
- `rest_length`: $L_0$, the rest length of the spring (0 for harmonic energy)
- `breaking_force` (optional): $F_{\max}$ in newtons, positive. Without this attribute the stitches of the geometry never break. Use infinity for single stitches that must not break
- `is_broken` (optional, only with `breaking_force`): 1 if the stitch is broken, otherwise 0. It is read when the world is initialized, so a stitch can start broken, and is updated by `world.retrieve()`. The broken state is part of `world.dump()` and `world.recover()`

`SoftVertexStitch.create_geometry` creates `breaking_force` and `is_broken` if its argument `breaking_force` is finite.

Stitches with `breaking_force` are not supported in a differentiable simulation: `world.init()` fails, because the adjoint does not replay which stitches were broken in each frame.

## Python Input

Both `SoftVertexStitch.create_geometry` overloads accept `stitched_vert_ids`
as an integer array of shape `(N, 2)` or `(N, 2, 1)`. Each row identifies one
vertex in each geometry; IDs must fit in `int32` and be valid vertex indices
in the corresponding geometry.

The binding converts `int64` arrays and non-contiguous views to contiguous
`int32` storage as needed, retaining that storage throughout the call.
The returned geometry owns a copy of the index pairs in `instances.topo`;
changing or releasing the input afterward does not change the stitches.
