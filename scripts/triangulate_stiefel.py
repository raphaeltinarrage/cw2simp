"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/scripts/triangulate_stiefel.py

------------------------------------------------------------------------------------------------------------------------

Triangulation of V(d,n), from the standard CW structure found in [Mosher and Tangora, Cohomology Operations and
Applications in Homotopy Theory, Chapter 5].

We encode an element of V(d,n) as a dxn matrix with orthonormal rows. In addition, in the Triangulation object, such
matrices (referred to as "basis") are endowed with tuples "invariant" and "axes", representing the invariant
        (i1, ..., ir)
of their cell (a sequence of decreasing integers between n and n-k) and the vectors coming from the characteristic map
        RP^{i1} x ... x RP^{ir} -> V(d,n).

------------------------------------------------------------------------------------------------------------------------
"""

from approximation import CellData, simplicial_approximation_to_cw
from cells import (
    generate_invariants_stiefel,
    dimension_cell_stiefel,
    domain_stiefel,
    gluing_map_stiefel,
    inverse_characteristic_map_stiefel,
)
from utils import save_complex

SAVE_COMPLEXES = True

# %% Triangulate V(d,n)

d, n = 2, 4

# Define cells.
cells = []
for i, (n, k, indices) in enumerate(generate_invariants_stiefel(n, d)):
    dim = dimension_cell_stiefel(indices)
    cell = CellData(
        # --- General information --------------------------------------------------------------------------------------
        dimension=dim,
        invariant=(n, k, indices),
        # --- Cell structure -------------------------------------------------------------------------------------------
        domain=domain_stiefel,
        gluing_map=gluing_map_stiefel,
        inverse_characteristic_map=inverse_characteristic_map_stiefel,
        name=f"cell {i}",
        # --- Simplicial approximation ---------------------------------------------------------------------------------
        # method_approximation="weak_star",
        method_approximation="lhom",
        lipschitz_constant_gluing_map=2.0,
        lipschitz_constant_inverse_characteristic_map=1.0,
        method_subdivision="centroid",
        # --- For V(2,4) ---
        nb_points_sphere=[None, None, 3, 250, None, 3000][dim],
        method_sample_sphere="standard_simplex" if dim < 3 else "evenly_spaced",
        # ---  For general V(d,n) ---
        # nb_points_sphere=[None, 6, 50, 250, 500, 1000][dim],
        # method_sample_sphere="evenly_spaced",
        # --- Simplifications ------------------------------------------------------------------------------------------
        delaunay_simplification=dim > 1,
        # delaunay_simplification=False,
        # --- Print ----------------------------------------------------------------------------------------------------
        verbose_gluing=True,
        verbose_approximation=True,
        verbose_homology=True,
    )
    # Only up to the 4-skeleton.
    if dim <= 4:
        cells.append(cell)

# Glue cells.
print(f"\n ------ Triangulate V({d},{n}) ------ ")
tr_cw = simplicial_approximation_to_cw(cells)

# Save complex.
if SAVE_COMPLEXES:
    if n < 4:
        name = f"v{d}-{n}_{tr_cw.st.num_vertices()}"
    else:
        # Only up to the 4-skeleton.
        name = f"v{d}-{n}-{4}_{tr_cw.st.num_vertices()}"
    save_complex(tr_cw.facets, name)

"""
 ------ Triangulate V(2,3) ------ 
 ---- Init cell of dimension 0 ---- 
| Triangulation of 0-cell        | Dim/Verts/Facets/Splx = 0/1/1/1. Cell #0 initialized.
| Homology groups with <gap>     | [ [ 0 ] ]. Duration 0:02.210.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 1 ]. Duration 0:01.346.
 ---- Glue cell of dimension 1 ---- 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 0/2/2/2. Min dist 2.0e+00. Mesh ratio 1.0e+00.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 1/4/3/7. Min dist 6.7e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 1/3/3/6. Cell #1 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 0 ] ]. Duration 0:02.986.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 3, 3 ]. Duration 0:01.519.
 ---- Glue cell of dimension 2 ---- 
| Spherical Delaunay             | Generate 50 points. Duration 0:00.000. Build hull. Duration 0:00.000. Dim/Verts/Facets = 1/50/50.
| Locate in triangulation        | Vertex 50/50. Duration 0:00.012. Count of vertices per facet of cell #1: <2:0, >=2:3.
| Check planner condition        | Facet 50/50... Duration 0:00.007. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem feasible. Duration 0:00.005.
| Delaunay simplification        | Initialize. Duration 0:00.015. Vertex 45/50. Duration 0:00.044.
| Random simplicial map          | The map is simplicial. Attains 3/3 facets of cell #1, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 1/6/6/12. Min dist 6.3e-01. Mesh ratio 4.2e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 2/13/18/61. Min dist 3.1e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 2/10/18/55. Cell #2 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ] ]. Duration 0:02.820.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 10, 27, 18 ]. Duration 0:01.394.
 ---- Glue cell of dimension 3 ---- 
| Spherical Delaunay             | Generate 250 points. Duration 0:00.000. Build hull. Duration 0:00.001. Dim/Verts/Facets = 2/250/496.
| Locate in triangulation        | Vertex 250/250. Duration 0:00.073. Count of vertices per facet of cell #2: <3:4, >=3:14.
| Check planner condition        | Facet 496/496... Duration 0:00.093. Condition satisfied.
| Solve LHom problem             | On 2-skeleton... Problem feasible. Duration 0:00.060.
| Delaunay simplification        | Initialize. Duration 0:00.390. Vertex 181/250. Duration 0:01.526.
| Random simplicial map          | The map is simplicial. Attains 18/18 facets of cell #2, with at least 2 preimages. Duration 0:00.001. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 2/70/136/410. Min dist 2.1e-01. Mesh ratio 1.9e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 3/141/544/2593. Min dist 1.1e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 3/81/405/1782. Cell #3 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ], [ 0 ] ]. Duration 0:02.870.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 81, 486, 810, 405 ]. Duration 0:01.359.
"""

"""
 ------ Triangulate V(2,4) ------ 
 ---- Init cell of dimension 0 ---- 
| Triangulation of 0-cell        | Dim/Verts/Facets/Splx = 0/1/1/1. Cell #0 initialized.
| Homology groups with <gap>     | [ [ 0 ] ]. Duration 0:02.180.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 1 ]. Duration 0:01.325.
 ---- Glue cell of dimension 2 ---- 
| Spherical Delaunay             | Generate 3 points. Duration 0:00.001. Build hull. Duration 0:00.000. Dim/Verts/Facets = 1/3/3.
| Locate in triangulation        | Vertex 3/3. Duration 0:00.001. Count of vertices per facet of cell #0: <1:0, >=1:1.
| Check planner condition        | Facet 3/3... Duration 0:00.001. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem feasible. Duration 0:00.004.
| Delaunay simplification        | Initialize. Duration 0:00.001. Vertex 1/3. Duration 0:00.000.
| Random simplicial map          | The map is simplicial. Attains 1/1 facets of cell #0, with at least 3 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 1/3/3/6. Min dist 2.1e+00. Mesh ratio 1.0e+00.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 2/7/9/31. Min dist 5.0e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 2/5/6/20. Cell #1 glued.
| Homology groups with <gap>     | [ [ 0 ], [  ], [ 0 ] ]. Duration 0:02.160.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 5, 9, 6 ]. Duration 0:01.315.
 ---- Glue cell of dimension 3 ---- 
| Spherical Delaunay             | Generate 250 points. Duration 0:00.000. Build hull. Duration 0:00.002. Dim/Verts/Facets = 2/250/496.
| Locate in triangulation        | Vertex 250/250. Duration 0:00.080. Count of vertices per facet of cell #1: <3:0, >=3:6.
| Check planner condition        | Facet 496/496... Duration 0:00.090. Condition satisfied.
| Solve LHom problem             | On 2-skeleton... Problem feasible. Duration 0:00.046.
| Delaunay simplification        | Initialize. Duration 0:00.229. Vertex 114/250. Duration 0:00.613.
| Random simplicial map          | The map is simplicial. Attains 6/6 facets of cell #1, with at least 2 preimages. Duration 0:00.001. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 2/137/270/812. Min dist 2.1e-01. Mesh ratio 2.0e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 3/275/1080/5139. Min dist 1.1e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 3/143/658/2913. Cell #2 glued.
| Homology groups with <gap>     | [ [ 0 ], [  ], [ 0 ], [ 0 ] ]. Duration 0:02.254.
| Is manifold with <gap>         | Pure: false. Pseudo-manifold: n/a. Manifold: n/a. f-vector: [ 143, 799, 1314, 657 ]. Duration 0:01.852.
"""
