"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/scripts/triangulate_complex_projective_space.py

------------------------------------------------------------------------------------------------------------------------

Triangulation of CP^n, from its standard CW structure (1 cell per even dimension). We encode its elements as follows:
complex lines L of its ith cell (of dimension 2i) are seen as vectors of length 2i. More precisely, each consecutive
pair of coordinates is interpreted as a complex number. Odd coordinates (starting form 1) are the real parts, and even
coordinates the imaginary part.

------------------------------------------------------------------------------------------------------------------------
"""

from approximation import CellData, simplicial_approximation_to_cw
from cells import (
    domain_complex_projective_space,
    gluing_map_complex_projective_space,
    inverse_characteristic_map_complex_projective_space,
)
from homology import gap_cup_products
from utils import save_complex

SAVE_COMPLEXES = True

# %% Triangulate CP^{n-1}

n = 3

# Define cells.
cells = []
for i in range(n):
    dim = 2 * i
    cell = CellData(
        # --- General information --------------------------------------------------------------------------------------
        dimension=dim,
        # --- Cell structure -------------------------------------------------------------------------------------------
        domain=domain_complex_projective_space,
        gluing_map=gluing_map_complex_projective_space,
        inverse_characteristic_map=inverse_characteristic_map_complex_projective_space,
        name=f"{i}",
        # --- Simplicial approximation ---------------------------------------------------------------------------------
        # method_approximation="weak_star",
        method_approximation="lhom",
        lipschitz_constant_gluing_map=2.0,
        lipschitz_constant_inverse_characteristic_map=1.0,
        method_subdivision="centroid",
        nb_points_sphere=[None, None, 3, None, 1000][dim],
        method_sample_sphere="evenly_spaced",
        # --- Simplifications ------------------------------------------------------------------------------------------
        delaunay_simplification=True,
        # --- Print ----------------------------------------------------------------------------------------------------
        verbose_gluing=True,
        verbose_approximation=True,
        verbose_homology=True,
    )
    cells.append(cell)

# Glue cells.
print(f"\n ------ Triangulate CP^{n-1} ------ ")
tr_cw = simplicial_approximation_to_cw(cells)

# Check cup product.
if n == 3:
    _ = gap_cup_products(tr_cw.facets, verbose=True)

# Save complex.
if SAVE_COMPLEXES:
    name = f"cp{n-1}_{tr_cw.st.num_vertices()}"
    save_complex(tr_cw.facets, name)

"""
 ------ Triangulate CP^2 ------ 
 ---- Init cell of dimension 0 ---- 
| Triangulation of 0-cell        | Dim/Verts/Facets/Splx = 0/1/1/1. Cell #0 initialized.
| Homology groups with <gap>     | [ [ 0 ] ]. Duration 0:02.939.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 1 ]. Duration 0:01.675.
 ---- Glue cell of dimension 2 ---- 
| Spherical Delaunay             | Generate 3 points. Duration 0:00.000. Build hull. Duration 0:00.000. Dim/Verts/Facets = 1/3/3.
| Locate in triangulation        | Vertex 3/3. Duration 0:00.003. Count of vertices per facet of cell #0: <1:0, >=1:1.
| Check planner condition        | Facet 3/3... Duration 0:00.001. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem feasible. Duration 0:00.031.
| Delaunay simplification        | Initialize. Duration 0:00.001. Vertex 1/3. Duration 0:00.000.
| Random simplicial map          | The map is simplicial. Attains 1/1 facets of cell #0, with at least 3 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 1/3/3/6. Min dist 2.1e+00. Mesh ratio 1.0e+00.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 2/7/9/31. Min dist 5.0e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 2/5/6/20. Cell #1 glued.
| Homology groups with <gap>     | [ [ 0 ], [  ], [ 0 ] ]. Duration 0:02.227.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 5, 9, 6 ]. Duration 0:01.315.
 ---- Glue cell of dimension 4 ---- 
| Spherical Delaunay             | Generate 1000 points. Duration 0:06.128. Build hull. Duration 0:00.008. Dim/Verts/Facets = 3/1000/5918.
| Locate in triangulation        | Vertex 1000/1000. Duration 0:00.348. Count of vertices per facet of cell #1: <3:0, >=3:6.
| Check planner condition        | Facet 5918/5918... Duration 0:01.177. Condition not satisfied for 21.747% of facets (1287/5918).
| Delaunay refinement            | Blame 1287 facets. Add 1287 centroids from scratch. Duration 0:00.161. Min dist 6.9e-02.
| Locate in triangulation        | Vertex 1287/1287. Duration 0:00.480. Count of vertices per facet of cell #1: <3:0, >=3:6.
| Check planner condition        | Facet 14651/14651... Duration 0:02.845. Condition not satisfied for 0.512% of facets (75/14651).
| Delaunay refinement            | Blame 75 facets. Add 75 centroids from scratch. Duration 0:00.166. Min dist 6.9e-02.
| Locate in triangulation        | Vertex 75/75. Duration 0:00.024. Count of vertices per facet of cell #1: <3:0, >=3:6.
| Check planner condition        | Facet 15144/15144... Duration 0:00.376. Condition not satisfied for 0.013% of facets (2/15144).
| Delaunay refinement            | Blame 2 facets. Add 2 centroids from scratch. Duration 0:00.169. Min dist 6.9e-02.
| Locate in triangulation        | Vertex 2/2. Duration 0:00.001. Count of vertices per facet of cell #1: <3:0, >=3:6.
| Check planner condition        | Facet 15158/15158... Duration 0:00.102. Condition satisfied.
| Solve LHom problem             | On 3-skeleton... Problem feasible. Duration 0:06.784.
| Delaunay simplification        | Initialize. Duration 0:11.949. Vertex 996/2364. Duration 0:48.248.
| Random simplicial map          | The map is simplicial. Attains 6/6 facets of cell #1, with at least 128 preimages. Duration 0:00.017. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 3/1369/8383/36270. Min dist 8.0e-02. Mesh ratio 7.6e-02.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 4/2739/41915/281947. Min dist 4.0e-02.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 4/1375/20605/131287. Cell #2 glued.
| Homology groups with <gap>     | [ [ 0 ], [  ], [ 0 ], [  ], [ 0 ] ]. Duration 0:17.444.
| Is manifold with <gap>         | Pure: false. Pseudo-manifold: n/a. Manifold: n/a. f-vector: [ 1375, 14293, 43675, 51349, 20595 ]. Duration 0:03.364.
| Cup products with <gap>        | [ 1 ]. Duration 1:38.081.
"""
