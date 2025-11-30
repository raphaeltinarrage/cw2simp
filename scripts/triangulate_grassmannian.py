"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/scripts/triangulate_grassmannian.py

------------------------------------------------------------------------------------------------------------------------

Triangulation of G(d,n), from the standard CW structure based on Schubert cells, see [Milnor & Stasheff, Characteristic
Classes, Section 6].

We represent d-planes in R^n as (d,n) matrices such that the rows form a basis. By Lemma 6.2 of the reference,
each d-plane is represented by a unique matrix in OREF (Orthonormal Row Echelon Form). By that we mean a matrix of size
(d,n) such that:
    - It is in (reverse, or mirror) row echelon form: the pivot (right-most nonzero entry) of each row is on the right
        of the pivots of rows above,
    - The pivot of each row is positive,
    - The rows from an orthonormal family.
Note that a matrix is in reverse row echelon form, as our convention here, if and only if its "mirror" is in standard
row echelon form. In addition, the orthonormalization imposed here is to be seen a normalization procedure, just as the
standard reduced echelon form is, to make the decomposition unique.

In our algorithm, we encode the underlying space as the set of pairs (T, sigma) with T representing a d-plane in OREF
and sigma its Schubert symbol. In addition, we endow each cell with the invariant (n, sigma), where n is the ambient
dimension and sigma its Schubert symbol.

------------------------------------------------------------------------------------------------------------------------
"""

import time

from approximation import CellData, simplicial_approximation_to_cw
from cells import (
    domain_grassmannian,
    gluing_map_grassmannian,
    inverse_characteristic_map_grassmannian,
    generate_schubert_symbols,
)
from utils import save_complex, formatting_time_elapsed

SAVE_COMPLEXES = True

# %% Triangulate G(d,n)

d, n = 2, 4

# Define cells.
cells = []
for i, symb in enumerate(generate_schubert_symbols(d, n)):
    dim = int(sum(symb) - d * (d - 1) / 2)
    cell = CellData(
        # --- General information --------------------------------------------------------------------------------------
        dimension=dim,
        invariant=(n, symb),
        # --- Cell structure -------------------------------------------------------------------------------------------
        domain=domain_grassmannian,
        gluing_map=gluing_map_grassmannian,
        inverse_characteristic_map=inverse_characteristic_map_grassmannian,
        name=f"cell {i}",
        # --- Simplicial approximation ---------------------------------------------------------------------------------
        # method_approximation="weak_star",
        method_approximation="lhom",
        lipschitz_constant_gluing_map=1.0,
        lipschitz_constant_inverse_characteristic_map=1.0,
        method_subdivision="centroid",
        nb_points_sphere=[0, 0, 10, 100, 2000][dim],
        method_sample_sphere="evenly_spaced",
        # --- Simplifications ------------------------------------------------------------------------------------------
        delaunay_simplification=True,
        # --- Print ----------------------------------------------------------------------------------------------------
        verbose_gluing=True,
        verbose_approximation=True,
        verbose_homology=True,
    )
    cells.append(cell)

# Glue cells
print(f"\n------- Triangulate G({d},{n}) -------")
start_time = time.time()
tr_cw = simplicial_approximation_to_cw(cells)
print(f"Duration: {formatting_time_elapsed(start_time)}.")

# Save complex.
if SAVE_COMPLEXES:
    name = f"g{d}-{n}_{tr_cw.st.num_vertices()}"
    save_complex(tr_cw.facets, name)

"""
------- Triangulate G(2,4) -------
 ---- Init cell of dimension 0 ---- 
| Triangulation of 0-cell        | Dim/Verts/Facets/Splx = 0/1/1/1. Cell #0 initialized.
| Homology groups with <gap>     | [ [ 0 ] ]. Duration 0:04.156.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 1 ]. Duration 0:01.597.
 ---- Glue cell of dimension 1 ---- 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 0/2/2/2. Min dist 2.0e+00. Mesh ratio 1.0e+00.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 1/4/3/7. Min dist 6.7e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 1/3/3/6. Cell #1 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 0 ] ]. Duration 0:02.252.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 3, 3 ]. Duration 0:01.314.
 ---- Glue cell of dimension 2 ---- 
| Spherical Delaunay             | Generate 10 points. Duration 0:00.000. Build hull. Duration 0:00.000. Dim/Verts/Facets = 1/10/10.
| Locate in triangulation        | Vertex 10/10. Duration 0:00.010. Count of vertices per facet of cell #1: <2:0, >=2:3.
| Check planner condition        | Facet 10/10... Duration 0:00.002. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem feasible. Duration 0:00.004.
| Delaunay simplification        | Initialize. Duration 0:00.008. Vertex 5/10. Duration 0:00.006.
| Random simplicial map          | The map is simplicial. Attains 3/3 facets of cell #1, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 1/6/6/12. Min dist 6.3e-01. Mesh ratio 5.0e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 2/13/18/61. Min dist 3.1e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 2/10/18/55. Cell #2 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ] ]. Duration 0:02.161.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 10, 27, 18 ]. Duration 0:01.319.
 ---- Glue cell of dimension 2 ---- 
| Spherical Delaunay             | Generate 10 points. Duration 0:00.000. Build hull. Duration 0:00.000. Dim/Verts/Facets = 1/10/10.
| Locate in triangulation        | Vertex 10/10. Duration 0:00.005. Count of vertices per facet of cell #1: <3:1, >=3:2.
| Check planner condition        | Facet 10/10... Duration 0:00.001. Condition not satisfied for 20.0% of vertices (2/10).
| Delaunay refinement            | Blame 2 0-simplices. Add 4 centroids from scratch. Duration 0:00.000. Min dist 3.1e-01.
| Locate in triangulation        | Vertex 4/4. Duration 0:00.001. Count of vertices per facet of cell #1: <3:0, >=3:3.
| Check planner condition        | Facet 14/14... Duration 0:00.001. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem feasible. Duration 0:00.004.
| Delaunay simplification        | Initialize. Duration 0:00.009. Vertex 9/14. Duration 0:00.007.
| Random simplicial map          | The map is simplicial. Attains 3/3 facets of cell #1, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 1/6/6/12. Min dist 3.1e-01. Mesh ratio 1.7e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 2/13/18/61. Min dist 1.6e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 2/17/36/104. Cell #3 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [ 0 ] ]. Duration 0:02.206.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 17, 51, 36 ]. Duration 0:01.439.
 ---- Glue cell of dimension 3 ---- 
| Spherical Delaunay             | Generate 100 points. Duration 0:00.000. Build hull. Duration 0:00.000. Dim/Verts/Facets = 2/100/196.
| Locate in triangulation        | Vertex 100/100. Duration 0:00.052. Count of vertices per facet of cell #3: <3:17, >=3:19.
| Check planner condition        | Facet 196/196... Duration 0:00.042. Condition satisfied.
| Solve LHom problem             | On 2-skeleton... Problem feasible. Duration 0:00.037.
| Delaunay simplification        | Initialize. Duration 0:00.116. Vertex 35/100. Duration 0:00.196.
| Random simplicial map          | The map is simplicial. Attains 36/36 facets of cell #3, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 2/66/128/386. Min dist 3.3e-01. Mesh ratio 3.3e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 3/133/512/2441. Min dist 1.7e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 3/84/436/1911. Cell #4 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [ 2 ], [  ] ]. Duration 0:02.208.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: false. f-vector: [ 84, 519, 872, 436 ]. Duration 0:01.801.
 ---- Glue cell of dimension 4 ---- 
| Spherical Delaunay             | Generate 2000 points. Duration 0:28.353. Build hull. Duration 0:00.018. Dim/Verts/Facets = 3/2000/11964.
| Locate in triangulation        | Vertex 2000/2000. Duration 0:01.277. Count of vertices per facet of cell #4: <4:305, >=4:131.
| Check planner condition        | Facet 11964/11964... Duration 0:03.462. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem not feasible. Blame 1.296% of 1-simplices (181/13964). Duration 0:31.364.
| Delaunay refinement            | Blame 181 1-simplices. Add 669 centroids from scratch. Duration 0:00.391. Min dist 5.4e-02.
| Locate in triangulation        | Vertex 669/669. Duration 0:00.612. Count of vertices per facet of cell #4: <4:211, >=4:225.
| Check planner condition        | Facet 16328/16328... Duration 0:02.153. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem not feasible. Blame 0.016% of 1-simplices (3/18997). Duration 0:17.510.
| Delaunay refinement            | Blame 3 1-simplices. Add 17 centroids from scratch. Duration 0:00.418. Min dist 5.4e-02.
| Locate in triangulation        | Vertex 17/17. Duration 0:00.031. Count of vertices per facet of cell #4: <4:210, >=4:226.
| Check planner condition        | Facet 16435/16435... Duration 0:00.306. Condition satisfied.
| Solve LHom problem             | On 3-skeleton... Problem feasible. Duration 0:29.837.
| Delaunay simplification        | Initialize. Duration 0:19.847. Vertex 1768/2686. Duration 2:33.622.
| Random simplicial map          | The map is simplicial. Attains 436/436 facets of cell #4, with at least 2 preimages. Duration 0:00.017. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 3/919/5673/24530. Min dist 6.8e-02. Mesh ratio 8.5e-02.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 4/1839/28365/190727. Min dist 3.4e-02.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 4/1004/18950/119420. Cell #5 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [ 2 ], [  ], [ 0 ] ]. Duration 0:14.909.
| Is manifold with <gap>         | Pure: false. Pseudo-manifold: n/a. Manifold: n/a. f-vector: [ 1004, 12413, 39759, 47296, 18948 ]. Duration 0:02.777.
Duration: 5:28.632.
"""
