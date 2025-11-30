"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/scripts/triangulate_orthogonal_group.py

------------------------------------------------------------------------------------------------------------------------

Triangulation of SO(n), from its standard CW structure described in [Hatcher, Algebraic Topology, Section 3.D]. The
cells are in correspondence with the tuples of increasing integers in (0,n), plus the singleton (0). The dimension of a
cell is equal to the sum of the corresponding sequence.

More precisely, to each (special) orthogonal matrix O is attached a unique decomposition into reflections: a list of
at most n-1 vectors v1, ..., vk such that
    One has O = rho(v1) ... rho(vk), where rho(vi) is the composition r(vi) r(e1),
    Where r(v) is the reflection (in the ambient space) along the hyperplane orthogonal to v, and e1 is the first
    canonical basis vector of R^n,
    The last nonzero coordinates of the vi's are distinct.
The list of indices (to which we subtract 1) of nonzero coordinates, [n1, ..., nk], is an invariant called the tuple
of O. For the Identity matrix, we consider that the tuple is empty. The list of vectors is called its axes. One can see
the vectors vi's as elements of the real projective spaces RP^{ni}.

In our algorithm, we encode the underlying space as the set of pairs (O, axes, tup), called transformations, with O
representing a rotation matrix of size (n,n), and axes and tup its decomposition into reflections, defined as...
In addition, we endow each cell with the invariant (n, tup), where n is the ambient dimension and tup its invariant.

------------------------------------------------------------------------------------------------------------------------
"""

from approximation import CellData, simplicial_approximation_to_cw
from cells import (
    domain_orthogonal_group,
    gluing_map_orthogonal_group,
    inverse_characteristic_map_orthogonal_group,
    generate_admissible_sequences,
)
from homology import get_facets_simplex_tree
from utils import save_complex

SAVE_COMPLEXES = True

# %% Triangulate SO(n)

n = 4

# Define cells.
cells = []
for i, tup in enumerate(generate_admissible_sequences(n)):
    dim = sum(tup)
    cell = CellData(
        # --- General information --------------------------------------------------------------------------------------
        dimension=dim,
        invariant=(n, tup),
        name=f"{i}",
        # --- Cell structure -------------------------------------------------------------------------------------------
        domain=domain_orthogonal_group,
        gluing_map=gluing_map_orthogonal_group,
        inverse_characteristic_map=inverse_characteristic_map_orthogonal_group,
        lipschitz_constant_gluing_map=1.0,
        lipschitz_constant_inverse_characteristic_map=1.0,
        # --- Simplicial approximation ---------------------------------------------------------------------------------
        # method_approximation="weak_star",
        method_approximation="lhom",
        method_subdivision="centroid",
        nb_points_sphere=[0, 0, 10, 100, 2000, None, None][dim],
        method_sample_sphere="evenly_spaced",
        # --- Simplifications ------------------------------------------------------------------------------------------
        delaunay_simplification=True,
        # --- Print ----------------------------------------------------------------------------------------------------
        verbose_gluing=True,
        verbose_approximation=True,
        verbose_homology=True,
    )
    # Only up to the 4-skeleton.
    if dim <= 4:
        cells.append(cell)


# Glue cells.
print(f"\n ------ Triangulate SO({n}) ------ ")
tr_cw = simplicial_approximation_to_cw(cells)


# %% Save complex.
if SAVE_COMPLEXES:
    facets = get_facets_simplex_tree(tr_cw.st)
    if n < 4:
        name = f"so{n}_{tr_cw.st.num_vertices()}"
    else:
        # Only up to the 4-skeleton.
        name = f"so{n}-{4}_{tr_cw.st.num_vertices()}"
    save_complex(facets, name)


"""
 ------ Triangulate SO(4) ------ 
 ---- Init cell of dimension 0 ---- 
| Triangulation of 0-cell        | Dim/Verts/Facets/Splx = 0/1/1/1. Cell #0 initialized.
| Homology groups with <gap>     | [ [ 0 ] ]. Duration 0:02.116.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 1 ]. Duration 0:01.315.
 ---- Glue cell of dimension 1 ---- 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 0/2/2/2. Min dist 2.0e+00. Mesh ratio 1.0e+00.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 1/4/3/7. Min dist 6.7e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 1/3/3/6. Cell #1 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 0 ] ]. Duration 0:02.144.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 3, 3 ]. Duration 0:01.322.
 ---- Glue cell of dimension 2 ---- 
| Spherical Delaunay             | Generate 10 points. Duration 0:00.000. Build hull. Duration 0:00.001. Dim/Verts/Facets = 1/10/10.
| Locate in triangulation        | Vertex 10/10. Duration 0:00.002. Count of vertices per facet of cell #1: <2:0, >=2:3.
| Check planner condition        | Facet 10/10... Duration 0:00.002. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem feasible. Duration 0:00.004.
| Delaunay simplification        | Initialize. Duration 0:00.007. Vertex 5/10. Duration 0:00.005.
| Random simplicial map          | The map is simplicial. Attains 3/3 facets of cell #1, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 1/6/6/12. Min dist 6.3e-01. Mesh ratio 5.0e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 2/13/18/61. Min dist 3.1e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 2/10/18/55. Cell #2 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ] ]. Duration 0:02.135.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 10, 27, 18 ]. Duration 0:01.338.
 ---- Glue cell of dimension 3 ---- 
| Spherical Delaunay             | Generate 100 points. Duration 0:00.000. Build hull. Duration 0:00.001. Dim/Verts/Facets = 2/100/196.
| Locate in triangulation        | Vertex 100/100. Duration 0:00.031. Count of vertices per facet of cell #2: <3:3, >=3:15.
| Check planner condition        | Facet 196/196... Duration 0:00.041. Condition satisfied.
| Solve LHom problem             | On 2-skeleton... Problem feasible. Duration 0:00.050.
| Delaunay simplification        | Initialize. Duration 0:00.107. Vertex 55/100. Duration 0:00.302.
| Random simplicial map          | The map is simplicial. Attains 18/18 facets of cell #2, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 2/46/88/266. Min dist 2.9e-01. Mesh ratio 2.4e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 3/93/352/1681. Min dist 1.4e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 3/57/278/1226. Cell #3 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ], [ 0 ] ]. Duration 0:02.185.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 57, 335, 556, 278 ]. Duration 0:01.313.
 ---- Glue cell of dimension 3 ---- 
| Spherical Delaunay             | Generate 100 points. Duration 0:00.000. Build hull. Duration 0:00.000. Dim/Verts/Facets = 2/100/196.
| Locate in triangulation        | Vertex 100/100. Duration 0:00.022. Count of vertices per facet of cell #2: <4:11, >=4:7.
| Check planner condition        | Facet 196/196... Duration 0:00.032. Condition satisfied.
| Solve LHom problem             | On 2-skeleton... Problem feasible. Duration 0:00.015.
| Delaunay simplification        | Initialize. Duration 0:00.094. Vertex 52/100. Duration 0:00.294.
| Random simplicial map          | The map is simplicial. Attains 18/18 facets of cell #2, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 2/49/94/284. Min dist 3.3e-01. Mesh ratio 3.0e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 3/99/376/1795. Min dist 1.7e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 3/107/576/2483. Cell #4 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ], [ 0, 0 ] ]. Duration 0:02.221.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 107, 666, 1134, 576 ]. Duration 0:01.309.
 ---- Glue cell of dimension 4 ---- 
| Spherical Delaunay             | Generate 2000 points. Duration 0:20.834. Build hull. Duration 0:00.017. Dim/Verts/Facets = 3/2000/11951.
| Locate in triangulation        | Vertex 2000/2000. Duration 0:00.938. Count of vertices per facet of cell #4: <4:357, >=4:219.
| Check planner condition        | Facet 11951/11951... Duration 0:03.553. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem not feasible. Blame 0.695% of 1-simplices (97/13951). Duration 0:31.247.
| Delaunay refinement            | Blame 97 1-simplices. Add 364 centroids from scratch. Duration 0:00.353. Min dist 5.9e-02.
| Locate in triangulation        | Vertex 364/364. Duration 0:00.226. Count of vertices per facet of cell #4: <4:311, >=4:265.
| Check planner condition        | Facet 14348/14348... Duration 0:01.341. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem not feasible. Blame 0.048% of 1-simplices (8/16712). Duration 0:25.247.
| Delaunay refinement            | Blame 8 1-simplices. Add 34 centroids from scratch. Duration 0:00.343. Min dist 2.6e-02.
| Locate in triangulation        | Vertex 34/34. Duration 0:00.021. Count of vertices per facet of cell #4: <4:306, >=4:270.
| Check planner condition        | Facet 14559/14559... Duration 0:00.303. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem not feasible. Blame 0.006% of 1-simplices (1/16957). Duration 0:13.520.
| Delaunay refinement            | Blame 1 1-simplices. Add 4 centroids from scratch. Duration 0:00.358. Min dist 2.6e-02.
| Locate in triangulation        | Vertex 4/4. Duration 0:00.003. Count of vertices per facet of cell #4: <4:305, >=4:271.
| Check planner condition        | Facet 14577/14577... Duration 0:00.163. Condition satisfied.
| Solve LHom problem             | On 2-skeleton... Problem not feasible. Blame 52.041% of 2-simplices (15172/29154). Duration 0:37.139.
| Delaunay refinement            | Blame 15172 2-simplices. Add 12475 centroids from scratch. Duration 0:01.276. Min dist 1.2e-02.
| Locate in triangulation        | Vertex 12475/12475. Duration 0:05.536. Count of vertices per facet of cell #4: <4:10, >=4:566.
| Check planner condition        | Facet 100290/100290... Duration 0:27.771. Condition satisfied.
| Solve LHom problem             | On 3-skeleton... Problem feasible. Duration 3:57.471.
| Delaunay simplification        | Initialize. Duration 1:53.787. Vertex 14011/14877. Duration 28:38.294.
| Random simplicial map          | The map is simplicial. Attains 575/576 facets of cell #4, with at least 2 preimages. Duration 0:00.025. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 3/867/5273/22826. Min dist 4.5e-02. Mesh ratio 5.1e-02.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 4/1735/26365/177407. Min dist 2.3e-02.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 4/975/18283/115302. Cell #5 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ], [ 0, 0 ], [ 0 ] ]. Duration 0:19.219.
| Is manifold with <gap>         | Pure: false. Pseudo-manifold: n/a. Manifold: n/a. f-vector: [ 975, 12006, 38395, 45645, 18281 ]. Duration 0:03.732.
"""
