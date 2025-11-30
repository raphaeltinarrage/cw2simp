"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/scripts/triangulate_real_projective_space.py

------------------------------------------------------------------------------------------------------------------------

Triangulation of RP^n, from its standard CW structure (1 cell per dimension). We encode its elements as follows: lines L
of its ith cell are seen as orthogonal projection matrices of size (i,i).

------------------------------------------------------------------------------------------------------------------------
"""

from approximation import CellData, simplicial_approximation_to_cw
from cells import (
    domain_real_projective_space,
    gluing_map_real_projective_space,
    inverse_characteristic_map_real_projective_space,
)
from utils import save_complex

SAVE_COMPLEXES = True


# %% Triangulate RP^{n-1}

n = 5

# Define cells.
cells = []
for i in range(n):
    cell = CellData(
        # --- General information --------------------------------------------------------------------------------------
        dimension=i,
        name=f"{i}",
        # --- Cell structure -------------------------------------------------------------------------------------------
        domain=domain_real_projective_space,
        gluing_map=gluing_map_real_projective_space,
        inverse_characteristic_map=inverse_characteristic_map_real_projective_space,
        lipschitz_constant_gluing_map=1.0,
        lipschitz_constant_inverse_characteristic_map=1.0,
        # --- Simplicial approximation ---------------------------------------------------------------------------------
        # method_approximation="weak_star",
        method_approximation="lhom",
        method_subdivision="centroid",
        nb_points_sphere=[None, None, 10, 100, 1000][i],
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
print(f"\n ------ Triangulate RP^{n-1} ------ ")
tr_cw = simplicial_approximation_to_cw(cells)

# Save complex.
if SAVE_COMPLEXES:
    name = f"rp{n-1}_{tr_cw.st.num_vertices()}"
    save_complex(tr_cw.facets, name)

"""
 ------ Triangulate RP^4 ------ 
 ---- Init cell of dimension 0 ---- 
| Triangulation of 0-cell        | Dim/Verts/Facets/Splx = 0/1/1/1. Cell #0 initialized.
| Homology groups with <gap>     | [ [ 0 ] ]. Duration 0:02.147.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 1 ]. Duration 0:01.311.
 ---- Glue cell of dimension 1 ---- 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 0/2/2/2. Min dist 2.0e+00. Mesh ratio 1.0e+00.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 1/4/3/7. Min dist 6.7e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 1/3/3/6. Cell #1 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 0 ] ]. Duration 0:02.224.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 3, 3 ]. Duration 0:01.351.
 ---- Glue cell of dimension 2 ---- 
| Spherical Delaunay             | Generate 10 points. Duration 0:00.000. Build hull. Duration 0:00.000. Dim/Verts/Facets = 1/10/10.
| Locate in triangulation        | Vertex 10/10. Duration 0:00.001. Count of vertices per facet of cell #1: <2:0, >=2:3.
| Check planner condition        | Facet 10/10... Duration 0:00.002. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem feasible. Duration 0:00.007.
| Delaunay simplification        | Initialize. Duration 0:00.003. Vertex 5/10. Duration 0:00.004.
| Random simplicial map          | The map is simplicial. Attains 3/3 facets of cell #1, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 1/6/6/12. Min dist 6.3e-01. Mesh ratio 5.0e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 2/13/18/61. Min dist 3.1e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 2/10/18/55. Cell #2 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ] ]. Duration 0:02.158.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 10, 27, 18 ]. Duration 0:01.308.
 ---- Glue cell of dimension 3 ---- 
| Spherical Delaunay             | Generate 100 points. Duration 0:00.000. Build hull. Duration 0:00.000. Dim/Verts/Facets = 2/100/196.
| Locate in triangulation        | Vertex 100/100. Duration 0:00.027. Count of vertices per facet of cell #2: <3:9, >=3:9.
| Check planner condition        | Facet 196/196... Duration 0:00.037. Condition satisfied.
| Solve LHom problem             | On 2-skeleton... Problem feasible. Duration 0:00.044.
| Delaunay simplification        | Initialize. Duration 0:00.099. Vertex 66/100. Duration 0:00.370.
| Random simplicial map          | The map is simplicial. Attains 18/18 facets of cell #2, with at least 2 preimages. Duration 0:00.000. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 2/35/66/200. Min dist 3.4e-01. Mesh ratio 2.5e-01.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 3/71/264/1263. Min dist 1.7e-01.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 3/46/222/980. Cell #3 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ], [ 0 ] ]. Duration 0:02.267.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: true. Manifold: true. f-vector: [ 46, 268, 444, 222 ]. Duration 0:01.427.
 ---- Glue cell of dimension 4 ---- 
| Spherical Delaunay             | Generate 1000 points. Duration 0:06.282. Build hull. Duration 0:00.008. Dim/Verts/Facets = 3/1000/5914.
| Locate in triangulation        | Vertex 1000/1000. Duration 0:00.611. Count of vertices per facet of cell #3: <4:149, >=4:73.
| Check planner condition        | Facet 5914/5914... Duration 0:01.527. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem not feasible. Blame 0.202% of 1-simplices (14/6914). Duration 0:03.813.
| Delaunay refinement            | Blame 14 1-simplices. Add 66 centroids from scratch. Duration 0:00.070. Min dist 8.1e-02.
| Locate in triangulation        | Vertex 66/66. Duration 0:00.017. Count of vertices per facet of cell #3: <4:144, >=4:78.
| Check planner condition        | Facet 6339/6339... Duration 0:00.221. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem not feasible. Blame 0.095% of 1-simplices (7/7405). Duration 0:04.992.
| Delaunay refinement            | Blame 7 1-simplices. Add 30 centroids from scratch. Duration 0:00.193. Min dist 5.1e-02.
| Locate in triangulation        | Vertex 30/30. Duration 0:00.019. Count of vertices per facet of cell #3: <4:139, >=4:83.
| Check planner condition        | Facet 6514/6514... Duration 0:00.255. Condition satisfied.
| Solve LHom problem             | On 1-skeleton... Problem not feasible. Blame 0.026% of 1-simplices (2/7610). Duration 0:03.749.
| Delaunay refinement            | Blame 2 1-simplices. Add 10 centroids from scratch. Duration 0:00.182. Min dist 4.2e-02.
| Locate in triangulation        | Vertex 10/10. Duration 0:00.006. Count of vertices per facet of cell #3: <4:136, >=4:86.
| Check planner condition        | Facet 6572/6572... Duration 0:00.123. Condition satisfied.
| Solve LHom problem             | On 2-skeleton... Problem not feasible. Blame 0.008% of 2-simplices (1/13144). Duration 0:19.202.
| Delaunay refinement            | Blame 1 2-simplices. Add 2 centroids from scratch. Duration 0:00.162. Min dist 4.2e-02.
| Locate in triangulation        | Vertex 2/2. Duration 0:00.002. Count of vertices per facet of cell #3: <4:136, >=4:86.
| Check planner condition        | Facet 6585/6585... Duration 0:00.087. Condition satisfied.
| Solve LHom problem             | On 3-skeleton... Problem feasible. Duration 0:07.411.
| Delaunay simplification        | Initialize. Duration 0:06.470. Vertex 694/1108. Duration 0:48.875.
| Random simplicial map          | The map is simplicial. Attains 222/222 facets of cell #3, with at least 2 preimages. Duration 0:00.007. 
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 3/415/2465/10690. Min dist 7.8e-02. Mesh ratio 7.1e-02.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 4/831/12325/83031. Min dist 3.9e-02.
| Triangulation of mapping cone  | Dim/Verts/Facets/Splx = 4/462/8244/52121. Cell #4 glued.
| Homology groups with <gap>     | [ [ 0 ], [ 2 ], [  ], [ 2 ], [  ] ]. Duration 0:06.788.
| Is manifold with <gap>         | Pure: true. Pseudo-manifold: false. Manifold: n/a. f-vector: [ 462, 5478, 17355, 20582, 8244 ]. Duration 0:02.017.
"""
