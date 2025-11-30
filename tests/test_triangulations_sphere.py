"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/tests/test_triangulations_sphere.py

------------------------------------------------------------------------------------------------------------------------

This script illustrates the use of the TriangulationSphere class.

------------------------------------------------------------------------------------------------------------------------

Bookmarks:
    Features of TriangulationSphere
    Triangulation sphere from various methods
    Visualization of radial location
    Execution time of radial location
    Visualization of polygonal circular path
    Execution time of polygonal path

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import time

# Third-party imports.
import numpy as np
import matplotlib
from scipy.spatial.distance import pdist

# Local imports.
from triangulations import TriangulationSphere
from spherical_delaunay import SphericalDelaunay
from geometric_predicates import euclidean_to_geodesic_distance
from utils import (
    random_sample_sphere,
    add_colored_path,
    plot_sample_circle,
    plot_sample_sphere,
    plot_triangulated_sphere,
)

# Configure matplotlib.
matplotlib.use("TkAgg")
SAVE_FIGURES = True
DPI = 300

# %% --- Features of TriangulationSphere -------------------------------------------------------------------------------
"""
Build triangulation in ambient dim 7 from points
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 6/100/24684/327002. Min dist 3.0e-01. Mesh ratio 1.4e-01.

Locate a random point
LocationSphere(apothem=np.float64(0.6327300269886009), point_in_complex=array([ 0.41717861,  0.27344852, -0.36421216,  0.04959818,  0.04605161,
       -0.05047341,  0.10842696]), point_in_space=array([ 0.65933114,  0.4321725 , -0.57562017,  0.07838758,  0.0727824 ,
       -0.07977085,  0.1713637 ]), facet_idx=5890, bary_coords=array([0.04752033, 0.25572592, 0.03374173, 0.09161813, 0.12552388,
       0.26780204, 0.17806797]))

Locate a vertex
LocationSphere(apothem=np.float64(1.0), point_in_complex=array([ 0.73326333,  0.22276182,  0.01049899, -0.22159569,  0.55731539,
        0.2035783 ,  0.10697015]), point_in_space=array([ 0.73326333,  0.22276182,  0.01049899, -0.22159569,  0.55731539,
        0.2035783 ,  0.10697015]), facet_idx=12558, bary_coords=array([1., 0., 0., 0., 0., 0., 0.]))

Locate a point of incorrect dimension
An error occurred: In TriangulationSphere.domain, expected shape (7,), got (8,): [-0.25098896  0.07131201 -0.21592198  0.14824956 -0.15244259 -0.55377831
 -0.19002297 -0.70519573].

Locate a point not on the sphere
An error occurred: In TriangulationSphere.domain, expected norm 1, got 1.1: [ 0.24120349 -0.25003366 -0.52639604  0.36612711 -0.39885729  0.60703292
  0.38805425].

Locate something that is not a point
An error occurred: In TriangulationSphere.domain, expected numpy.ndarray, got str: salut.

Example of error when defining a triangulated sphere from points
An error occurred: In TriangulationSphere, origin not in hull.
"""
print("\n--- Features of TriangulationSphere ---")

# Build triangulation
nb_points, dim_ambient = 100, 7
print(f"\nBuild triangulation in ambient dim {dim_ambient} from points")
tr = TriangulationSphere(
    input_data="random",
    dimension=dim_ambient - 1,
    nb_points=nb_points,
    verbose=True,
)

# Locate a random point
print("\nLocate a random point")
y = random_sample_sphere(1, dim_ambient).reshape(-1)
print(tr.point_location(y))

# Locate a vertex
print("\nLocate a vertex")
y = tr.vertices[0]
print(tr.point_location(y))

# Locate a point of incorrect dimension
print("\nLocate a point of incorrect dimension")
y = random_sample_sphere(1, dim_ambient + 1).reshape(-1)
try:
    tr.point_location(y)
except Exception as e:
    print(f"An error occurred: {e}")

# Locate a point not on the sphere
print("\nLocate a point not on the sphere")
y = random_sample_sphere(1, dim_ambient).reshape(-1) * 1.1
try:
    tr.point_location(y)
except Exception as e:
    print(f"An error occurred: {e}")

# Locate something that is not a point
print("\nLocate something that is not a point")
y = "salut"
try:
    tr.point_location(y)
except Exception as e:
    print(f"An error occurred: {e}")

# Example of error when defining a triangulated sphere from points
print("\nExample of error when defining a triangulated sphere from points")
dim_ambient = 2
points_hull = np.array(
    [[-0.70747022, 0.70674316], [-0.64756151, -0.76201318], [-0.13530899, 0.99080345]]
)  # the convex hull of these points does not contain the origin (hence projection ill-defined)
try:
    tr = TriangulationSphere(points_hull)
except Exception as e:
    print(f"An error occurred: {e}")

# %% --- Triangulation sphere from various methods ---------------------------------------------------------------------
"""
Build triangulation of S^5 from standard_simplex vertices with 0 subdivisions
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 5/7/7/126. Min dist 1.5e+00. Mesh ratio 6.2e-01
Vertices at equal distance? True

Build triangulation of S^5 from standard_simplex vertices with 1 subdivisions
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 5/14/140/1428. Min dist 1.3e+00. Mesh ratio 6.3e-01
Vertices at equal distance? False

Build triangulation of S^1 from 10 evenly_spaced vertices
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 1/10/10/20. Min dist 6.2e-01. Mesh ratio 1.0e+00

Build triangulation of S^2 from 100 evenly_spaced vertices
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 2/100/196/590. Min dist 2.0e-01. Mesh ratio 3.7e-01

Build triangulation of S^3 from 100 random vertices
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 3/100/573/2492. Min dist 1.2e-01. Mesh ratio 7.7e-02

Build triangulation of S^4 from <class 'delaunay.SphericalDelaunay'> with 100 vertices
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 4/100/1900/11990. Min dist 6.9e-02. Mesh ratio 3.7e-02
"""
print("\n--- Triangulation sphere from various methods ---")


# Triangulation from simplex with 0 subdivisions
method = "standard_simplex"
dim_sphere = 5
subdivide = 0
print(
    f"\nBuild triangulation of S^{dim_sphere} from {method} vertices with {subdivide} subdivisions"
)
tr = TriangulationSphere(
    input_data=method,
    dimension=dim_sphere,
    subdivide=subdivide,
    verbose=True,
)
# Check distance between vertices
print(
    "Vertices at equal distance?",
    np.var(pdist(tr.vertices)) < 1e-16,
)

# Triangulation from simplex with 1 subdivision
method = "standard_simplex"
dim_sphere = 5
subdivide = 1
print(
    f"\nBuild triangulation of S^{dim_sphere} from {method} vertices with {subdivide} subdivisions"
)
tr = TriangulationSphere(
    input_data=method,
    dimension=dim_sphere,
    subdivide=subdivide,
    verbose=True,
)
# Check distance between vertices
print(
    "Vertices at equal distance?",
    np.var(pdist(tr.vertices)) < 1e-16,
)

# Triangulation from evenly spaced points
method = "evenly_spaced"
dim_sphere = 1
nb_points = 10
print(f"\nBuild triangulation of S^{dim_sphere} from {nb_points} {method} vertices")
_ = TriangulationSphere(
    input_data=method,
    dimension=dim_sphere,
    nb_points=nb_points,
    verbose=True,
)

# Triangulation from evenly spaced points
method = "evenly_spaced"
dim_sphere = 2
nb_points = 100
print(f"\nBuild triangulation of S^{dim_sphere} from {nb_points} {method} vertices")
_ = TriangulationSphere(
    input_data=method,
    dimension=dim_sphere,
    nb_points=nb_points,
    verbose=True,
)

# Triangulation from random points
method = "random"
dim_sphere = 3
nb_points = 100
print(f"\nBuild triangulation of S^{dim_sphere} from {nb_points} {method} vertices")
_ = TriangulationSphere(
    input_data=method,
    dimension=dim_sphere,
    nb_points=nb_points,
    verbose=True,
)

# Triangulation from convex hull
method = "random"
dim_sphere = 4
nb_points = 100
points_hull = random_sample_sphere(nb_points, dim_sphere + 1)
sd = SphericalDelaunay(input_data=points_hull)
print(
    f"\nBuild triangulation of S^{dim_sphere} from {type(sd)} with {nb_points} vertices"
)
_ = TriangulationSphere(sd, verbose=True)

# %% --- Visualization of radial location ------------------------------------------------------------------------------
"""
Plot of location on S^1
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 1/10/10/20. Min dist 2.5e-03. Mesh ratio 1.2e-03
Locate a few random points
Number of locations of not maximal dimension: 0

Plot of location on S^2
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 2/50/96/290. Min dist 4.1e-02. Mesh ratio 3.1e-02
Locate a few random points
Number of locations of not maximal dimension: 0
"""
print("\n--- Visualization of radial location ---")


# %% Plot of location on S^1
print("\nPlot of location on S^1")
nb_points_codomain, nb_points_sample, dim_ambient = 10, 500, 2
# Build triangulation
tr = TriangulationSphere(
    input_data="random",
    dimension=dim_ambient - 1,
    nb_points=nb_points_codomain,
    verbose=True,
)
# Locate points
print("Locate a few random points")
points_sample = random_sample_sphere(nb_points_sample, dim_ambient)
locations = [tr.point_location(y).facet_idx for y in points_sample]
locations = [tr.facets[idx] for idx in locations]
# Create plot
fig, _ = plot_sample_circle(
    points_sample, tr.vertices, locations, title=r"Point location on $S^1$", plot=False
)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_sphere_point_location_s1.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% Plot of location on S^2
print("\nPlot of location on S^2")
# Compare locations through plot in dim 3
nb_points_codomain, nb_points_sample, dim_ambient = 50, 10000, 3
points_sample = random_sample_sphere(nb_points_sample, dim_ambient)
# Build triangulation
tr = TriangulationSphere(
    input_data="random",
    dimension=dim_ambient - 1,
    nb_points=nb_points_codomain,
    verbose=True,
)
# Locate points
print("Locate a few random points")
locations = [tr.point_location(y).facet_idx for y in points_sample]
locations = [tr.facets[idx] for idx in locations]
# Create plot
fig, _ = plot_sample_sphere(
    points_sample=points_sample,
    locations=locations,
    plot_edges=True,
    points_domain=tr.vertices,
    simplices=tr.facets,
    title=r"Point location on $S^2$",
    cmap="magma",
    plot=False,
)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_sphere_point_location_s2.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% --- Execution time of radial location -----------------------------------------------------------------------------
"""
Locate 1000 points on S^1... Time taken: 0.089446 seconds
Locate 1000 points on S^2... Time taken: 0.099914 seconds
Locate 1000 points on S^3... Time taken: 0.251883 seconds
Locate 1000 points on S^4... Time taken: 0.217935 seconds
Locate 1000 points on S^5... Time taken: 0.288946 seconds
"""
print("\n--- Execution time of radial location ---\n")

# Compare execution time location methods
for nb_points_codomain, nb_points_sample, dim_ambient in [
    [1000, 1000, 2],
    [1000, 1000, 3],
    [1000, 1000, 4],
    [1000, 1000, 5],
    [1000, 1000, 6],
]:
    # Build triangulation
    tr = TriangulationSphere(
        input_data="random",
        dimension=dim_ambient - 1,
        nb_points=nb_points_codomain,
        verbose=False,
    )
    # Define sample of points to locate
    points_sample = random_sample_sphere(nb_points_sample, dim_ambient)
    # Locate
    print(f"Locate {nb_points_sample} points on S^{dim_ambient-1}", end="... ")
    start = time.perf_counter()
    [tr.point_location(y) for y in points_sample]
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")

# %% --- Visualization of polygonal circular path ----------------------------------------------------------------------
"""
Build triangulation in ambient dim 3 from 100 points
Length of path: 2.203743237418379 - Number of pieces: 14

Build triangulation in ambient dim 4 from 100 points
Length of path: 0.6055019068858114 - Number of pieces: 5

Execution time of polygonal path
Path between 10 pairs on S^1 from 1000 points... Time taken: 0.191561 seconds
Path between 100 pairs on S^2 from 1000 points... Time taken: 0.682930 seconds
Path between 100 pairs on S^3 from 1000 points... Time taken: 0.377038 seconds
Path between 100 pairs on S^4 from 1000 points... Time taken: 0.239820 seconds
Path between 100 pairs on S^5 from 1000 points... Time taken: 0.253966 seconds
"""
print("\n--- Visualization of polygonal circular path ---")

# %% Build a triangulation of the 2-sphere
nb_points, dim_ambient = 100, 3
print(f"\nBuild triangulation in ambient dim {dim_ambient} from {nb_points} points")
tr = TriangulationSphere("random", dim_ambient - 1, nb_points)
# Draw two random points on the sphere
x, y = random_sample_sphere(2, dim_ambient)
# Compute the polygonal circular path between these two points
path = tr.circular_path(x, y)
length_poly = sum(piece.length_in_complex for piece in path)
length_sphere = sum(piece.length_in_space for piece in path)
print(
    f"Length: {length_poly} (polyhedron) / {length_sphere} (sphere) - {len(path)} pieces"
)
arc_dist = euclidean_to_geodesic_distance(np.linalg.norm(x - y))
print("Arc distance:", arc_dist)
# Plot the path on the sphere
vtx = np.array(
    [piece.start_loc.point_in_complex for piece in path]
    + [path[-1].end_loc.point_in_complex]
)
pts_path = np.array([tr.sample_on_path(path, t) for t in np.linspace(0, 1, 1000)])
sd = SphericalDelaunay(tr.vertices)
fig, ax = plot_triangulated_sphere(sd, title=f"Polygonal arc", alpha=0.5, plot=False)
add_colored_path(ax, pts_path, nb_bands=4, lw=3, zorder=10)
ax.scatter(
    vtx[:, 0], vtx[:, 1], vtx[:, 2], c="black", s=20, depthshade=False, zorder=11
)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_sphere_polygonal_arc_s2.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% Build a triangulation of the 3-sphere
nb_points, dim_ambient = 100, 4
print(f"\nBuild triangulation in ambient dim {dim_ambient} from {nb_points} points")
tr = TriangulationSphere("random", dim_ambient - 1, nb_points)
# Draw two random points on the sphere
x, y = random_sample_sphere(2, dim_ambient)
# Compute the polygonal circular path between these two points
path = tr.circular_path(x, y)
length_poly = sum(piece.length_in_complex for piece in path)
length_sphere = sum(piece.length_in_space for piece in path)
print(
    f"Length: {length_poly} (polyhedron) / {length_sphere} (sphere) - {len(path)} pieces"
)
arc_dist = euclidean_to_geodesic_distance(np.linalg.norm(x - y))
print("Arc distance:", arc_dist)

# %% --- Execution time of polygonal path ------------------------------------------------------------------------------
"""
Path between 10 pairs on S^1 from 1000 points... Time taken: 0.144818 seconds
Path between 100 pairs on S^2 from 1000 points... Time taken: 0.343782 seconds
Path between 100 pairs on S^3 from 1000 points... Time taken: 0.183507 seconds
Path between 100 pairs on S^4 from 1000 points... Time taken: 0.202410 seconds
Path between 100 pairs on S^5 from 1000 points... Time taken: 0.253244 seconds
"""
print("\nExecution time of polygonal path")

for nb_points_codomain, nb_points_sample, dim_ambient in [
    [1000, 10, 2],
    [1000, 100, 3],
    [1000, 100, 4],
    [1000, 100, 5],
    [1000, 100, 6],
]:
    # Build triangulation
    tr = TriangulationSphere(
        input_data="random",
        dimension=dim_ambient - 1,
        nb_points=nb_points_codomain,
        verbose=False,
    )
    # Define sample of points to build paths
    x_sample = random_sample_sphere(nb_points_sample, dim_ambient)
    y_sample = random_sample_sphere(nb_points_sample, dim_ambient)
    # Build paths
    print(
        f"Path between {nb_points_sample} pairs on S^{dim_ambient-1} from {nb_points_codomain} points",
        end="... ",
    )
    start = time.perf_counter()
    for x, y in zip(x_sample, y_sample):
        _ = tr.circular_path(x, y)
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")
