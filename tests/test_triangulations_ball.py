"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/tests/test_triangulation_ball.py

------------------------------------------------------------------------------------------------------------------------

This script illustrates the use of the TriangulationBall class.

------------------------------------------------------------------------------------------------------------------------

Bookmarks:
    Features of TriangulationBall
    Visualization of location in ball
    Execution time of location
    Visualization of polygonal circular path
    Execution time of circular path
    Visualization of equiconnecting map
    Execution time of equiconnecting map

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import time

# Third-party imports.
import numpy as np
import matplotlib

# Local imports.
from triangulations import TriangulationSphere, TriangulationBall
from geometric_predicates import euclidean_to_geodesic_distance
from utils import (
    random_sample_sphere,
    random_sample_ball,
    add_colored_path,
    plot_sample_disk,
    plot_sample_ball,
    plot_triangulated_disk,
    plot_triangulated_ball,
)

# Configure matplotlib.
matplotlib.use("TkAgg")
SAVE_FIGURES = True
DPI = 300

# %% --- Features of TriangulationBall ---------------------------------------------------------------------------------
""" 
Build a ball from a sphere
| Triangulation of sphere        | Dim/Verts/Facets/Splx = 2/100/196/590. Min dist 3.5e-02. Mesh ratio 3.3e-02.
| Triangulation of ball          | Dim/Verts/Facets/Splx = 3/201/784/3733. Min dist 1.7e-02.

Show sector to facets mapping
A facet of the sphere: [94 55 69]

The facets of the ball in this sector: [array([ 94,  55,  69, 195]), array([ 55,  69, 195, 156]), array([ 69, 195, 156, 170]), array([195, 156, 170, 100])]

Locate a random point on sphere
Projected point LocationSphere(apothem=np.float64(0.9866811236872234), point_in_complex=array([ 0.31849549,  0.62672169, -0.69232954]), point_in_space=array([ 0.32279476,  0.63518159, -0.70167506]), facet_idx=32, bary_coords=array([0.16923705, 0.27834224, 0.5524207 ]))
Initial point {'apothem': np.float64(0.9866811236872234), 'point_in_complex': array([ 0.31849549,  0.62672169, -0.69232954]), 'point_in_space': array([ 0.32279476,  0.63518159, -0.70167506]), 'bary_coords': array([1.69237053e-01, 2.78342243e-01, 5.52420704e-01, 3.32134630e-16]), 'sector_idx': 32, 'facet_idx': 96}

Locate a random point in ball
Norm 0.3641161366119873
Projected point LocationSphere(apothem=np.float64(0.9296684771546873), point_in_complex=array([0.16204079, 0.44533106, 0.79981654]), point_in_space=array([0.17429954, 0.47902137, 0.86032447]), facet_idx=70, bary_coords=array([0.51888166, 0.47602613, 0.00509221]))
Initial point {'apothem': np.float64(0.9296684771546873), 'point_in_complex': array([0.05900167, 0.16215223, 0.29122611]), 'point_in_space': array([0.06346528, 0.17441941, 0.31325802]), 'bary_coords': array([0.37786637, 0.34665759, 0.00370831, 0.27176773]), 'sector_idx': 70, 'facet_idx': 658}

Locate a vertex in ball
{'apothem': np.float64(0.9999999999999998), 'point_in_complex': array([-0.28116527, -0.11140469,  0.39816464]), 'point_in_space': array([-0.28116527, -0.11140469,  0.39816464]), 'bary_coords': array([ 1.00000000e+00, -1.33622433e-16,  1.10097407e-16,  2.45554779e-16]), 'sector_idx': 146, 'facet_idx': 734}
"""
print("\n--- Features of TriangulationBall ---")

# Build triangulation
print("\nBuild a ball from a sphere")
nb_points, dim_ambient = 100, 3
points = random_sample_sphere(nb_points, dim_ambient)
tr_sphere = TriangulationSphere(points, verbose=True)
tr_ball = TriangulationBall(tr_sphere, verbose=True)

# Show sector to facets mapping
print("\nShow sector to facets mapping")
facet_idx_sphere, facets_idx_ball = next(iter(tr_ball.sector_to_facets.items()))
print("A facet of the sphere:", tr_sphere.facets[facet_idx_sphere])
print(
    "The facets of the ball in this sector:",
    [tr_ball.facets[idx] for idx in facets_idx_ball],
)

# Locate point on sphere
print("\nLocate a random point on sphere")
y = random_sample_sphere(1, dim_ambient).reshape(-1)
print("Projected point", tr_sphere.point_location(y))
print("Initial point", tr_ball.point_location(y))

# Locate point in ball
print("\nLocate a random point in ball")
y = random_sample_ball(1, dim_ambient).reshape(-1)
print("Norm", np.linalg.norm(y))
print("Projected point", tr_sphere.point_location(y / np.linalg.norm(y)))
print("Initial point", tr_ball.point_location(y))

# Locate vertex in ball
print("\nLocate a vertex in ball")
y = list(tr_ball.vertices)[-2]
print(tr_ball.point_location(y))

# %% --- Visualization of location in ball -----------------------------------------------------------------------------
"""
Location in R^2
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 1/8/8/16. Min dist 9.0e-03. Mesh ratio 3.5e-03.
| Triangulation of ball          | Dim/Vert/Facets/Simp = 2/17/24/81. Min dist 4.5e-03.
Number of locations of not maximal dimension: 0
Plot the locations

Location in R^3
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 2/5/6/20. Min dist 1.0e+00. Mesh ratio 4.0e-01.
| Triangulation of ball          | Dim/Vert/Facets/Simp = 3/11/24/123. Min dist 5.0e-01.
Number of locations of not maximal dimension: 0
Plot the locations
"""
print("\n--- Visualization of location in ball ---")

# %% In R^2
print("Location in R^2")
# Build triangulation
nb_points, dim_ambient = 8, 2
points = random_sample_sphere(nb_points, dim_ambient)
tr_sphere = TriangulationSphere(points, verbose=True)
tr_ball = TriangulationBall(tr_sphere, verbose=True)
# Locate points
nb_points_sample = 10000
points_sample = random_sample_ball(nb_points_sample, dim_ambient)
locations = [tr_ball.point_location(y).facet_idx for y in points_sample]
locations = [tr_ball.facets[idx] for idx in locations]
# Create plot
print("Plot the locations")
fig, _ = plot_sample_disk(
    points_sample=points_sample,
    locations=locations,
    title=r"Point location in $B^2$",
    plot=False,
)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_ball_point_location_b2.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% In R^3
print("\nLocation in R^3")
# Build triangulation
nb_points, dim_ambient = 5, 3
points = random_sample_sphere(nb_points, dim_ambient)
tr_sphere = TriangulationSphere(
    input_data="evenly_spaced",
    dimension=dim_ambient - 1,
    nb_points=nb_points,
    verbose=True,
)
tr_ball = TriangulationBall(tr_sphere, verbose=True)
# Locate points
nb_points_sample = 5000
points_sample = random_sample_ball(nb_points_sample, dim_ambient)
locations = [tr_ball.point_location(y).facet_idx for y in points_sample]
locations = [tr_ball.facets[idx] for idx in locations]
# Create plot
fig, _ = plot_sample_ball(
    points_sample=points_sample,
    locations=locations,
    title=r"Point location in $B^3$",
    cmap="magma",
    plot=False,
)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_ball_point_location_b3.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% --- Execution time of location ------------------------------------------------------------------------------------
""" 
Build triangulation in ambient dim 2 from 1000 points
	Sphere: Locate 1000 points... Time taken: 0.079157 seconds
	Ball:   Locate 1000 points... Time taken: 0.111230 seconds
Build triangulation in ambient dim 3 from 1000 points
	Sphere: Locate 1000 points... Time taken: 0.103607 seconds
	Ball:   Locate 1000 points... Time taken: 0.147340 seconds
Build triangulation in ambient dim 4 from 1000 points
	Sphere: Locate 1000 points... Time taken: 0.148094 seconds
	Ball:   Locate 1000 points... Time taken: 0.237199 seconds
Build triangulation in ambient dim 5 from 1000 points
	Sphere: Locate 1000 points... Time taken: 0.231349 seconds
	Ball:   Locate 1000 points... Time taken: 0.271885 seconds
Build triangulation in ambient dim 6 from 1000 points
	Sphere: Locate 1000 points... Time taken: 0.317287 seconds
	Ball:   Locate 1000 points... Time taken: 0.361771 seconds
"""
print("\n--- Execution time of location ---\n")

# Compare execution time location methods
for nb_points_hull, nb_points_sample, dim_ambient in [
    [1000, 1000, 2],
    [1000, 1000, 3],
    [1000, 1000, 4],
    [1000, 1000, 5],
    [1000, 1000, 6],
]:
    points_hull = random_sample_sphere(nb_points_hull, dim_ambient)
    points_sample = random_sample_ball(nb_points_sample, dim_ambient)
    norms = np.linalg.norm(points_sample, axis=1, keepdims=True)
    points_sample_sphere = points_sample / norms
    print(
        f"Build triangulation in ambient dim {dim_ambient} from {nb_points_hull} points"
    )

    # Build triangulation
    tr_sphere = TriangulationSphere(points_hull)
    tr_ball = TriangulationBall(tr_sphere)

    # Locate on sphere
    print(f"\tSphere: Locate {nb_points_sample} points", end="... ")
    start = time.perf_counter()
    [tr_sphere.point_location(y) for y in points_sample_sphere]
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")

    # Locate in ball
    print(f"\tBall:   Locate {nb_points_sample} points", end="... ")
    start = time.perf_counter()
    [tr_ball.point_location(y) for y in points_sample]
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")

# %% --- Visualization of polygonal circular path ----------------------------------------------------------------------
"""
Build triangulation in ambient dim 2 from 10 points
Length: 0.22238889626862463 (polyhedron) / 0.22676175892391764 (sphere) - 4 pieces

Build triangulation in ambient dim 3 from 100 points
Length: 0.5432049848815332 (polyhedron) / 0.5580810624049316 (sphere) - 14 pieces

Build triangulation in ambient dim 4 from 500 points
Length: 1.0172837770424712 (polyhedron) / 1.0595675623683682 (sphere) - 12 pieces
Arc distance: 1.0595675623683682
"""
print("\n--- Visualization of polygonal circular path ---")

# %% Build a triangulation of the 2-ball
nb_points, dim_ambient = 30, 2
print(f"\nBuild triangulation in ambient dim {dim_ambient} from {nb_points} points")
tr_sphere = TriangulationSphere("random", dim_ambient - 1, nb_points)
tr_ball = TriangulationBall(tr_sphere)
# Draw two random points on the ball, from points on sphere and random norm in [0,1]
x, y = random_sample_sphere(2, dim_ambient)
norm = np.random.rand()
x, y = x * norm, y * norm
# Compute the polygonal circular path between these two points
path = tr_ball.circular_path(x, y)
length_poly = sum(piece.length_in_complex for piece in path)
# length_ball = sum(piece.length_in_space for piece in path)
length_ball = None
print(
    f"Length: {length_poly} (polyhedron) / {length_ball} (sphere) - {len(path)} pieces"
)
# Compare with arc distance between x and y
arc_dist = euclidean_to_geodesic_distance(np.linalg.norm(x - y), norm)
print("Arc distance:", arc_dist)
# Plot the path on the ball
fig, ax = plot_triangulated_disk(
    tr_ball, alpha=0.3, cmap="turbo", title=r"Arc on $S^2$", plot=False
)
vtx = np.array(
    [piece.start_loc.point_in_complex for piece in path]
    + [path[-1].end_loc.point_in_complex]
)
ax.scatter(vtx[:, 0], vtx[:, 1], c="black", s=20, zorder=11)
pts_path = np.array([tr_ball.sample_on_path(path, t) for t in np.linspace(0, 1, 1000)])
add_colored_path(ax, pts_path, nb_bands=4, lw=3, zorder=10)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_ball_arc_b2.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% Build a triangulation of the 3-ball
nb_points, dim_ambient = 100, 3
print(f"\nBuild triangulation in ambient dim {dim_ambient} from {nb_points} points")
tr_sphere = TriangulationSphere("random", dim_ambient - 1, nb_points)
tr_ball = TriangulationBall(tr_sphere)
# Draw two random points on the ball, from points on sphere and random norm in [0,1]
x, y = random_sample_sphere(2, dim_ambient)
norm = np.random.rand()
x, y = x * norm, y * norm
# Compute the polygonal circular path between these two points
path = tr_ball.circular_path(x, y)
length_poly = sum(piece.length_in_complex for piece in path)
length_ball = sum(piece.length_in_space for piece in path)
print(
    f"Length: {length_poly} (polyhedron) / {length_ball} (sphere) - {len(path)} pieces"
)
arc_dist = euclidean_to_geodesic_distance(np.linalg.norm(x - y), norm)
print("Arc distance:", arc_dist)
# Plot the path on the ball
fig, ax = plot_triangulated_ball(
    tr_ball, alpha=0.05, cmap="turbo", title=r"Arc in $B^3$", plot=False
)
vtx = np.array(
    [piece.start_loc.point_in_complex for piece in path]
    + [path[-1].end_loc.point_in_complex]
)
ax.scatter(
    vtx[:, 0], vtx[:, 1], vtx[:, 2], c="black", s=15, depthshade=False, zorder=11
)
pts_path = np.array([tr_ball.sample_on_path(path, t) for t in np.linspace(0, 1, 1000)])
add_colored_path(ax, pts_path, nb_bands=4, lw=3, zorder=10)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_ball_arc_b3.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% Build a triangulation of the 4-ball
nb_points, dim_ambient = 500, 4
print(f"\nBuild triangulation in ambient dim {dim_ambient} from {nb_points} points")
tr_sphere = TriangulationSphere("random", dim_ambient - 1, nb_points)
tr_ball = TriangulationBall(tr_sphere)
# Draw two random points on the ball, from points on sphere and random norm in [0,1]
x, y = random_sample_sphere(2, dim_ambient)
norm = np.random.rand()
x, y = x * norm, y * norm
# Compute the polygonal circular path between these two points
path = tr_ball.circular_path(x, y)
length_poly = sum(piece.length_in_complex for piece in path)
length_ball = sum(piece.length_in_space for piece in path)
print(
    f"Length: {length_poly} (polyhedron) / {length_ball} (sphere) - {len(path)} pieces"
)
# Compare with arc distance between x and y
arc_dist = euclidean_to_geodesic_distance(np.linalg.norm(x - y), norm)
print("Arc distance:", arc_dist)

# %% --- Execution time of circular path -------------------------------------------------------------------------------
"""
Execution time of circular path
Path between 10 pairs on B^2 from 100 points... Time taken: 0.066659 seconds
Path between 100 pairs on B^3 from 1000 points... Time taken: 0.875193 seconds
Path between 100 pairs on B^4 from 1000 points... Time taken: 0.614886 seconds
Path between 100 pairs on B^5 from 1000 points... Time taken: 0.580879 seconds
Path between 100 pairs on B^6 from 1000 points... Time taken: 0.796353 seconds
"""
print("\nExecution time of circular path")

for nb_points_codomain, nb_points_sample, dim_ambient in [
    [100, 10, 2],
    [1000, 100, 3],
    [1000, 100, 4],
    [1000, 100, 5],
    [1000, 100, 6],
]:
    # Build triangulation
    tr_sphere = TriangulationSphere("random", dim_ambient - 1, nb_points_codomain)
    tr_ball = TriangulationBall(tr_sphere)
    # Define sample of points to build paths
    x_sample = random_sample_sphere(nb_points_sample, dim_ambient)
    y_sample = random_sample_sphere(nb_points_sample, dim_ambient)
    norm = np.random.rand(nb_points_sample, 1)
    x_sample, y_sample = x_sample * norm, y_sample * norm
    # Build paths
    print(
        f"Path between {nb_points_sample} pairs on B^{dim_ambient} from {nb_points_codomain} points",
        end="... ",
    )
    start = time.perf_counter()
    for x, y in zip(x_sample, y_sample):
        _ = tr_ball.circular_path(x, y)
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")


# %% --- Visualization of equiconnecting map ---------------------------------------------------------------------------
"""
Build triangulation in ambient dim 2 from 20 points
Length of path: 0.7563007119060392 - Number of pieces: 9

Build triangulation in ambient dim 3 from  100 points
Length of path: 0.5866529462896667 - Number of pieces: 7

Build triangulation in ambient dim 4 from  500 points
Length of path: 2.340927976493067 - Number of pieces: 27
Geodesic length of path: 2.4038702171913275
Arc distance: 2.403870217191328
"""
print("\n--- Equiconnecting map ---")

# %% Build a triangulation of the 2-ball
nb_points, dim_ambient = 30, 2
print(f"\nBuild triangulation in ambient dim {dim_ambient} from {nb_points} points")
tr_sphere = TriangulationSphere("random", dim_ambient - 1, nb_points)
tr_ball = TriangulationBall(tr_sphere)
# Draw random points on the ball
x, y = random_sample_ball(2, dim_ambient)
# Compute the equiconnecting path between these two points
path = tr_ball.equiconnecting_path(x, y)
length_poly = sum(piece.length_in_complex for piece in path)
# length_ball = sum(piece.length_in_space for piece in path)
length_ball = None
print(
    f"Length: {length_poly} (polyhedron) / {length_ball} (sphere) - {len(path)} pieces"
)
# Plot the path on the ball
fig, ax = plot_triangulated_disk(
    tr_ball, alpha=0.3, cmap="turbo", title=r"Equiconnecting path on $B^2$", plot=False
)
vtx = np.array(
    [piece.start_loc.point_in_complex for piece in path]
    + [path[-1].end_loc.point_in_complex]
)
ax.scatter(vtx[:, 0], vtx[:, 1], c="black", s=20, zorder=11)
pts_path = np.array([tr_ball.sample_on_path(path, t) for t in np.linspace(0, 1, 1000)])
add_colored_path(ax, pts_path, nb_bands=4, lw=3, zorder=10)
# For comparison, plot path on the Euclidean disk
point_complex_to_space = lambda tr, pt: pt / tr.point_location(pt).apothem
pts_path_spc = np.array([point_complex_to_space(tr_ball, pt) for pt in pts_path])
add_colored_path(ax, pts_path_spc, nb_bands=1, lw=1, zorder=10, cols=("magenta", "red"))
for pt in [x, y]:
    ax.scatter(pt[0], pt[1], c="magenta", s=50, zorder=12, marker="x")
fig.show()

# %% Now, for a bunch of points.
print("Equiconnecting paths for a few pairs of points")
# Plot the triangulation.
fig, ax = plot_triangulated_disk(
    tr_ball, alpha=0.2, cmap="turbo", title=r"Equiconnecting paths on $B^2$", plot=False
)
# Draw pairs of random points on the ball.
nb_pairs = 10
for _ in range(nb_pairs):
    x, y = random_sample_ball(2, dim_ambient)
    # Compute the polygonal circular path between these two points
    path = tr_ball.equiconnecting_path(x, y)
    # Plot the path on the ball
    vtx = np.array(
        [piece.start_loc.point_in_complex for piece in path]
        + [path[-1].end_loc.point_in_complex]
    )
    ax.scatter(vtx[:, 0], vtx[:, 1], s=10, zorder=12)
    pts_path = np.array(
        [tr_ball.sample_on_path(path, t) for t in np.linspace(0, 1, 5000)]
    )
    # add_colored_path(ax, pts_path, nb_bands=1, lw=1, zorder=10)
    ax.plot(pts_path[:, 0], pts_path[:, 1], lw=2.5, zorder=11)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_ball_equiconnecting_map_b2.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% Now, with points approaching the origin.
print("Equiconnecting paths approaching the origin")
# Plot the triangulation.
fig, ax = plot_triangulated_disk(
    tr_ball, alpha=0.2, cmap="turbo", title=r"Equiconnecting paths on $B^2$", plot=False
)
# Draw pairs of random points on the ball.
nb_pairs = 20
x0, y0 = random_sample_sphere(2, dim_ambient)
x0 *= 0.8
norms = np.linspace(0.3, 0.7, nb_pairs)
# norms = np.linspace(0.35, 0.55, nb_pairs)
for norm in reversed(norms):
    x, y = x0 * norm, y0 * norm
    # Compute the polygonal circular path between these two points
    path = tr_ball.equiconnecting_path(x, y)
    # Plot the path on the ball
    vtx = np.array(
        [piece.start_loc.point_in_complex for piece in path]
        + [path[-1].end_loc.point_in_complex]
    )
    ax.scatter(vtx[:, 0], vtx[:, 1], s=10, zorder=12)
    pts_path = np.array(
        [tr_ball.sample_on_path(path, t) for t in np.linspace(0, 1, 5000)]
    )
    # add_colored_path(ax, pts_path, nb_bands=1, lw=1, zorder=10)
    ax.plot(pts_path[:, 0], pts_path[:, 1], lw=2, zorder=11)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_ball_equiconnecting_map_b2-approaching_origin.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% Build a triangulation of the 3-ball
nb_points, dim_ambient = 50, 3
print(f"\nBuild triangulation in ambient dim {dim_ambient} from {nb_points} points")
tr_sphere = TriangulationSphere("random", dim_ambient - 1, nb_points)
tr_ball = TriangulationBall(tr_sphere)
# Draw random points on the ball
x, y = random_sample_ball(2, dim_ambient)
# Compute the equiconnecting path between these two points
path = tr_ball.equiconnecting_path(x, y)
length_poly = sum(piece.length_in_complex for piece in path)
# length_ball = sum(piece.length_in_space for piece in path)
length_ball = None
print(
    f"Length: {length_poly} (polyhedron) / {length_ball} (sphere) - {len(path)} pieces"
)
# Plot the path on the ball
vtx = np.array(
    [piece.start_loc.point_in_complex for piece in path]
    + [path[-1].end_loc.point_in_complex]
)
pts_path = np.array([tr_ball.sample_on_path(path, t) for t in np.linspace(0, 1, 1000)])
fig, ax = plot_triangulated_ball(
    tr_ball, alpha=0.05, cmap="turbo", title=r"Equiconnecting path in $B^3$", plot=False
)
add_colored_path(ax, pts_path, nb_bands=4, lw=3, zorder=10)
ax.scatter(
    vtx[:, 0], vtx[:, 1], vtx[:, 2], c="black", s=15, depthshade=False, zorder=11
)
fig.show()

# %% Now, for a bunch of points.
print("Equiconnecting paths for a few pairs of points")
# Plot the triangulation.
fig, ax = plot_triangulated_ball(
    tr_ball,
    alpha=0.025,
    cmap="Wistia",
    title=r"Equiconnecting paths in $B^3$",
    plot=False,
)
# Draw pairs of random points on the ball.
nb_pairs = 10
for _ in range(nb_pairs):
    x, y = random_sample_ball(2, dim_ambient)
    # Compute the polygonal circular path between these two points
    path = tr_ball.equiconnecting_path(x, y)
    # Plot the path on the ball
    vtx = np.array(
        [piece.start_loc.point_in_complex for piece in path]
        + [path[-1].end_loc.point_in_complex]
    )
    ax.scatter(vtx[:, 0], vtx[:, 1], vtx[:, 2], s=10, zorder=12)
    pts_path = np.array(
        [tr_ball.sample_on_path(path, t) for t in np.linspace(0, 1, 5000)]
    )
    # add_colored_path(ax, pts_path, nb_bands=1, lw=1, zorder=10)
    ax.plot(pts_path[:, 0], pts_path[:, 1], pts_path[:, 2], lw=3, zorder=11)
fig.show()
if SAVE_FIGURES:
    fig.savefig(
        "figures/test_triangulations_ball_equiconnecting_map_b3.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=DPI,
    )

# %% --- Execution time of equiconnecting map -------------------------------------------------------------------------
"""
Execution time of equiconnecting path
Path between 10 pairs on B^2 from 1000 points... Time taken: 0.530281 seconds
Path between 100 pairs on B^3 from 1000 points... Time taken: 0.833225 seconds
Path between 100 pairs on B^4 from 1000 points... Time taken: 0.678455 seconds
Path between 100 pairs on B^5 from 1000 points... Time taken: 0.602271 seconds
Path between 100 pairs on B^6 from 1000 points... Time taken: 0.738808 seconds
"""
print("\nExecution time of equiconnecting path")
for nb_points_codomain, nb_points_sample, dim_ambient in [
    [1000, 10, 2],
    [1000, 100, 3],
    [1000, 100, 4],
    [1000, 100, 5],
    [1000, 100, 6],
]:
    # Build triangulation
    tr_sphere = TriangulationSphere("random", dim_ambient - 1, nb_points_codomain)
    tr_ball = TriangulationBall(tr_sphere)
    # Define sample of points to build paths
    x_sample = random_sample_ball(nb_points_sample, dim_ambient)
    y_sample = random_sample_ball(nb_points_sample, dim_ambient)
    # Build paths
    print(
        f"Path between {nb_points_sample} pairs on B^{dim_ambient} from {nb_points_codomain} points",
        end="... ",
    )
    start = time.perf_counter()
    for x, y in zip(x_sample, y_sample):
        _ = tr_ball.equiconnecting_path(x, y)
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")
