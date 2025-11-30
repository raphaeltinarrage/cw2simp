"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/tests/test_delaunay.py

------------------------------------------------------------------------------------------------------------------------

This script illustrates the use of the SphericalDelaunay class.

------------------------------------------------------------------------------------------------------------------------

Bookmarks:
    Running time creation hull
    Running time update hull
    Qhull sanity check
    Delaunay refinements
    Visualization of subdivisions of S^2

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import time

# Third-party imports.
import numpy as np
import matplotlib

# Local imports.
from spherical_delaunay import SphericalDelaunay, Sampling, Steiner, Check
from utils import (
    random_sample_sphere,
    plot_triangulated_sphere,
    plot_multiple_triangulated_spheres,
)

# Configure matplotlib.
matplotlib.use("TkAgg")

# %% --- Running times creation hull ---
""" 
Build hull in ambient dim 2 from 10000 points
Build hull... Time taken: 0.014061 seconds
Check vertices... Time taken: 0.000004 seconds
Check distance... Time taken: 0.005505 seconds
Check area... Time taken: 0.123319 seconds
| Convex hull                    | Hidden points/Min length/Min area = 0/2.1e-09/1.1e-08.

Build hull in ambient dim 3 from 10000 points
Build hull... Time taken: 0.028868 seconds
Check vertices... Time taken: 0.000004 seconds
Check distance... Time taken: 0.006155 seconds
Check area... Time taken: 0.219325 seconds
| Convex hull                    | Hidden points/Min length/Min area = 0/1.7e-04/7.9e-07.

Build hull in ambient dim 4 from 10000 points
Build hull... Time taken: 0.138000 seconds
Check vertices... Time taken: 0.000004 seconds
Check distance... Time taken: 0.007980 seconds
Check area... Time taken: 0.728132 seconds
| Convex hull                    | Hidden points/Min length/Min area = 0/6.4e-03/2.7e-07.

Build hull in ambient dim 5 from 5000 points
Build hull... Time taken: 0.534947 seconds
Check vertices... Time taken: 0.000008 seconds
Check distance... Time taken: 0.005813 seconds
Check area... Time taken: 1.658243 seconds
| Convex hull                    | Hidden points/Min length/Min area = 0/2.4e-02/2.1e-07.
"""
print("\n--- Running times creation hull ---")

for nb_points_hull, dim_ambient in [
    [10000, 2],
    [10000, 3],
    [10000, 4],
    [5000, 5],
]:
    points_hull = random_sample_sphere(nb_points_hull, dim_ambient)
    print(f"\nBuild hull in ambient dim {dim_ambient} from {nb_points_hull} points")

    # Build hull
    print(f"Build hull", end="... ")
    start = time.perf_counter()
    sd = SphericalDelaunay(
        input_data=points_hull, checks=(Check.VERTICES, Check.DISTANCE)
    )
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")

    # Sanity checks
    for check in [Check.VERTICES, Check.DISTANCE, Check.AREA]:
        print(f"Check {check}", end="... ")
        start = time.perf_counter()
        sd.sanity_check(checks=(check,))
        end = time.perf_counter()
        print(f"Time taken: {end - start:.6f} seconds")
    sd.sanity_check(checks=(Check.ALL,), verbose=True)


# %% --- Running times update hull ---
""" 
Build hull in ambient dim 2 from 10000 points... Time taken: 0.042385 seconds
Add 10000 points... Time taken: 0.872627 seconds
Build from scratch...  Time taken: 0.018704 seconds
from scratch faster

Build hull in ambient dim 2 from 10000 points... Time taken: 0.008754 seconds
Add 1000 points... Time taken: 0.032213 seconds
Build from scratch...  Time taken: 0.008942 seconds
from scratch faster

Build hull in ambient dim 3 from 10000 points... Time taken: 0.020356 seconds
Add 10000 points... Time taken: 0.199400 seconds
Build from scratch...  Time taken: 0.058134 seconds
from scratch faster

Build hull in ambient dim 3 from 10000 points... Time taken: 0.027713 seconds
Add 1000 points... Time taken: 0.011569 seconds
Build from scratch...  Time taken: 0.025540 seconds
update faster

Build hull in ambient dim 4 from 10000 points... Time taken: 0.128357 seconds
Add 10000 points... Time taken: 0.802447 seconds
Build from scratch...  Time taken: 0.355414 seconds
from scratch faster

Build hull in ambient dim 4 from 10000 points... Time taken: 0.154515 seconds
Add 1000 points... Time taken: 0.096762 seconds
Build from scratch...  Time taken: 0.154902 seconds
update faster

Build hull in ambient dim 5 from 10000 points... Time taken: 1.167441 seconds
Add 5000 points... Time taken: 1.936906 seconds
Build from scratch...  Time taken: 1.953393 seconds
update faster

Build hull in ambient dim 5 from 10000 points... Time taken: 1.256163 seconds
Add 500 points... Time taken: 0.570281 seconds
Build from scratch...  Time taken: 1.309981 seconds
update faster
"""
print("\n--- Running times update hull ---")
# It is quicker to compute the hull from scratch (restart=True) with N2 = 10000, but not with N2 = 100.


for nb_points_hull, nb_points_add, dim_ambient in [
    [10000, 10000, 2],
    [10000, 1000, 2],
    [10000, 10000, 3],
    [10000, 1000, 3],
    [10000, 10000, 4],
    [10000, 1000, 4],
    [10000, 5000, 5],
    [10000, 500, 5],
]:
    points_hull = random_sample_sphere(nb_points_hull, dim_ambient)
    points_add = random_sample_sphere(nb_points_add, dim_ambient)
    points_all = np.vstack((points_hull, points_add))
    print(
        f"\nBuild hull in ambient dim {dim_ambient} from {nb_points_hull} points",
        end="... ",
    )

    # Build hull
    start = time.perf_counter()
    sd = SphericalDelaunay(input_data=points_hull)
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")

    # Update
    print(f"Add {nb_points_add} points", end="... ")
    start = time.perf_counter()
    sd.hull.add_points(points_add, restart=False)
    end = time.perf_counter()
    time_update = end - start
    print(f"Time taken: {end - start:.6f} seconds")

    # Build from scratch
    print(f"Build from scratch", end="...  ")
    start = time.perf_counter()
    sd = SphericalDelaunay(input_data=points_all)
    end = time.perf_counter()
    time_from_scratch = end - start
    print(f"Time taken: {end - start:.6f} seconds")

    if time_update < time_from_scratch:
        print("update faster")
    else:
        print("from scratch faster")


# %% --- Qhull sanity check ---
""" 
Random hull

Repeat vertex (update hull)
In sanity_check, 10000 vertices != 10001 points.

Repeat vertex (build hull from scratch)
In sanity_check, 10000 vertices != 10001 points.

Close vertex
In sanity_check, 10000 vertices != 10001 points.

Coplanar
"""
print("\n--- Qhull sanity check ---")


nb_points_hull, dim_ambient = 10000, 3
points = random_sample_sphere(nb_points_hull, dim_ambient)

# This ch does not return error
print("\nRandom hull")
sd = SphericalDelaunay(points, checks=(Check.ALL,))

# This one does (repeated vertex is not on the hull)
print("\nRepeat vertex (update hull)")
try:
    sd.hull.add_points([points[0]], restart=True)
    sd.sanity_check(checks=(Check.ALL,))
except ValueError as e:
    print(e)

# Same thing here, with hull from scratch
print("\nRepeat vertex (build hull from scratch)")
points_with_repetition = np.vstack((points, points[0]))
try:
    sd = SphericalDelaunay(points_with_repetition, checks=(Check.ALL,))
except ValueError as e:
    print(e)

# Also error with close vertex
print("\nClose vertex")
alpha = 1e-14
new_point = alpha * points[0] + (1 - alpha) * points[1]
new_point /= np.linalg.norm(new_point)
sd = SphericalDelaunay(points, checks=(Check.ALL,))
try:
    sd.hull.add_points([new_point])
    sd.sanity_check(checks=(Check.ALL,))
except ValueError as e:
    print(e)

# Coplanar points. Actually, they are not spherical coplanar, so no error is raised.
print("\nCoplanar")
new_point = (points[0] + points[1]) / 2
new_point /= np.linalg.norm(new_point)
points_with_coplanarity = np.vstack((points, new_point))
sd = SphericalDelaunay(points_with_coplanarity, checks=(Check.ALL,))


# %% --- Delaunay refinements ---
"""
Now, with the *spherical* computation of minicenter and circumcenter, sliver simplices arrive later.

Apply 2 centroid subdivision
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/8984/17964.
Apply 2 edgewise subdivision
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/15970/31936.
Apply 2 barycentric subdivision
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/35930/71856.
Apply 2 circumcenter subdivision
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/8984/17964.
Apply 2 minicenter subdivision
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/8984/17964.

Repeat subdivisions until error in ambient dim 2 - from points
Number of subdivisions yielding Qhull error with centroid subdivisions: 21 -> In sanity_check, 139 vertices != 142 points.
Number of subdivisions yielding Qhull error with edgewise subdivisions: 21 -> In sanity_check, 139 vertices != 142 points.
Number of subdivisions yielding Qhull error with barycentric subdivisions: 21 -> In sanity_check, 139 vertices != 142 points.
Number of subdivisions yielding Qhull error with circumcenter subdivisions: 21 -> In sanity_check, 139 vertices != 142 points.
Number of subdivisions yielding Qhull error with minicenter subdivisions: 21 -> In sanity_check, 139 vertices != 142 points.

Repeat subdivisions until error in ambient dim 3 - from points
Number of subdivisions yielding Qhull error with centroid subdivisions: 29 -> In sanity_check, sliver simplex: area 6.207080098683886e-15.
Number of subdivisions yielding Qhull error with edgewise subdivisions: 21 -> In sanity_check, sliver simplex: area 9.45907410819706e-15.
Number of subdivisions yielding Qhull error with barycentric subdivisions: 20 -> In sanity_check, sliver simplex: area 8.399627801915053e-15.
Number of subdivisions yielding Qhull error with circumcenter subdivisions: 27 -> In sanity_check, 289 vertices != 290 points.
Number of subdivisions yielding Qhull error with minicenter subdivisions: 23 -> In sanity_check, sliver simplex: area 6.387160437470575e-15.

Repeat subdivisions until error in ambient dim 4 - from simplex
No Qhull error with centroid method until 3 subdivisions
No Qhull error with edgewise method until 3 subdivisions
No Qhull error with barycentric method until 3 subdivisions
No Qhull error with circumcenter method until 3 subdivisions
No Qhull error with minicenter method until 3 subdivisions

Repeat subdivisions until error in ambient dim 5 - from simplex
No Qhull error with centroid method until 2 subdivisions
Number of subdivisions yielding Qhull error with edgewise method: 1 -> In sanity_check, sliver simplex: area 0.0.
No Qhull error with barycentric method until 2 subdivisions
No Qhull error with circumcenter method until 2 subdivisions
No Qhull error with minicenter method until 2 subdivisions
"""
print("\n--- Delaunay refinements ---\n")


# Print information subdivisions
nb_points_hull, dim_ambient = 1000, 3
points = random_sample_sphere(nb_points_hull, dim_ambient)
nb_subdivisions = 2

for method in Steiner:
    print(f"Apply {nb_subdivisions} {method} subdivision")
    sd = SphericalDelaunay(points)
    for i in range(nb_subdivisions):
        sd.subdivision(bad_simplices=None, method=method)
    sd.print_information()

# Repeat subdivision until error - from points
nb_points_hull = 100
for dim_ambient in [2, 3]:
    print(
        f"\nRepeat subdivisions until error in ambient dim {dim_ambient} - from points"
    )
    points = random_sample_sphere(nb_points_hull, dim_ambient)
    for method in Steiner:
        sd = SphericalDelaunay(points)
        nb_subdivisions = 1
        while True:
            try:
                sd.subdivision(
                    bad_simplices=np.array([[0]]),
                    method=method,
                    restart=True,
                    checks=(Check.ALL,),
                )
                nb_subdivisions += 1
            except Exception as e:
                print(
                    f"Number of subdivisions yielding Qhull error with {method} subdivisions: {nb_subdivisions} -> {e}"
                )
                break

# Repeat subdivision until error - from simplex
for dim_ambient in [4, 5]:
    print(
        f"\nRepeat subdivisions until error in ambient dim {dim_ambient} - from simplex"
    )
    for method in Steiner:
        sd = SphericalDelaunay(
            input_data=Sampling.STANDARD_SIMPLEX, dim_sphere=dim_ambient - 1
        )
        nb_subdivisions = 0
        while True:
            try:
                nb_subdivisions += 1
                sd.subdivision(
                    bad_simplices=None,
                    method=method,
                    restart=True,
                    checks=(Check.ALL,),
                )
                # Exit the loop and print a message when nb_subdivisions is large.
                nb_subdivisions_max = 7 if method != Steiner.BARYCENTRIC else 1
                if nb_subdivisions == nb_subdivisions_max:
                    print(
                        f"No Qhull error with {method} method until {nb_subdivisions} subdivisions"
                    )
                    break
            except Exception as e:
                print(
                    f"Number of subdivisions yielding Qhull error with {method} method: {nb_subdivisions} -> {e}"
                )
                break

# %%  --- Visualization of subdivisions of S^2 ---
""" 
From evenly spaced sample and 1 subdivision
From random sample and 1 subdivision
From vertices simplex and 4 subdivisions
Plot one sphere - barycentric subdivision
Plot one sphere - evenly spaced points
"""
print("\n--- Visualization of subdivisions of S^2 ---\n")


# From random sample and 1 subdivision
print("From evenly spaced sample and 1 subdivision")
nb_points_hull, dim_ambient = 100, 3
nb_subdivisions = 1
sds = []
for method in Steiner:
    sd = SphericalDelaunay(
        input_data=Sampling.EVENLY_SPACED,
        dim_sphere=dim_ambient - 1,
        nb_points=nb_points_hull,
        subdivide=nb_subdivisions,
    )
    for i in range(nb_subdivisions):
        sd.subdivision(bad_simplices=None, method=method)
    sds.append(sd)
titles = [
    "centroid",
    "edgewise",
    "barycentric",
    "circumcenter",
    "incenter",
    "minicenter",
]
plot_multiple_triangulated_spheres(sds, titles=titles, cmap="magma")

# From random sample and 1 subdivision
print("From random sample and 1 subdivision")
nb_points_hull, dim_ambient = 100, 3
points = random_sample_sphere(nb_points_hull, dim_ambient)
nb_subdivisions = 1
sds = []
for method in Steiner:
    sd = SphericalDelaunay(points)
    for i in range(nb_subdivisions):
        sd.subdivision(bad_simplices=None, method=method)  # , checks=["distance"])
    sds.append(sd)
plot_multiple_triangulated_spheres(sds, titles=titles, cmap="magma")

# From vertices simplex and subdivisions
nb_subdivisions = 4
print(f"From vertices simplex and {nb_subdivisions} subdivisions")
dim_ambient = 3
sds = []
for method in Steiner:
    sd = SphericalDelaunay(
        input_data=Sampling.STANDARD_SIMPLEX,
        dim_sphere=dim_ambient - 1,
        subdivide=nb_subdivisions,
        method_subdivision=method,
    )
    sds.append(sd)
titles = [f"{nb_subdivisions} {method} subdivisions" for method in titles]
plot_multiple_triangulated_spheres(sds, titles=titles, cmap="magma")

# Plot one sphere - barycentric subdivision
print("Plot one sphere - barycentric subdivision")
method = Steiner.BARYCENTRIC
dim_ambient = 3
nb_subdivisions = 4
sd = SphericalDelaunay(
    input_data=Sampling.STANDARD_SIMPLEX,
    dim_sphere=dim_ambient - 1,
    subdivide=nb_subdivisions,
    method_subdivision=method,
)
plot_triangulated_sphere(sd, title=method)

# Plot one sphere - evenly spaced points
print("Plot one sphere - evenly spaced points")
dim_ambient = 3
nb_points_hull = 1000
sd = SphericalDelaunay(
    input_data=Sampling.EVENLY_SPACED,
    dim_sphere=dim_ambient - 1,
    nb_points=nb_points_hull,
)
plot_triangulated_sphere(sd, title="evenly spaced points")
