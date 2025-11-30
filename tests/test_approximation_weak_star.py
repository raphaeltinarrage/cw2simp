"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/tests/test_approximation_weak_star.py

------------------------------------------------------------------------------------------------------------------------

This script illustrates the use of the approximation module, with weak star condition.

------------------------------------------------------------------------------------------------------------------------

Bookmarks:
    Simplicial approximation via global and local subdivisions on S^1
    Simplicial approximation with different refinement methods on S^2
    Comparison between suspension and quotient map on S^2
    Running times weak star approximation
    Simplicial approximation on S^4

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import time

# Third-party imports.
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# Local imports.
from triangulations import TriangulationSphere
from spherical_delaunay import SphericalDelaunay
from approximation import simplicial_approximation
from utils import (
    SuspensionMap,
    QuotientMapS2,
    random_sample_sphere,
    plot_sample_circle,
)

# Configure matplotlib.
matplotlib.use("TkAgg")

# %%--- Simplicial approximation via global and local subdivisions on S^1 ---
""" 
Simplicial approximation to map of degree 1 with local subdivision False
| Spherical Delaunay             | Dimension/Vertices/Facets = 1/640/640.

Simplicial approximation to map of degree 1 with local subdivision True
| Spherical Delaunay             | Dimension/Vertices/Facets = 1/54/54.
"""
print("\n--- Simplicial approximation via global and local subdivisions on S^1 ---")


# Map to approximate
degree = 1
continuous_map = SuspensionMap(degree=degree).map
# Domain
dim_sphere_domain = 1
nb_points_domain = 10
points_domain = random_sample_sphere(nb_points_domain, dim_sphere_domain + 1)
# Codomain
nb_points_codomain = 10
points_codomain = random_sample_sphere(nb_points_codomain, dim_sphere_domain + 1)
tr_codomain = TriangulationSphere(points_codomain).to_triangulation()
for local_subdivision in [False, True]:
    print(
        f"\nSimplicial approximation to map of degree {degree} with local subdivision {local_subdivision}"
    )
    # Simplicial approximation
    sd_domain = SphericalDelaunay(points_domain)
    _, location_map = simplicial_approximation(
        sd_domain,
        tr_codomain,
        continuous_map,
        method_subdivision="centroid",
        local_subdivision=local_subdivision,
        verbose=False,
    )
    sd_domain.print_information()
    # Plot
    plot_sample_circle(
        points_domain=sd_domain.hull.points,
        points_codomain=points_codomain,
        locations=[loc.simplex for loc in location_map],
        title=f"Local subdivision {local_subdivision}",
    )


# %%--- Simplicial approximation with different refinement methods on S^2 ---
"""" 
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 2/20/36/110. Min dist 5.1e-01. Mesh ratio 4.5e-01.

Simplicial approximation to map of degree 5 on S^2 with centroid subdivisions
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/3443/6882.
Simplicial approximation to map of degree 5 on S^2 with circumcenter subdivisions
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/3713/7422.
Simplicial approximation to map of degree 5 on S^2 with minicenter subdivisions
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/3696/7388.
Simplicial approximation to map of degree 5 on S^2 with edgewise subdivisions
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/4466/8928.
Simplicial approximation to map of degree 5 on S^2 with barycentric subdivisions
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/4466/8928.
"""
print("\n--- Simplicial approximation with different refinement methods on S^2 ---\n")


# Map to approximate
degree = 5
continuous_map = SuspensionMap(degree=degree).map
# Domain
dim_sphere = 2
nb_points_domain = 50
# Codomain
tr_codomain = TriangulationSphere(
    input_data="standard_simplex",
    dimension=dim_sphere,
    subdivide=2,
    method_subdivision="centroid",
    verbose=True,
).to_triangulation()
print()
methods = ["centroid", "circumcenter", "minicenter", "edgewise", "barycentric"]
for method in methods:
    print(
        f"Simplicial approximation to map of degree {degree} on S^{dim_sphere} with {method} subdivisions"
    )
    # Domain
    sd_domain = SphericalDelaunay(
        input_data="evenly_spaced",
        dim_sphere=dim_sphere,
        nb_points=nb_points_domain,
        verbose=False,
    )
    # Simplicial approximation
    simplicial_multimap, location_map = simplicial_approximation(
        sd_domain, tr_codomain, continuous_map, method_subdivision=method, verbose=False
    )
    sd_domain.print_information()


# %%--- Comparison between suspension and quotient map on S^2---
"""" 
Simplicial approximation to suspension and quotient map on S^2

Degree 10
Simplicial approximation to suspension map of degree 10 on S^2
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/13644/27284.
Simplicial approximation to quotient map of degree 10 on S^2
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/5774/11544.

Degree 20
Simplicial approximation to suspension map of degree 20 on S^2
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/54492/108980.
Simplicial approximation to quotient map of degree 20 on S^2
| Spherical Delaunay             | Dimension/Vertices/Facets = 2/4981/9958.
"""
print("\n--- Comparison between suspension and quotient map on S^2---")


# Visualization
print("\nVisualize suspension and quotient map")

degree = 3
# Define sample
nb_points_sample, dim_ambient = 10000, 3
points_sample = random_sample_sphere(nb_points_sample, dim_ambient)
# Define suspension map
continuous_suspension_map = SuspensionMap(degree=degree).map
# Define quotient map
continuous_quotient_map = QuotientMapS2(degree=degree).map
for i, continuous_map in enumerate(
    [continuous_suspension_map, continuous_quotient_map]
):
    # Get images
    images_points_sample = np.array([continuous_map(v) for v in points_sample])
    # Create plot
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        points_sample[:, 0],
        points_sample[:, 1],
        points_sample[:, 2],
        c=(images_points_sample + 1) / 2,  # Normalize to [0,1] range
        s=50,
    )
    map_name = "Suspension map" if i == 0 else "Quotient map"
    plt.title(map_name)
    plt.show()


# Approximation
print("\nSimplicial approximation to suspension and quotient map on S^2\n")
# Parameters
dim_sphere = 2
nb_points_domain = 100
nb_subdivisions_codomain = 2
method = "centroid"
# Codomain
tr_codomain = TriangulationSphere(
    input_data="standard_simplex",
    dimension=dim_sphere,
    subdivide=nb_subdivisions_codomain,
    method_subdivision="centroid",
).to_triangulation()
for degree in [10, 20]:
    print("\nDegree", degree)
    # Define suspension map
    continuous_suspension_map = SuspensionMap(degree=degree).map
    # Define quotient map
    continuous_quotient_map = QuotientMapS2(degree=degree).map
    for i, continuous_map in enumerate(
        [continuous_suspension_map, continuous_quotient_map]
    ):
        map_name = "suspension map" if i == 0 else "quotient map"
        print(
            f"Simplicial approximation to {map_name} of degree {degree} on S^{dim_sphere}"
        )
        # Domain
        sd_domain = SphericalDelaunay(
            input_data="evenly_spaced",
            dim_sphere=dim_sphere,
            nb_points=nb_points_domain,
            verbose=False,
        )
        # Simplicial approximation
        simplicial_multimap, location_map = simplicial_approximation(
            sd_domain,
            tr_codomain,
            continuous_map,
            method_subdivision=method,
            verbose=False,
        )
        sd_domain.print_information()


# %%--- Running times weak star approximation ---
""" 
Degree 3 map on S^1, domain/codomain with 100/100 points... Time taken: 0.139664 seconds
Degree 3 map on S^2, domain/codomain with 100/100 points... Time taken: 1.566741 seconds
Degree 3 map on S^3, domain/codomain with 100/100 points... Time taken: 313.322794 seconds
"""
print("\n--- Running times weak star approximation ---\n")


degree = 3
nb_points_domain = 100
nb_points_codomain = 100
# for dim_sphere in [1, 2, 3]:
for dim_sphere in [1, 2]:
    print(
        f"Degree {degree} map on S^{dim_sphere}, domain/codomain with {nb_points_domain}/{nb_points_codomain} points",
        end="... ",
    )
    # Map to approximate
    continuous_map = SuspensionMap(degree=degree).map
    # Domain
    sd_domain = SphericalDelaunay(
        input_data="random",
        dim_sphere=dim_sphere,
        nb_points=nb_points_domain,
    )
    # Codomain
    tr_codomain = TriangulationSphere(
        input_data="random",
        dimension=dim_sphere,
        nb_points=nb_points_codomain,
    ).to_triangulation()
    # Approximation
    start = time.perf_counter()
    _, location_map = simplicial_approximation(
        sd_domain,
        tr_codomain,
        continuous_map,
        method_subdivision="centroid",
        verbose=False,
    )
    end = time.perf_counter()
    print(f"Time taken: {end - start:.6f} seconds")


# %%--- Simplicial approximation on S^4 ---
"""" 
| Spherical Delaunay             | Generate points... Duration 0:14. Build hull... Duration 0:00. Dimension/Vertices/Facets = 4/100/1628.
| Triangulation of sphere        | Dim/Vert/Facets/Simp = 4/12/60/422. Min dist 1.3e+00. Mesh ratio 6.2e-01.
| Locate in triangulation        | Vertex 100/100. Duration 0:00. Remaining 0:00.
| Check weak star condition      | Condition not satisfied for 94.0% of the vertices (94/100). Duration 0:00. 
| Delaunay refinement            | From scratch. centroid on 94 vertices. Adding 1628... Minimal distance 1.7e-01. Duration 0:00. 
| Locate in triangulation        | Vertex 1628/1628. Duration 0:00. Remaining 0:00.
| Check weak star condition      | Condition not satisfied for 37.442% of the vertices (647/1728). Duration 0:00. 
| Delaunay refinement            | From scratch. centroid on 647 vertices. Adding 41223... Minimal distance 2.1e-02. Duration 0:06. 
| Locate in triangulation        | Vertex 41223/41223. Duration 0:06. Remaining 0:00.
| Check weak star condition      | Condition not satisfied for 0.037% of the vertices (16/42951). Duration 0:01. 
| Delaunay refinement            | From scratch. centroid on 16 vertices. Adding 11542... Minimal distance 1.2e-02. Duration 0:08. 
| Locate in triangulation        | Vertex 11542/11542. Duration 0:02. Remaining 0:00.
| Check weak star condition      | The map satisfies the weak star condition. Duration 0:01.
| Spherical Delaunay             | Dimension/Vertices/Facets = 4/54493/1655280.
"""
print("\n--- Simplicial approximation on S^4 ---\n")

# Parameters
dim_sphere = 4
nb_points_domain = 100
# Map to approximate
degree = 2
continuous_map = SuspensionMap(degree=degree).map
# Domain
sd_domain = SphericalDelaunay(
    input_data="evenly_spaced",
    dim_sphere=dim_sphere,
    nb_points=nb_points_domain,
    verbose=True,
)
# Codomain
tr_codomain = TriangulationSphere(
    input_data="standard_simplex",
    dimension=dim_sphere,
    subdivide=1,
    verbose=True,
).to_triangulation()
# Simplicial approximation
_, _ = simplicial_approximation(
    sd_domain,
    tr_codomain,
    continuous_map,
    method_subdivision="centroid",
    verbose=True,
)
