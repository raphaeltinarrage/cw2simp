"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/spherical_delaunay.py

------------------------------------------------------------------------------------------------------------------------

Implementation of the SphericalDelaunay class, a wrapper to Qhull through scipy, including Delaunay refinements for five
kinds of Steiner points: barycentric, edgewise, centroid, circumcenter, incenter, and minicenter.

------------------------------------------------------------------------------------------------------------------------

To do:
    - Make "_get_thomson_points" faster.
    - In "_get_refinement_new_vertices", make cofacet finding faster.

------------------------------------------------------------------------------------------------------------------------

Constants:
    TOL_EQUAL_POINTS
    TOL_EQUAL_AREA
    TOL_SMALL_AREA
    QHULL_OPTIONS
    TOL_ORIGIN_IN_HULL

Classes:
    Sampling (StrEnum)
    Steiner (StrEnum)
    Check (StrEnum)
    SphericalDelaunay
        __init__
        close
        get_vertices
        get_edges
        print_information
        sanity_check
        subdivision
        _get_refinement_new_vertices

Functions:
    _get_vertices_standard_simplex
    _get_evenly_spaced_points
    _get_thomson_points

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import math
import itertools
import sys
import time
from typing import Optional
from enum import StrEnum
from collections import defaultdict

# Third-party imports.
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from networkx import Graph, connected_components

# Local imports.
from utils import (
    formatting_output,
    formatting_time_elapsed,
    random_sample_sphere,
)
from geometric_predicates import (
    get_minimal_distance,
    get_simplex_volume,
    get_simplex_circumsphere,
    get_simplex_insphere,
    get_simplex_minisphere,
)

# # Profiling
# from line_profiler import profile
# LINE_PROFILE = 1


""" Constants """

# Check points are distinct (in SphericalDelaunay.sanity_check and _get_refinement_new_vertices)
TOL_DISTINCT_POINTS = 1e-14
# Check areas are equal (in SphericalDelaunay.sanity_check)
TOL_EQUAL_AREA = 1e-6
# Check min area is not too small (in SphericalDelaunay.sanity_check)
TOL_SMALL_AREA = 1e-14
# Force triangulated output in Qhull (in SphericalDelaunay and _star_filling)
QHULL_OPTIONS = "Qt"
# Check origin belongs to convex hull (in _star_filling)
TOL_ORIGIN_IN_HULL = 1e-14


""" Classes """


class Sampling(StrEnum):
    """
    Enumeration of sampling methods for generating points on a sphere. Used in SphericalDelaunay.__init__.

    Attributes:
        STANDARD_SIMPLEX: Generate vertices of the standard simplex.
        RANDOM: Generate random points on the sphere.
        EVENLY_SPACED: Generate evenly distributed points on the sphere.
    """

    STANDARD_SIMPLEX = "standard_simplex"
    RANDOM = "random"
    EVENLY_SPACED = "evenly_spaced"


class Steiner(StrEnum):
    """
    Enumeration of Steiner points for Delaunay refinement. Used in SphericalDelaunay.subdivision.

    Attributes:
        CENTROID: Use the centroid of the facets.
        EDGEWISE: Use the midpoint of edges.
        BARYCENTRIC: Use the barycenter of the simplices.
        CIRCUMCENTER: Use the circumcenter of the facets.
        INCENTER: Use the incenter of the facets.
        MINICENTER: Use the center of minimal enclosing sphere of the facets.
    """

    CENTROID = "centroid"
    EDGEWISE = "edgewise"
    BARYCENTRIC = "barycentric"
    CIRCUMCENTER = "circumcenter"
    INCENTER = "incenter"
    MINICENTER = "minicenter"


class Check(StrEnum):
    """
    Enumeration of sanity checks for the convex hull. Used in SphericalDelaunay.__init__, SphericalDelaunay.subdivision
    and SphericalDelaunay.sanity_check.

    Attributes:
        ORIGIN: Check that the origin belongs to the hull.
        VERTICES: Verify all vertices are used in the hull.
        DISTANCE: Ensure no two points are too close.
        AREA: Ensure no facet has too small an area (slivers).
        ALL: Perform all available checks.
    """

    ORIGIN = "origin"
    VERTICES = "vertices"
    DISTANCE = "distance"
    AREA = "area"
    ALL = "all"


class SphericalDelaunay:
    """
    Simple wrapper around scipy.spatial.ConvexHull, which is itself a wrapper of Qhull, see
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.ConvexHull.html
    The class scipy.spatial.ConvexHull contains the attributes:
        points:      Coordinates of input points (no reordering).
        vertices:    Indices of points forming the vertices of the convex hull.
                     For 2-D convex hulls, the vertices are in counterclockwise order.
                     For other dimensions, they are in input order.
        simplices:   Indices of points forming the simplicial facets of the convex hull.
        neighbors:   Indices of neighbor facets for each facet.
        equations:   [normal, offset] forming the hyperplane equation of the facet.
        coplanar:    Indices of coplanar points and the corresponding indices of the nearest facets and nearest
        vertex indices.
        good:        Which facets are good.
    Some Qhull options are (from http://www.qhull.org/html/qh-optq.htm):
        Qt: triangulated output
        QJ: joggled input to avoid precision errors

    Attributes:
        hull (scipy.spatial.ConvexHull): The underlying Qhull convex hull object, with attributes as above.

    Methods:
        __init__: Initialize the SphericalDelaunay object with input data and parameters.
        add_points: Add points to the convex hull (incrementally or from scratch).
        close: Free resources associated with the convex hull (only if incremental convex hull).
        get_vertices: Extract unique vertices of the convex hull.
        get_edges: Extract unique edges of the convex hull.
        subdivision: Perform Delaunay refinement.
        print_information: Print details about the convex hull.
        sanity_check: Perform checks to ensure the convex hull is valid.
        _get_refinement_new_vertices: Compute new vertices for Delaunay refinement (Steiner points).

    Notes:
        Recommended checks: ("vertices", "distance") (fast and informative).
        For adding new points, rebuilding the hull from scratch (restart=True) is generally faster.
        Qhull options used: `"Qt"` (triangulated output).
    """

    # Specify the attributes via slots for clarity and memory efficiency (arguably not the most important here).
    # See discussion at https://stackoverflow.com/questions/472000/usage-of-slots and
    # https://python-history.blogspot.com/2010/06/inside-story-on-new-style-classes.html
    __slots__ = ("hull",)

    def __init__(
        self,
        input_data: (str | Sampling) | np.ndarray = Sampling.STANDARD_SIMPLEX,
        dim_sphere: Optional[int] = None,
        nb_points: Optional[int] = None,
        subdivide: Optional[int] = None,
        method_subdivision: str | Steiner = Steiner.CENTROID,
        incremental: bool = True,
        checks: tuple[str | Check, ...] = (Check.VERTICES, Check.ORIGIN),
        verbose: bool = False,
    ):
        """
        Creates the object from a specified "input_data":
            (1) If it is a string ("standard_simplex", "random", "evenly_spaced"), we first sample a specific set of
                points on the sphere, from which a spherical Delaunay triangulation is built. In this case, the argument
                "dimension" is required. For "random" and "evenly_spaced", the argument "nb_points" is required.
            (2) If it is a set of points (np.ndarray), the spherical Delaunay triangulation is directly built on it.

        Parameters:
            input_data (str or np.ndarray): Input data for triangulation. Can be:
                "standard_simplex": Vertices of the standard simplex.
                "random": Randomly sampled points on the sphere.
                "evenly_spaced": Evenly distributed points on the sphere.
                np.ndarray: Custom array of points.
            dim_sphere (int, optional): Dimension of the sphere.
            nb_points (int, optional): Number of points to generate (used for "random" or "evenly_spaced" input).
            subdivide (int, optional): Number of refinement iterations to perform.
            method_subdivision (str): Refinement method. Options are "centroid", "edgewise", "barycentric",
                "circumcenter", "incenter", and "minicenter". Default is "centroid".
            incremental (bool): Whether to define the convex hull as incremental (default is True). This option is
                required to perform addition of points in self.subdivision. If no more addition is required, one can
                free resources with self.close.
            checks (tuple): Sanity checks to perform. Options include "vertices", "distance", and "area".
            verbose (bool): Whether to print information about the constructed hull.

        Raises:
            ValueError: If "input_data" is of an unsupported type or if sanity checks fail.
        """
        # The "input_data" can be either (1) a string or (2) a np.ndarray.
        # We process them sequentially.

        # Initial comment
        if verbose:
            sys.stdout.write(formatting_output("Spherical Delaunay"))
            sys.stdout.flush()

        # Normalize the parameters.
        if isinstance(input_data, str):
            if not isinstance(input_data, Sampling):
                input_data = Sampling(input_data)
        if not isinstance(method_subdivision, Steiner):
            method_subdivision = Steiner(method_subdivision)
        if not all(isinstance(check, Check) for check in checks):
            checks = tuple(Check(check) for check in checks)

        # (1) Build the vertices (of standard simplex or evenly spaces), then go to next if statement.
        if isinstance(input_data, Sampling):
            if verbose:
                sys.stdout.write(f"Generate {nb_points} points. ")
                sys.stdout.flush()
                start_time = time.time()

            # Generate points
            if input_data == Sampling.RANDOM:
                input_data = random_sample_sphere(nb_points, dim_ambient=dim_sphere + 1)
            elif input_data == Sampling.STANDARD_SIMPLEX:
                input_data = _get_vertices_standard_simplex(dim_sphere)
            elif input_data == Sampling.EVENLY_SPACED:
                input_data = _get_evenly_spaced_points(dim_sphere, nb_points)

            if verbose:
                sys.stdout.write(f"Duration {formatting_time_elapsed(start_time)}. ")
                sys.stdout.flush()

        # (2) Define the spherical Delaunay triangulation from a set of points.
        if isinstance(input_data, np.ndarray):
            if verbose:
                sys.stdout.write(f"Build hull. ")
                sys.stdout.flush()
                start_time = time.time()

            # Create convex hull
            self.hull = ConvexHull(
                input_data, incremental=incremental, qhull_options=QHULL_OPTIONS
            )

            # Subdivide if asked
            if subdivide is not None:
                for i in range(subdivide):
                    self.subdivision(
                        bad_simplices=None,
                        method=method_subdivision,
                        restart=True,
                        checks=(Check.VERTICES,),
                        verbose=False,
                    )

            if verbose:
                sys.stdout.write(f"Duration {formatting_time_elapsed(start_time)}. ")
                sys.stdout.flush()

            # Sanity checks
            self.sanity_check(checks, verbose=False)

            # Last comment
            if verbose:
                msg = (
                    f"Dim/Verts/Facets = {self.hull.simplices.shape[1] - 1}/{self.hull.points.shape[0]}/"
                    f"{self.hull.simplices.shape[0]}.\n"
                )
                sys.stdout.write(msg)
                sys.stdout.flush()

        # Error if neither of the cases above (which amounts to checking the last case)
        else:
            raise ValueError(
                f"In SphericalDelaunay, not expected type: {type(input_data)}."
            )

    def close(self):
        """Close the convex hull to free resources."""
        self.hull.close()

    def get_vertices(self) -> list[int]:
        """
        Extracts the unique vertices of the convex hull, based on its facets.
        According to Qhull, the output should be the same as list(range(len(self.hull.point))).
        """
        vertices = list(range(len(self.hull.points)))
        return vertices

    def get_edges(self) -> list[list[int]]:
        """Extracts the unique edges of the convex hull, based on its facets."""
        edges = set()
        for simplex in self.hull.simplices:
            for edge in itertools.combinations(simplex, 2):  # No ordering needed
                edges.add(edge)
        # Convert to list of lists.
        edges = [list(edge) for edge in edges]
        return edges

    def get_neighbors(self, v: int) -> list[int]:
        """Extracts the unique neighbors of the vertex, based on its facets."""
        neighbors = set()
        for simplex in self.hull.simplices:
            if v in simplex:
                neighbors.update(simplex)
        neighbors.remove(v)
        return list(neighbors)

    def print_information(self):
        msg1 = formatting_output("Spherical Delaunay")
        msg2 = (
            f"Dim/Verts/Facets = {self.hull.simplices.shape[1] - 1}/{self.hull.points.shape[0]}"
            f"/{self.hull.simplices.shape[0]}.\n"
        )
        sys.stdout.write(msg1 + msg2)
        sys.stdout.flush()

    def sanity_check(
        self,
        checks: tuple[str | Check, ...] = (Check.VERTICES, Check.ORIGIN),
        verbose: bool = False,
    ):
        """
        Perform a series of checks to ensure the convex hull is valid.

        Parameters:
            checks (list, optional): Types of checks to perform. Options include:
                "origin": Check tht the origin belongs to the hull.
                "vertices": Verify all vertices are used in the hull.
                "distance": Ensure no two points are too close.
                "area": Ensure no facet has too small area (slivers).
                "all": Perform all available checks.
            verbose (bool, optional): If True, print checks outputs.

        Raises:
            ValueError: If any of the checks fail.
        """
        # Normalize the parameter.
        if not all(isinstance(check, Check) for check in checks):
            checks = tuple(Check(check) for check in checks)

        # See whether all checks must be performed.
        if verbose or (Check.ALL in checks):
            checks = (Check.ORIGIN, Check.VERTICES, Check.DISTANCE, Check.AREA)

        if Check.ORIGIN in checks:
            # Check that hull contains the origin (otherwise radial projection not well-defined in TriangulationSphere).
            origin = np.zeros(self.hull.points.shape[1])
            origin_in_hull = np.all(
                np.dot(self.hull.equations[:, :-1], origin) + self.hull.equations[:, -1]
                <= TOL_DISTINCT_POINTS
            )
            if not origin_in_hull:
                raise ValueError(
                    "In SphericalDelaunay.sanity_check, origin not in hull."
                )

        if Check.VERTICES in checks:
            # Check that all vertices are used
            # self.hull.points refer to all input points
            # self.hull.vertices refers to points that participate in the hull
            nb_points_unused = len(self.hull.points) - len(self.hull.vertices)
            if nb_points_unused > 0:
                raise ValueError(
                    f"In SphericalDelaunay.sanity_check, {len(self.hull.vertices)} vertices != {len(self.hull.points)} points."
                    # f"Vertices: {self.hull.vertices}. Points: {self.hull.points}."
                )

        if Check.DISTANCE in checks:
            # Define tolerance for distinct points
            tol = TOL_DISTINCT_POINTS
            # Compute minimal distance between points in the hull
            min_dist = get_minimal_distance(self.hull.points, spherical=True)
            # Check that it is not too small
            if math.isclose(min_dist, 0, abs_tol=tol):
                raise ValueError(
                    f"In SphericalDelaunay.sanity_check, very close points (geodesic distance={min_dist})."
                )

        if Check.AREA in checks:
            # See Delaunay slivers https://www.iue.tuwien.ac.at/phd/fleischmann/node55.html
            # Compute area of facets in the hull
            areas = [
                get_simplex_volume(self.hull.points[simplex])
                for simplex in self.hull.simplices
            ]
            # Check that the total area is consistent with Qhull computation
            total_area = sum(areas)
            if not math.isclose(total_area, self.hull.area, abs_tol=TOL_EQUAL_AREA):
                raise ValueError(
                    f"In SphericalDelaunay.sanity_check, area mismatch ({total_area} != {self.hull.area})."
                )
            # Check that minimal area is not too small
            min_area = min(areas)
            if math.isclose(min_area, 0, abs_tol=TOL_SMALL_AREA):
                raise ValueError(
                    f"In SphericalDelaunay.sanity_check, sliver simplex: area {min_area}."
                )

        if verbose:
            msg1 = formatting_output("Convex hull")
            msg2 = f"Hidden points/Min length/Min area = {nb_points_unused}/{min_dist:.1e}/{min_area:.1e}.\n"
            sys.stdout.write(msg1 + msg2)
            sys.stdout.flush()

    def subdivision(
        self,
        bad_simplices: Optional[np.ndarray] = None,
        method: str | Steiner = Steiner.CENTROID,
        restart: bool = True,
        checks: tuple[str | Check, ...] = (Check.VERTICES,),
        verbose: bool = False,
    ):
        """
        Apply a Delaunay refinement, that is, add new points to the hull, computed from the bad simplices. We first the
        cofacets of these simplices. To each of such facet, we add Steiner point(s), depending on the method chosen.
        If "bad_simplices" is None, all facets are considered bad, i.e., we apply a global subdivision.

        Note that this only works if the hull has been built with incremental=True. If "restart" is True, adds the
        Steiner points incrementally. Note that (from http://www.qhull.org/html/qh-code.htm#inc):
                "For many applications, it is better to rebuild the hull from scratch for each new point.
                This is especially true if the point set is small or if many points are added at a time.
                Calling qh_addpoint from your program may be slower than recomputing the convex hull with qh_qhull.
                This is especially true if the added points are not appended to the qh first_point array.
                In this case, Qhull must search a set to determine a point's ID. [R. Weber]"

        Main steps:
            (1) Get new vertices.
            (2) Add points to convex hull.
            (3) Sanity check.

        Parameters:
            bad_simplices (np.ndarray, optional): Simplices to refine.
            method (str, optional): Refinement method. Options are "centroid", "edgewise", "barycentric",
                "circumcenter", "incenter", and "minicenter".
            restart (bool, optional): If True, rebuilds the convex hull from scratch. Default is True.
            checks (list[str], optional): Sanity checks to perform after refinement. Options include "vertices",
                "distance", "area", and "all".
            verbose (bool, optional): If True, prints detailed progress information. Default is False.
        """
        if verbose:
            sys.stdout.write(formatting_output("Delaunay refinement"))
            sys.stdout.flush()
            start_time = time.time()

        # Normalize the parameters.
        if not isinstance(method, Steiner):
            method = Steiner(method)
        if not all(isinstance(check, Check) for check in checks):
            checks = tuple(Check(check) for check in checks)

        # (1) Get new vertices.
        # Comment.
        if verbose:
            nb_bad_splx_str = "all" if bad_simplices is None else len(bad_simplices)
            splx_str = (
                "facets"
                if (bad_simplices is None or self.hull.ndim == bad_simplices.shape[1])
                else f"{bad_simplices.shape[1]-1}-simplices"
            )
            # msg = f"Blame {nb_bad_splx_str} {splx_str}. Get vertices. "
            msg = f"Blame {nb_bad_splx_str} {splx_str}. "
            sys.stdout.write(msg)
            sys.stdout.flush()
        # Get vertices.
        new_vertices = SphericalDelaunay._get_refinement_new_vertices(
            self.hull,
            # bad_vertices=bad_vertices,
            # bad_facets=bad_facets,
            bad_simplices=bad_simplices,
            method=method,
            verbose=False,
        )
        # Comment.
        if verbose:
            # Print number of added vertices.
            msg_methods = {
                Steiner.CENTROID: "centroids",
                Steiner.EDGEWISE: "edge midpoints",
                Steiner.BARYCENTRIC: "barycenters",
                Steiner.CIRCUMCENTER: "circumcenters",
                Steiner.INCENTER: "incenters",
                Steiner.MINICENTER: "minicenters",
            }
            nb_vertices_to_add = len(new_vertices)
            msg_restart = "from scratch" if restart else "incrementally"
            msg_steiner_points = msg_methods[method]
            msg = f"Add {nb_vertices_to_add} {msg_steiner_points} {msg_restart}. "
            sys.stdout.write(msg)
            sys.stdout.flush()
            start_time = time.time()

        # (2) Add points to convex hull.
        self.hull.add_points(new_vertices, restart=restart)

        # (3) Sanity check.
        self.sanity_check(checks=checks, verbose=False)

        if verbose:
            elapsed_time = formatting_time_elapsed(start_time)
            min_dist = get_minimal_distance(self.hull.points, spherical=True)
            msg = f"Duration {elapsed_time}. Min dist {min_dist:.1e}.\n"
            sys.stdout.write(msg)
            sys.stdout.flush()

    @staticmethod
    def _get_refinement_new_vertices(
        hull: ConvexHull,
        bad_simplices: Optional[np.ndarray],
        method: Steiner,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Compute Steiner points for Delaunay refinements. Please see the docstring of SphericalDelaunay.subdivision for
        further explanations.

        Main steps:
            (1) Find bad facets.
            (2) Define new vertices.
                (2.1) Centroid.
                (2.2) Minicenter.
                (2.3) Circumcenter.
                (2.4) Incenter.
                (2.5) Edgewise.
                (2.6) Barycentric.
            (3) Discard copies of identical vertices (only for minicenter and circumcenter).

        Parameters:
            hull (ConvexHull): The convex hull object representing the current triangulation.
            bad_simplices (np.ndarray): Simplices refine.
            method (str): Refinement method: "centroid", "edgewise", "barycentric", "circumcenter", "incenter",
                or "minicenter".
            verbose (bool): If True, prints nuber of discarded points (for "circumcenter" and "minicenter" only).

        Returns:
            new_vertices (np.ndarray): The Steiner points to be added.
        """
        # (1) Find bad facets. This will be a list of indices.
        # (1.1) If all facets are to be refined.
        if bad_simplices is None:
            bad_facets = list(range(len(hull.simplices)))
        # (1.2) If the given simplices are facets.
        elif hull.ndim == bad_simplices.shape[1]:
            # Create a dictionary facet -> facet idx.
            facet_to_idx = {
                tuple(sorted(facet)): idx for idx, facet in enumerate(hull.simplices)
            }
            # Identify the facets.
            bad_facets = [facet_to_idx[tuple(sorted(facet))] for facet in bad_simplices]
        # (1.3) Otherwise, find all maximal cofaces of the simplices.
        else:
            # Build an inverted index: vertex -> set(facet_indices).
            facets_sorted = np.sort(hull.simplices, axis=1)
            vert_to_facets = defaultdict(set)
            for i, f in enumerate(facets_sorted):
                for v in f:
                    vert_to_facets[int(v)].add(i)
            # For each simplex, intersect the facet sets of its vertices.
            bad_facets_set = set()
            for splx in bad_simplices:
                sets = [vert_to_facets[int(v)] for v in splx]
                if not sets:
                    continue
                cofaces = set.intersection(*sets)
                bad_facets_set.update(cofaces)
            # Remove duplicates.
            bad_facets = sorted(bad_facets_set)
            # Sanity check: cannot be empty.
            if len(bad_facets) == 0:
                raise ValueError(
                    f"In SphericalDelaunay._get_refinement_new_vertices, found no corresponding facets."
                )

        # (2) Define new vertices.
        # (2.1) Centroid.
        if method == Steiner.CENTROID:
            new_vertices = [
                np.mean(hull.points[hull.simplices[idx]], 0) for idx in bad_facets
            ]
        # (2.2) Minicenter.
        elif method == Steiner.MINICENTER:
            new_vertices = [
                get_simplex_minisphere(
                    hull.points[hull.simplices[idx]], spherical=True
                )[0]
                for idx in bad_facets
            ]
        # (2.3) Circumcenter.
        elif method == Steiner.CIRCUMCENTER:
            new_vertices = [
                get_simplex_circumsphere(
                    hull.points[hull.simplices[idx]], spherical=True
                )[0]
                for idx in bad_facets
            ]
        # (2.4) Incenter.
        elif method == Steiner.INCENTER:
            new_vertices = [
                get_simplex_insphere(hull.points[hull.simplices[idx]], spherical=True)[
                    0
                ]
                for idx in bad_facets
            ]
        # (2.5) Edgewise.
        elif method == Steiner.EDGEWISE:
            # Find bad edges (simplices of dim 1).
            bad_edges = list(
                set(
                    itertools.chain.from_iterable(
                        [
                            [
                                tuple(sorted(face))
                                for face in itertools.combinations(
                                    hull.simplices[idx], 2
                                )
                            ]
                            for idx in bad_facets
                        ]
                    )
                )
            )
            new_vertices = [
                np.mean(hull.points[simplex, :], 0) for simplex in bad_edges
            ]
        # (2.6) Barycentric.
        elif method == Steiner.BARYCENTRIC:
            # Find bad simplices (any dim except 0).
            bad_simplices = [
                list(
                    set(
                        itertools.chain.from_iterable(
                            [
                                [
                                    tuple(sorted(face))
                                    for face in itertools.combinations(
                                        hull.simplices[idx], r
                                    )
                                ]
                                for idx in bad_facets
                            ]
                        )
                    )
                )
                for r in range(2, len(hull.simplices[0]) + 1)
            ]
            new_vertices = [
                np.mean(hull.points[simplex, :], 0)
                for simplex in itertools.chain.from_iterable(bad_simplices)
            ]
        else:
            raise ValueError(
                f"In _get_refinement_new_vertices, got unknown method: {method}."
            )

        # (3) Discard copies of identical vertices, with KDTree and networkx.
        # This can happen for minicenter and circumcenter.
        if method in [Steiner.MINICENTER, Steiner.CIRCUMCENTER]:
            old_nb_vertices = len(new_vertices)
            # Find neighbors with distance at most tol.
            groups: np.ndarray = cKDTree(new_vertices).query_ball_point(
                new_vertices, TOL_DISTINCT_POINTS
            )
            # Deduce pairs of points (x,y).
            pairs = itertools.chain.from_iterable(
                [[[i, j] for j in groups[i]] for i in range(len(new_vertices))]
            )
            # Build graph of tol-neighbors.
            graph_neighbors = Graph()
            graph_neighbors.add_edges_from(pairs)
            # Choose one representative per connected component (the first one that comes in the set "component").
            new_vertices = [
                new_vertices[next(iter(component))]
                for component in connected_components(graph_neighbors)
            ]
            new_nb_vertices = len(new_vertices)
            if verbose:
                print(
                    f"{old_nb_vertices - new_nb_vertices} out {old_nb_vertices} vertices have been discarded."
                )

        # Normalize the coordinates.
        # Note that with the methods "circumcenter", "incenter" and "minicenter", the points are already normalized.
        new_vertices = np.array(new_vertices)
        new_vertices /= np.linalg.norm(new_vertices, axis=1, keepdims=True)

        return new_vertices


""" Functions """


def _get_vertices_standard_simplex(dim_sphere: int) -> np.ndarray:
    """
    Computes the vertices of the standard d-simplex of R^(d+2) embedded in R^(d+1) (it has d+2 vertices).

    Main steps:
      (1) Create the canonical basis vectors in R^(d+2).
      (2) Center them by subtracting the centroid (which is (1,...,1)/(d+2)).
      (3) Compute an orthonormal basis for the (d+1)-dimensional hyperplane containing the centered vertices.
      (4) Project the centered vertices onto that hyperplane.
      (5) Normalize the projected vertices to lie on the unit sphere.

    Parameters:
        dim_sphere (int): Dimension of the sphere (d).

    Returns:
        vertices_normalized (np.ndarray): Array of shape (d+2, d+1) containing the vertices of the standard simplex.
    """
    n = dim_sphere + 2  # number of vertices and ambient dimension before projection

    # (1) Canonical basis vectors (each row is a vertex in R^n).
    vertices = np.eye(n)

    # (2) Center the vertices: subtract the centroid.
    centroid = np.ones(n) / n
    vertices_centered = vertices - centroid  # shape (n, n)

    # (3) The centered vertices lie in a hyperplane of dimension n-1.
    # Obtain an orthonormal basis for this hyperplane.
    # Use the first n-1 centered vertices (which are independent) to compute the basis.
    q, _ = np.linalg.qr(vertices_centered[:-1].T)  # Q has shape (n, n-1)

    # (4) Project each centered vertex onto the hyperplane.
    vertices_projected = vertices_centered.dot(q)  # shape (n, n-1)

    # (5) Normalize each projected vertex to have unit norm.
    norms = np.linalg.norm(vertices_projected, axis=1, keepdims=True)
    vertices_normalized = vertices_projected / norms

    return vertices_normalized


def _get_evenly_spaced_points(dim_sphere: int, nb_points: int) -> np.ndarray:
    """
    Returns a set of points on the unit sphere, trying to make them "evenly distributed". More precisely:
        On S^1, return equally distant points.
        On S^2, use the Fibonacci sphere algorithm. We follow the implementation of
            https://stackoverflow.com/questions/9600801/evenly-distributing-n-points-on-a-sphere
        On S^3 and higher, optimize the Coulomb potential. See https://web.maths.unsw.edu.au/~rsw/Sphere/index.html for
            further information regarding efficient spherical designs.
    """
    if dim_sphere == 1:
        angles = np.linspace(0, 2 * np.pi, nb_points + 1)[1:]
        points = np.array([(np.cos(t), np.sin(t)) for t in angles])

    if dim_sphere == 2:
        points = []
        phi = math.pi * (math.sqrt(5.0) - 1.0)  # golden angle in radians
        for i in range(nb_points):
            y = 1 - (i / float(nb_points - 1)) * 2  # y goes from 1 to -1
            radius = math.sqrt(1 - y * y)  # radius at y
            theta = phi * i  # golden angle increment
            x = math.cos(theta) * radius
            z = math.sin(theta) * radius
            points.append((x, y, z))
        points = np.array(points)

    if dim_sphere >= 3:
        points = _get_thomson_points(dim_sphere + 1, nb_points)

    return points


def _get_thomson_points(
    ambient_dim: int,
    nb_points: int,
    iterations: int = 200,
    lr: float = 0.05,
    dtype=np.float64,  # np.float32 is faster
    seed: int | None = None,
    tol: float | None = None,  # 1e-6 to early-stop
) -> np.ndarray:
    """
    Computes a set of points on the unit sphere by solving the Thomson problem. It works by minimizing the Coulomb
    potential (repulsive force between points), in an iterative optimization approach.
    See https://en.wikipedia.org/wiki/Thomson_problem for details.

    Parameters:
        ambient_dim (int): The dimension of the ambient space (sphere lies in R^(ambient_dim)).
        nb_points (int): The number of points to distribute on the sphere.
        iterations (int, optional): The number of optimization iterations. Default is 1000.
        lr (float, optional): The learning rate for the optimization. Default is 0.01.
        dtype: float 32 or 64
        seed: RNG seed
        tol: optional early-stop on mean ||grad|| (per-point)

    Returns:
        points (np.ndarray): A (nb_points, ambient_dim) array of points distributed on the unit sphere.
    """
    assert ambient_dim >= 2, "ambient_dim must be >= 2"
    assert nb_points >= 2, "nb_points must be >= 2"

    rng = np.random.default_rng(seed)
    x = rng.standard_normal((nb_points, ambient_dim), dtype=dtype)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    eps = np.finfo(dtype).eps
    for _ in range(iterations):
        # Pairwise diffs: (N, N, D).
        diff = x[:, None, :] - x[None, :, :]
        # Squared distances: (N, N).
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)
        # Avoid self-interaction.
        np.fill_diagonal(dist2, np.inf)
        # 1/r^3 with small numerical guard.
        inv_r3 = 1.0 / (dist2 * np.sqrt(dist2) + eps)  # (N, N)
        # Net force on each point: sum_j (diff_ij * 1/r^3_ij).
        forces = (diff * inv_r3[:, :, None]).sum(axis=1)  # (N, D)
        if tol is not None:
            if np.mean(np.linalg.norm(forces, axis=1)) < tol:
                # Project before returning.
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                return x
        # Gradient step + re-project to sphere
        x += lr * forces
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x
