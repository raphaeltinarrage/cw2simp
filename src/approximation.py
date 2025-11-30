"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/approximation.py

------------------------------------------------------------------------------------------------------------------------

Implementation of simplicial approximation via local or global subdivisions and weak star or planner condition. In
addition, the data class CellData serves to store the information needed to glue a new cell to a CW complex. Its main
fields are the methods "gluing_map" and "inverse_characteristic_map".

------------------------------------------------------------------------------------------------------------------------

To do:
    - Function "simplicial_multimap" in Lipschitz should return all possible multimaps, not only the closest point.
    - Implement a _get_closest_point in codomain.
    - Write proper docstring for "_check_planner_condition_and_lhom", "_solve_list_homomorphism_problem", and
        "_solve_list_homomorphism_problem_skeleton".
    - Rename "Lipschitz criterion" by "planner condition".
    - Implement a smart choice of vector field on the 1-skeleton of sphere (acyclic on facets) for subsequent staircase
        triangulation.
    - Make "_get_combinatorial_degree"/attained cells an independent function (in "select_random_simplicial_map" and
        "_get_locations").
    - Same for "_skeleton_from_facets" (in "_solve_list_homomorphism_problem_skeleton").

------------------------------------------------------------------------------------------------------------------------

Classes:
    Criterion (StrEnum)
    CellData (dataclass)

Functions:
    simplicial_approximation_to_cw
    approximate_and_glue_cell
    simplicial_approximation
    select_random_simplicial_map
    _get_locations
    _check_weak_star_condition
    _check_planner_condition_and_lhom
    _solve_list_homomorphism_problem
    _solve_list_homomorphism_problem_skeleton
    _is_simplicial_map

Functions being tested:
    _is_injective
    _is_2distance_injective
    _find_constrained_order

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import sys
import random
import time
from collections import Counter, defaultdict
from enum import StrEnum
from dataclasses import dataclass
from types import MethodType
from typing import Callable, Any, Optional
import inspect
import itertools

# Third-party library imports.
import numpy as np
from scipy.spatial.distance import pdist, squareform
from ortools.sat.python import cp_model

# Local module imports.
from triangulations import (
    TriangulationSphere,
    TriangulationBall,
    TriangulationCW,
    Triangulation,
)
from spherical_delaunay import SphericalDelaunay, Sampling, Steiner
from homology import gap_homology_groups, gap_is_manifold
from simplifications import simplification
from utils import formatting_output, formatting_time_elapsed, formatting_time_counter

# # Profiling
# from line_profiler import profile
# LINE_PROFILE = 1

""" Classes """


class Criterion(StrEnum):
    """
    Enumeration of criteria for simplicial approximation. Used in simplicial_approximation and
    approximate_and_glue_cell.

    Attributes:
        WEAK_STAR (str): Seeks a weak simplicial approximation (weak star criterion).
        LHOM (str): Seeks a homotopy equivalent simplicial map through the list homomorphism problem.
    """

    WEAK_STAR = "weak_star"
    LHOM = "lhom"


@dataclass
class CellData:
    """
    A data class to store the information relative to a cell in a CW complex. We suppose that the underlying space M is
    embedded in a Euclidean space R^n. The cell is an open subset "e" of M, homeomorphic to a Euclidean ball B^d. The
    continuous map from B^d to "e" is called its characteristic map. It can be extended on the boundary of B^d, which
    is the sphere S^(d-1). Its restriction to the boundary, a map from S^(d-1) to M, is called the gluing map. In
    addition to this information, we encode the "domain" of the cell, which is a map that returns True if a point of R^n
    belongs to "e", as well as a potential "invariant" for the cell, used to recognize the cell among the other ones.
    After initialization, the gluing map and inverse characteristic map are binding to the class.

    Since this class is meant to be sent to the function "approximate_and_glue_cell" of the module "approximation", it
    also gathers parameters for simplicial approximation, such as the approximation method, the sampling method for the
    sphere, the subdivision method, and whether to apply simplifications or not.

    Last, three boolean parameters control the printed outputs, in the console, of the approximation process.

    Attributes:
        (1) Topological data for the cell.
            dimension (int): The dimension d of the cell.
            domain (Callable): A function that takes a point in R^n and returns a bool.
            gluing_map (Callable, optional): A function from unit sphere of R^d to R^n. Used in
                TriangulationCW.point_location. Must be specified if positive dimension.
            inverse_characteristic_map (Callable, optional): A function from R^n to the unit ball of R^d. Used in
                TriangulationCW.point_location. Must be specified if positive dimension.
            name (str, optional): An optional attribute to name the cell.
            invariant (Any, optional): An optional attribute that can hold any object.

        (2) Parameters for simplicial approximation.
            method_approximation (str, optional): Type of algorithm used for simplicial approximation.
            nb_points_sphere (int, optional): Initial number of points samples on the sphere.
            method_sample_sphere (str, optional): Method for drawing the initial sample.
            method_subdivision (str, optional): Type of Steiner points used in Delaunay refinements.
            delaunay_simplification (bool, optional): Whether to apply Delaunay simplifications.

        (3) Parameters for printing comments.
            verbose_gluing (bool, optional): Whether to print information about the several triangulations built.
            verbose_approximation (bool, optional): Whether to print the progress of simplicial approximation.
            verbose_homology (bool, optional): Whether to compute the homology groups with GAP and print.
    """

    # (1) Topological data for the cell.
    dimension: int
    domain: Callable[["CellData", Any], bool] | Callable[[Any], bool]
    gluing_map: Optional[
        Callable[["CellData", np.ndarray], Any] | Callable[[np.ndarray], Any]
    ] = None
    inverse_characteristic_map: Optional[
        Callable[["CellData", Any], np.ndarray] | Callable[[Any], np.ndarray]
    ] = None
    name: str = "No name"
    invariant: Optional[Any] = None

    # (2) Parameters for simplicial approximation.
    method_approximation: str | Criterion = Criterion.WEAK_STAR
    lipschitz_constant_gluing_map: Optional[float] = None
    lipschitz_constant_inverse_characteristic_map: Optional[float] = None
    nb_points_sphere: int = 10
    method_sample_sphere: str | Sampling = Sampling.EVENLY_SPACED
    method_subdivision: str | Steiner = Steiner.CENTROID
    delaunay_simplification: bool = False

    # (3) Parameters for printing comments.
    verbose_gluing: bool = False
    verbose_approximation: bool = False
    verbose_homology: bool = False

    # Bind the external functions to the instance so it becomes a method.
    # We identify if the method has to be wrapped if its first parameter is "self" or "cell".
    def __post_init__(self):
        self.domain = MethodType(self.domain, self)
        if self.gluing_map is not None:
            first_arg_name = next(iter(inspect.signature(self.gluing_map).parameters))
            if first_arg_name in ["self", "cell"]:
                self.gluing_map = MethodType(self.gluing_map, self)
        if self.inverse_characteristic_map is not None:
            first_arg_name = next(
                iter(inspect.signature(self.inverse_characteristic_map).parameters)
            )
            if first_arg_name in ["self", "cell"]:
                self.inverse_characteristic_map = MethodType(
                    self.inverse_characteristic_map, self
                )


""" Functions """


def simplicial_approximation_to_cw(cells=list[CellData]) -> TriangulationCW:
    """
    Construct a CW-complex triangulation by iteratively gluing cells using simplicial approximation. This function
    takes a list of CellData objects, each representing a cell in a CW complex, and glues them sequentially to form a
    CW-complex triangulation. The gluing process uses simplicial approximation to ensure compatibility between the
    cells and the base triangulation.

    Parameters:
        cells (list[CellData]): A list of CellData objects representing the cells to be glued.

    Returns:
        tr_cw (TriangulationCW): The resulting CW-complex triangulation after all cells have been glued.
    """
    tr_cw = None
    for cell in cells:
        tr_cw = approximate_and_glue_cell(cell, tr_cw)
    return tr_cw


def approximate_and_glue_cell(
    cell: CellData,
    tr_base: Optional[TriangulationCW] = None,
) -> TriangulationCW:
    """
    Glues a cell to a base triangulation.

    Parameters:
        cell (CellData): The cell to be glued.
        tr_base (TriangulationCW, optional): The base triangulation to glue the cell onto. If not provided, a new
            triangulation will be created.

    Returns:
        tr_cw (TriangulationCW): The resulting CW-complex triangulation after gluing the cell.
    """
    # Normalize the argument.
    method_approximation = cell.method_approximation
    if not isinstance(method_approximation, Criterion):
        method_approximation = Criterion(method_approximation)
    # Initial comment.
    if cell.verbose_gluing:
        glue_str = "Glue" if cell.dimension > 0 else "Init"
        msg = f" ---- {glue_str} cell of dimension {cell.dimension} ---- "
        print(msg)

    # If the cell has dimension 0, initialize the triangulation as a point.
    if cell.dimension == 0:
        tr_cw = TriangulationCW(cell_data=cell, verbose=cell.verbose_gluing)

    # If the cell has dimension 1, glue its ends directly onto the base point.
    elif cell.dimension == 1:
        # Define simplicial map.
        simplicial_gluing_map = [0, 0]
        # Build sphere and ball.
        tr_sphere = TriangulationSphere(
            dimension=cell.dimension - 1, verbose=cell.verbose_approximation
        )
        tr_ball = TriangulationBall(tr_sphere, verbose=cell.verbose_approximation)
        # Glue cell.
        tr_cw = TriangulationCW(
            cell_data=cell,
            tr_ball=tr_ball,
            tr_base=tr_base,
            simplicial_gluing_map=simplicial_gluing_map,
            verbose=cell.verbose_gluing,
        )

    # If the cell has dimension at least 2, compute a simplicial approximation and glue it on the base.
    else:
        # Simplicial approximation.
        sd = SphericalDelaunay(
            input_data=cell.method_sample_sphere,
            dim_sphere=cell.dimension - 1,
            nb_points=cell.nb_points_sphere,
            checks=("all",),
            verbose=cell.verbose_approximation,
        )
        simplicial_multimap, locations = simplicial_approximation(
            sd_domain=sd,
            tr_codomain=tr_base,
            continuous_map=cell.gluing_map,
            lipschitz_constant=cell.lipschitz_constant_gluing_map,
            method_approximation=method_approximation,
            method_subdivision=cell.method_subdivision,
            verbose=cell.verbose_approximation,
        )
        # Delaunay simplification.
        if cell.delaunay_simplification:
            sd, simplicial_multimap = simplification(
                sd_domain=sd,
                tr_codomain=tr_base,
                simplicial_multimap=simplicial_multimap,
                locations=locations,
                continuous_map=cell.gluing_map,
                lipschitz_constant=cell.lipschitz_constant_gluing_map,
                return_first_found_multimap=False,
                verbose=cell.verbose_approximation,
            )
        # Define simplicial map.
        simplicial_gluing_map = select_random_simplicial_map(
            simplices_domain=sd.hull.simplices,
            tr_codomain=tr_base,
            simplicial_multimap=simplicial_multimap,
            verbose=cell.verbose_approximation,
        )
        # --- Functions being tested -----------------------------------------------------------------------------------
        # # Combinatorial properties of the simplicial map.
        # _is_injective(
        #     facets_domain=sd.hull.simplices, simplicial_map=simplicial_gluing_map
        # )
        # _is_2distance_injective(
        #     facets_domain=sd.hull.simplices, simplicial_map=simplicial_gluing_map
        # )
        # _find_constrained_order(
        #     facets_domain=sd.hull.simplices, simplicial_map=simplicial_gluing_map
        # )
        # --------------------------------------------------------------------------------------------------------------
        # Build ball.
        tr_sphere = TriangulationSphere(
            input_data=sd, verbose=cell.verbose_approximation
        )
        tr_ball = TriangulationBall(tr_sphere, verbose=cell.verbose_approximation)
        # Glue cell
        tr_cw = TriangulationCW(
            cell_data=cell,
            tr_ball=tr_ball,
            tr_base=tr_base,
            simplicial_gluing_map=simplicial_gluing_map,
            verbose=cell.verbose_gluing,
        )

    # Compute homology if required.
    if cell.verbose_homology:
        # facets = get_facets_simplex_tree(tr_cw.st, pure=False)
        _ = gap_homology_groups(tr_cw.facets, verbose=True)
        _ = gap_is_manifold(tr_cw.facets, verbose=True)
    return tr_cw


# @profile
def simplicial_approximation(
    sd_domain: SphericalDelaunay,
    tr_codomain: (
        TriangulationSphere | TriangulationBall | TriangulationCW | Triangulation
    ),
    continuous_map: Callable[[np.ndarray], np.ndarray],
    lipschitz_constant: Optional[float] = None,
    method_approximation: Criterion = Criterion.WEAK_STAR,
    method_subdivision: str = "centroid",
    local_subdivision: bool = True,
    restart: bool = True,
    verbose: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """
    Performs a simplicial approximation to a continuous map from a sphere to a triangulation. The algorithm iteratively
    refines the domain until the criterion "method_approximation" is satisfied:
        If Criterion.WEAK_STAR, it uses the function _check_weak_star_condition.
        If Criterion.LIPSCHITZ, it uses the function _check_planner_condition_and_lhom. In this case, the optional
            argument cell_data is required.

    Main steps:
        (1) Compute location of the initial vertices.
        (2) Check the criterion on the initial domain.
            (2.1) If weak star condition.
            (2.2) If Lipschitz criterion.
        (3) Subdivide until the map satisfies the criterion.
            (3.1) Subdivide the domain.
            (3.2) Compute location of the new vertices.
            (3.3) Check the criterion on the new domain.

    Parameters:
        sd_domain (SphericalDelaunay): The domain triangulation.
        tr_codomain (TriangulationSphere | TriangulationBall | TriangulationCW): The codomain triangulation.
        continuous_map (Callable[[np.ndarray], np.ndarray]): The continuous map to approximate.
        lipschitz_constant (float, optional): A Lipschitz constant for the map. Only required for Criterion.LIPSCHITZ.
        # injectivity_radius (float, optional): Injectivity radius of codomain. Only required for Criterion.LIPSCHITZ.
        method_approximation (Criterion, optional): The approximation method. Defaults to Criterion.WEAK_STAR.
        method_subdivision (str, optional): The subdivision method. Defaults to "centroid".
        local_subdivision (bool, optional): Whether to perform local subdivision. Defaults to True.
        restart (bool, optional): Whether to restart the triangulation after subdivision. Defaults to True.
        verbose (bool, optional): Whether to print progress information. Defaults to False.

    Returns:
        simplicial_multimap (dict[int, list[int]]): A dictionary mapping domain vertices to codomain vertices.
        location_map (list[list[int]]): A list of simplices in the codomain corresponding to domain vertices.
    """

    def _check_criterion(facet_to_admissible_vertices):
        # (1) Weak star condition.
        if method_approximation is Criterion.WEAK_STAR:
            satisfy_criterion, simplicial_multimap, bad_simplices = (
                _check_weak_star_condition(
                    domain_edges=sd_domain.get_edges(),
                    locations=locations,
                    verbose=verbose,
                )
            )
        # (2) Lipschitz criterion.
        elif method_approximation is Criterion.LHOM:
            (
                satisfy_criterion,
                simplicial_map,
                bad_simplices,
                facet_to_admissible_vertices,
            ) = _check_planner_condition_and_lhom(
                domain_vertices=sd_domain.hull.points,
                domain_facets=sd_domain.hull.simplices,
                tr_codomain=tr_codomain,
                locations=locations,
                lipschitz_constant=lipschitz_constant,
                facet_to_admissible_vertices=facet_to_admissible_vertices,
                verbose=verbose,
            )
            simplicial_multimap = (
                [[v] for v in simplicial_map] if simplicial_map is not None else None
            )
        else:
            raise ValueError(f"Unknown approximation method: {method_approximation}.")
        return (
            satisfy_criterion,
            simplicial_multimap,
            bad_simplices,
            facet_to_admissible_vertices,
        )

    # (1) Compute location of the initial vertices.
    locations = _get_locations(
        sd_domain=sd_domain,
        tr_codomain=tr_codomain,
        continuous_map=continuous_map,
        verbose=verbose,
    )

    # (2) Check the criterion on the initial domain.
    facet_to_admissible_vertices = None
    (
        satisfy_criterion,
        simplicial_multimap,
        bad_simplices,
        facet_to_admissible_vertices,
    ) = _check_criterion(facet_to_admissible_vertices)

    # (3) Subdivide until the map satisfies the criterion.
    while not satisfy_criterion:
        # (3.1) Subdivide the domain.
        if not local_subdivision:
            bad_simplices = None
        sd_domain.subdivision(
            bad_simplices=bad_simplices,
            method=method_subdivision,
            restart=restart,
            checks=("vertices", "area"),
            verbose=verbose,
        )
        # (3.2) Compute location of the new vertices.
        # Note that the new vertices are found are the end of sd_domain.hull.points.
        locations = _get_locations(
            sd_domain=sd_domain,
            tr_codomain=tr_codomain,
            continuous_map=continuous_map,
            locations=locations,
            verbose=verbose,
        )
        # (3.3) Check the criterion on the new domain.
        (
            satisfy_criterion,
            simplicial_multimap,
            bad_simplices,
            facet_to_admissible_vertices,
        ) = _check_criterion(facet_to_admissible_vertices)

    return simplicial_multimap, locations


def select_random_simplicial_map(
    simplices_domain: list[list[int]],
    tr_codomain: "Triangulation",
    simplicial_multimap: list[list[int]],
    verbose: bool = False,
) -> list[int]:
    """
    Selects a random simplicial map from a given simplicial multimap.

    A simplicial map is a function that maps vertices of the domain to vertices of the codomain
    such that the image of every simplex in the domain is a simplex in the codomain. This function
    randomly selects one such map from the provided simplicial multimap and verifies its validity.

    Parameters:
        simplices_domain (list[list[int]]): List of simplices (facets) in the domain.
        st_codomain ("SimplexTree"): Simplex tree representing the codomain.
        simplicial_multimap (list[list[int]]): Multimap of domain vertices to possible codomain vertices.
        verbose (bool, optional): If True, prints progress and duration information. Defaults to False.

    Returns:
        list[int]: A dictionary representing the selected simplicial map.

    Raises:
        ValueError: If the selected map is not simplicial.
    """
    if verbose:
        sys.stdout.write(formatting_output("Random simplicial map"))
        sys.stdout.flush()
        start_time = time.time()
    # Get a random map from the multimap.
    simplicial_map = [
        int(random.choice(admissible_vtx)) for admissible_vtx in simplicial_multimap
    ]
    # Sanity check: the map must be simplicial (since it has been obtained from a simplicial multimap).
    if not _is_simplicial_map(
        simplices_domain, tr_codomain.st, simplicial_map, verbose=verbose
    ):
        raise ValueError(
            "In select_random_simplicial_map, the map obtained is not simplicial."
        )
    else:
        if verbose:

            def _get_combinatorial_degree(domain_facets, tr_codomain, simplicial_map):
                counts = Counter(
                    tuple(sorted(set(simplicial_map[v] for v in splx)))
                    for splx in domain_facets
                )
                nb_codomain_facets = len(tr_codomain.facets)
                # Delete non-maximal simplices.
                for splx in [
                    splx
                    for splx in counts.keys()
                    if list(splx) not in tr_codomain.facets
                ]:
                    del counts[splx]
                comb_degree = min(counts.values()) if counts else 0
                return counts, comb_degree, nb_codomain_facets

            # Take the first cell of lower dimension.
            dim_domain = len(simplices_domain[0]) - 1
            tr_codomain_lower_dim = tr_codomain
            while tr_codomain_lower_dim.st.dimension() > dim_domain:
                tr_codomain_lower_dim = tr_codomain_lower_dim.tr_base
            # Compute combinatorial degree.
            counts, comb_degree, nb_codomain_facets = _get_combinatorial_degree(
                simplices_domain, tr_codomain_lower_dim, simplicial_map
            )
            # Compute
            # Print.
            sys.stdout.write(
                f"\033[35mAttains {len(counts)}/{nb_codomain_facets} facets\033[0m of cell "
                f"#{tr_codomain_lower_dim.cell_idx}, with at least {comb_degree} preimages. "
            )
            sys.stdout.write(f"Duration {formatting_time_elapsed(start_time)}. \n")
            sys.stdout.flush()
        return simplicial_map


def _get_locations(
    sd_domain: SphericalDelaunay,
    tr_codomain: TriangulationSphere | TriangulationBall | TriangulationCW,
    continuous_map: Callable[[np.ndarray], np.ndarray],
    locations: Optional[list["Location"]] = None,
    verbose: bool = False,
) -> list[list[int]]:
    """
    Computes or updates the locations of domain vertices (mapping from domain vertices to codomain simplices). If a
    "locations" is provided, it updates it with the new vertices; otherwise, it builds the mapping from scratch.

    Parameters:
        sd_domain (SphericalDelaunay): The domain triangulation.
        tr_codomain (TriangulationSphere | TriangulationBall | TriangulationCW): The codomain triangulation.
        continuous_map (Callable[[np.ndarray], np.ndarray]): The continuous map to apply to the domain vertices.
        locations (list[Locations], optional): Already computed location of vertices. If provided, it will be updated.
        verbose (bool, optional): If True, prints progress and timing information. Defaults to False.

    Returns:
        list[list[int]]: A list where each entry corresponds to a domain vertex and contains the simplex in the codomain
            that contains the mapped vertex.
    """
    # Initialize the list if not given as an argument
    if locations is None:
        locations = list()
    # Initial comment
    if verbose:
        nb_vertices = len(sd_domain.hull.points) - len(locations)
        msg1 = formatting_output("Locate in triangulation")
        sys.stdout.write(msg1)
        sys.stdout.flush()
        start_time = time.time()
    # Locate
    for i, point in enumerate(sd_domain.hull.points[len(locations) : :]):
        locations.append(tr_codomain.point_location(continuous_map(point)))
        # Comment
        if verbose:
            # Print elapsed time
            elapsed_time, expected_time = formatting_time_counter(
                start_time, nb_vertices, i
            )
            msg2 = f"Vertex {i+1}/{nb_vertices}. Duration {elapsed_time}. "
            msg3 = f"Remaining {expected_time}. "
            sys.stdout.write("\r\033[K" + msg1 + msg2 + msg3)
    # Final comment
    if verbose:
        sys.stdout.write("\r\033[K" + msg1 + msg2)
        # Count attained facets.
        # Take the correct cell.
        if isinstance(tr_codomain, TriangulationCW):
            dim_domain = sd_domain.hull.simplices.shape[1] - 1
            tr_codomain_lower_dim = tr_codomain
            while tr_codomain_lower_dim.st.dimension() > dim_domain:
                tr_codomain_lower_dim = tr_codomain_lower_dim.tr_base
            msg_cell = f" of cell #{tr_codomain_lower_dim.cell_idx}"
        else:
            tr_codomain_lower_dim = tr_codomain
            msg_cell = ""
        # Count
        codomain_facet_count = defaultdict(int)
        for loc in locations:
            cofaces = tr_codomain_lower_dim.st.get_cofaces(loc.simplex, 0)
            if len(cofaces) == 0:
                codomain_facet_count[tuple(sorted(loc.simplex))] += 1
            else:
                for coface, _ in cofaces:
                    codomain_facet_count[tuple(sorted(coface))] += 1
        max_value = tr_codomain.st.dimension() + 1
        codomain_facet_count = [
            codomain_facet_count[tuple(sorted(facet))]
            for facet in tr_codomain_lower_dim.facets
        ]
        count = Counter(codomain_facet_count)
        count_above_max_value = sum(v for k, v in count.items() if k >= max_value)
        count_below_max_value = sum(v for k, v in count.items() if k < max_value)
        msg_report = f"<{max_value}:{count_below_max_value}, >={max_value}:{count_above_max_value}"
        sys.stdout.write(f"Count of vertices per facet{msg_cell}: {msg_report}.")
        sys.stdout.write("\n")
        sys.stdout.flush()
    return locations


def _check_weak_star_condition(
    domain_edges: list[list[int]],
    locations: list["Location"],
    verbose: bool = False,
) -> tuple[bool, list[list[int]], np.ndarray]:
    """
    Checks whether the map satisfies the weak star condition. This condition ensures that for each vertex in the domain,
    there exists a corresponding vertex in the codomain such that the image of the neighbors of the domain vertex
    (itself included) lies within the star of the codomain vertex. Then:
        If it does, returns a (randomly chosen) weak simplicial approximation.
        If not, returns the vertices on which f does not satisfy the weak star condition.

    Main steps:
        (1) Get the image of stars of vertices.
        (2) Get simplicial_multimap, i.e., vertices in codomain that contain the star.
        (3) Determine vertices in the domain that fail to satisfy the condition (bad vertices).

    Parameters:
        domain_edges (list[list[int]]): List of edges in the domain, represented as pairs of vertex indices.
        locations (list["Location"]): Mapping of domain vertices to simplices in the codomain.
        verbose (bool, optional): If True, prints the result. Defaults to False.

    Returns:
        satisfy_weak_star_condition (bool): True if the weak star condition is satisfied, False otherwise.
        simplicial_multimap (list[list[int]]): List mapping domain vertices to admissible codomain vertices.
        bad_vertices (list[int]): List of domain vertices that fail the condition.
    """
    domain_vertices_idx = range(len(locations))
    # Initial comment
    if verbose:
        # sys.stdout.write(formatting_output("Check weak star condition"))
        sys.stdout.write(formatting_output("Check star condition"))
        sys.stdout.flush()
        start_time = time.time()

    # (1) Get the image of stars of vertices.
    image_stars = [[locations[v].simplex] for v in domain_vertices_idx]
    for edge in domain_edges:
        image_stars[edge[0]].append(locations[edge[1]].simplex)
        image_stars[edge[1]].append(locations[edge[0]].simplex)

    # (2) Get simplicial_multimap, i.e., vertices in codomain that contain the star.
    # To check whether the image of a (domain) vertex u lies in the (open) star of a (codomain) vertex w,
    # it is enough to check whether w belong to location_map[u]. Indeed, the location map precisely encodes the
    # minimal simplex to which the image belongs.
    simplicial_multimap = [list() for _ in domain_vertices_idx]
    for v in domain_vertices_idx:
        for w in locations[v].simplex:
            if all([w in simplex for simplex in image_stars[v]]):
                simplicial_multimap[v].append(w)

    # (3) Determine vertices in the domain that fail to satisfy the condition (bad vertices).
    bad_vertices = [v for v in domain_vertices_idx if simplicial_multimap[v] == []]
    bad_vertices = np.array(bad_vertices).reshape(-1, 1)
    satisfy_weak_star_condition = len(bad_vertices) == 0

    # Print comments.
    if verbose:
        # If the map satisfies the weak star condition.
        if satisfy_weak_star_condition:
            sys.stdout.write(
                f"\033[35mCondition satisfied.\033[0m Duration {formatting_time_elapsed(start_time)}.\n"
            )
            sys.stdout.flush()

        # If the map does not satisfy the weak star condition.
        else:
            val = round(100 * len(bad_vertices) / len(simplicial_multimap), 3)
            sys.stdout.write(
                f"\033[91mCondition not satisfied for {val}%\033[0m of the vertices ({len(bad_vertices)}/{len(
                    domain_vertices_idx)}). Duration {formatting_time_elapsed(start_time)}. \n"
            )
            sys.stdout.flush()

    return satisfy_weak_star_condition, simplicial_multimap, bad_vertices


def _check_planner_condition_and_lhom(
    domain_vertices: np.ndarray,
    domain_facets: np.ndarray,
    tr_codomain: TriangulationCW,
    locations: list["Location"],
    lipschitz_constant: float,
    verbose: bool = False,
    facet_to_admissible_vertices: Optional[
        dict[tuple[int, ...], tuple[bool, list[tuple[int]]]]
    ] = None,
) -> tuple[
    bool,
    list[int],
    Optional[np.ndarray],
    Optional[dict[tuple[int, ...], tuple[bool, list[tuple[int]]]]],
]:
    """
    ...
    """
    # Initial comment.
    if verbose:
        msg1 = formatting_output("Check planner condition")
        sys.stdout.write(msg1)
        sys.stdout.flush()
        start_time = time.time()

    # Initialize variables.
    satisfy_vertices, feasible = False, False
    bad_simplices = []
    simplicial_multimap = [] * len(domain_vertices)
    vertex_to_admissible_vertices = [None] * len(domain_vertices)
    if facet_to_admissible_vertices is None:
        facet_to_admissible_vertices = dict()

    # (1) Check Lipschitz criterion on the facets.
    nb_facets = len(domain_facets)
    for facet_idx, facet in enumerate(domain_facets):
        facet = np.sort(facet)
        facet_tup = tuple(facet)
        if facet_tup in facet_to_admissible_vertices:
            satisfy, admissible_vertices = facet_to_admissible_vertices[facet_tup]
        else:
            # Compute pairwise geodesic distances (on the sphere).
            facet_verts = domain_vertices[facet]
            facet_lengths = squareform(pdist(facet_verts, metric="euclidean"))
            facet_lengths = 2 * np.arcsin(np.clip(facet_lengths / 2, 0.0, 1.0))
            # Check criterion on the triangulation.
            facet_locs = [locations[v] for v in facet]
            satisfy, admissible_vertices = tr_codomain.equiconnecting_map_domain(
                locations=facet_locs,
                pairwise_distances=facet_lengths,
                lipschitz_constant=lipschitz_constant,
            )
            if admissible_vertices is None:
                admissible_vertices = [[]] * len(facet)
            facet_to_admissible_vertices[facet_tup] = (satisfy, admissible_vertices)
        # Update the list of bad facets.
        if not satisfy:
            bad_simplices.append(facet_idx)
        # Update the admissible vertices.
        for vtx, vtx_adm in zip(facet, admissible_vertices):
            vtx_adm = set(vtx_adm)
            if vertex_to_admissible_vertices[vtx] is None:
                vertex_to_admissible_vertices[vtx] = vtx_adm.copy()
            else:
                vertex_to_admissible_vertices[vtx].intersection_update(vtx_adm)
        # Comment.
        if verbose:
            elapsed_time, expected_time = formatting_time_counter(
                start_time, nb_facets, facet_idx
            )
            msg2 = f"Facet {facet_idx+1}/{nb_facets}... Duration {elapsed_time}. "
            msg3 = f"Remaining {expected_time}. "
            sys.stdout.write("\r\033[K" + msg1 + msg2 + msg3)
    # Last comment.
    if verbose:
        sys.stdout.write("\r\033[K" + msg1 + msg2)
        sys.stdout.flush()
    # Check criterion on facets.
    satisfy_facets = bad_simplices == []

    # (2) Deduce bad vertices.
    if satisfy_facets:
        vertex_to_admissible_vertices = [
            list(adm) for adm in vertex_to_admissible_vertices
        ]
        bad_simplices = [
            idx for idx, adm in enumerate(vertex_to_admissible_vertices) if adm == []
        ]
        satisfy_vertices = bad_simplices == []
    else:
        bad_simplices = [domain_facets[idx] for idx in bad_simplices]
        # bad_simplices = np.array(bad_simplices).reshape(-1, 1)
        bad_simplices = np.array(bad_simplices)
        # If vertices, make it 2d.
        if len(bad_simplices[0]) == 1:
            bad_simplices = bad_simplices.reshape(-1, 1)
        satisfy_vertices = False

    # Print comments.
    if verbose:
        # If the map satisfies the planner condition.
        if satisfy_vertices:
            sys.stdout.write(f"\033[35mCondition satisfied.\033[0m")
        elif satisfy_facets:
            val_verts = round(100 * len(bad_simplices) / len(domain_vertices), 3)
            sys.stdout.write(
                f"\033[91mCondition not satisfied for {val_verts}%\033[0m of \033[91mvertices\033[0m"
                f" ({len(bad_simplices)}/{len(domain_vertices)})."
            )
        else:
            val_facets = round(100 * len(bad_simplices) / len(domain_facets), 3)
            sys.stdout.write(
                f"\033[91mCondition not satisfied for {val_facets}%\033[0m of \033[91mfacets\033[0m"
                f" ({len(bad_simplices)}/{len(domain_facets)})."
            )
        sys.stdout.write("\n")
        sys.stdout.flush()

    # (3) Find a simplicial map.
    if satisfy_vertices:
        # Solve LHom problem.
        feasible, simplicial_multimap, bad_simplices = _solve_list_homomorphism_problem(
            admissible_vertices=vertex_to_admissible_vertices,
            domain_facets=domain_facets,
            codomain_st=tr_codomain.st,
            # verbose=False,
            # verbose_per_dim=verbose,
            verbose=verbose,
            verbose_per_dim=False,
        )
    elif satisfy_facets:
        bad_simplices = np.array(bad_simplices).reshape(-1, 1)
    return feasible, simplicial_multimap, bad_simplices, facet_to_admissible_vertices


def _solve_list_homomorphism_problem(
    admissible_vertices: list[list[int]],
    domain_facets: np.ndarray,
    codomain_st: "SimplexTree",
    verbose: bool = False,
    verbose_per_dim: bool = False,
) -> tuple[bool, Optional[list[int]], Optional[np.ndarray]]:
    """
    ...
    """
    # Initial comment
    if verbose or verbose_per_dim:
        msg = formatting_output(f"Solve LHom problem")
        start_time = time.time()
    if verbose and not verbose_per_dim:
        sys.stdout.write(msg)
        sys.stdout.flush()

    # Solve LHom on all skeletons.
    assignment = None  # used as a hint in the loop
    dim_complex = len(domain_facets[0]) - 1
    # for dim_skeleton in range(dim_complex, dim_complex + 1):
    for dim_skeleton in range(1, dim_complex + 1):
        # Comment.
        if verbose and not verbose_per_dim:
            sys.stdout.write(f"\r{msg}On {dim_skeleton}-skeleton... ")
            sys.stdout.flush()
        # (1) Solve problem without dropping.
        feasible, assignment, dropped_splx, len_skeleton = (
            _solve_list_homomorphism_problem_skeleton(
                admissible_vertices=admissible_vertices,
                domain_facets=domain_facets,
                codomain_st=codomain_st,
                dim_skeleton=dim_skeleton,
                hint=assignment,
                allow_dropping=False,
                verbose=verbose_per_dim,
            )
        )
        # (2) If infeasible and all simplices have an admissible image, solve with dropping.
        if not feasible and dropped_splx is None:
            feasible, assignment, dropped_splx, len_skeleton = (
                _solve_list_homomorphism_problem_skeleton(
                    admissible_vertices=admissible_vertices,
                    domain_facets=domain_facets,
                    codomain_st=codomain_st,
                    dim_skeleton=dim_skeleton,
                    hint=assignment,
                    allow_dropping=True,
                    verbose=verbose_per_dim,
                )
            )
        if not feasible:
            break
    # Print comments.
    if verbose and not verbose_per_dim:
        if feasible:
            sys.stdout.write(f"\033[35mProblem feasible\033[0m. ")
        else:
            sys.stdout.write(f"\033[91mProblem not feasible.\033[0m ")
            splx_str = (
                "facets" if dim_skeleton == dim_complex else f"{dim_skeleton}-simplices"
            )
            if dropped_splx is not None:
                val = round(100 * len(dropped_splx) / len_skeleton, 3)
                sys.stdout.write(
                    f"Blame {val}%\033[0m of {splx_str} ({len(dropped_splx)}/{len_skeleton}). "
                )
            else:
                sys.stdout.write(
                    f"Blame all {splx_str} ({len_skeleton}/{len_skeleton}). "
                )
        sys.stdout.write(f"Duration {formatting_time_elapsed(start_time)}.\n")
        sys.stdout.flush()
    return feasible, assignment, dropped_splx


def _solve_list_homomorphism_problem_skeleton(
    admissible_vertices: list[list[int]],
    domain_facets: np.ndarray,
    codomain_st: "SimplexTree",
    dim_skeleton: Optional[int] = None,  # None = full complex
    hint: Optional[list[int]] = None,
    allow_dropping: bool = True,
    max_workers: int = 0,  # 0 = all cores
    max_time: float = 30.0,  # seconds
    # max_time: float = 120.0,  # seconds
    verbose: bool = False,
) -> tuple[bool, Optional[list[int]], Optional[np.ndarray], int]:
    """ """

    def _skeleton_from_facets(
        facets: np.ndarray,
        dim: int,  # 1 for edges, 2 for triangles
    ) -> np.ndarray:
        # Sanity check: at least edges, at most complex dimension.
        n_facets, len_facets = facets.shape
        if not (1 <= dim <= len_facets - 1):
            raise ValueError(f"dim must be in [1, {len_facets}-1]")
        # Precompute which columns to pick to form faces.
        col_combs = np.array(
            list(itertools.combinations(range(len_facets), dim + 1)), dtype=np.int64
        )
        # Gather all faces from all facets.
        subs = facets[:, col_combs]  # advanced indexing
        subs = subs.reshape(-1, dim + 1)
        # Sort the simplices.
        subs.sort(axis=1)
        # Deduplicate.
        unique_simplices = np.unique(subs, axis=0)
        return unique_simplices

    def _is_simplex_in_codomain(splx: list[int]) -> bool:
        splx = sorted(set(splx))
        if not splx:
            return False
        else:
            return codomain_st.find(splx)

    # Initial comment.
    if verbose:
        dim_str = len(domain_facets[0]) if dim_skeleton is None else dim_skeleton
        with_str = "with" if allow_dropping else "without"
        sys.stdout.write(formatting_output(f"LHom (dim {dim_str} {with_str} dropping)"))
        sys.stdout.flush()

    # (1) Create allowed values for domain vertices (one IntVar per domain vertex).
    model = cp_model.CpModel()
    x_vars: dict[int, cp_model.IntVar] = {}
    nb_domain_vertices = len(admissible_vertices)
    for v in range(nb_domain_vertices):
        allowed_vals = sorted(set(int(u) for u in admissible_vertices[v]))
        x_vars[v] = model.NewIntVarFromDomain(
            cp_model.Domain.FromValues(allowed_vals), f"x[{v}]"
        )

    # (2) Extracting skeleton if required.
    if dim_skeleton is not None:
        # Comment.
        if verbose:
            sys.stdout.write(f"Get {dim_skeleton}-skeleton. ")
            sys.stdout.flush()
            start_time = time.time()
        # Get skeleton.
        simplices_domain = _skeleton_from_facets(domain_facets, dim_skeleton)
        # Comment.
        if verbose:
            sys.stdout.write(f"Duration {formatting_time_elapsed(start_time)}. ")
            sys.stdout.flush()
    else:
        simplices_domain = domain_facets

    # (3) Create allowed values for domain simplices.
    # Comment.
    if verbose:
        sys.stdout.write(f"List vars. ")
        sys.stdout.flush()
        start_time = time.time()
    # Parse all domain simplices.
    unfeasible_facets = []
    drop_bools: list[cp_model.BoolVar] = []
    for splx_idx, splx in enumerate(simplices_domain):
        # Extract admissible vertices.
        splx_vars = [x_vars[v] for v in splx]
        splx_adm = [admissible_vertices[v] for v in splx]
        # Parse all combinations to find simplices in the codomain.
        allowed: list[list[int]] = []
        for comb in itertools.product(*splx_adm):
            if _is_simplex_in_codomain(list(comb)):
                allowed.append([int(u) for u in comb])
        # Create drop variables.
        if allow_dropping:
            drop = model.NewBoolVar(f"drop_f[{splx_idx}]")
            drop_bools.append(drop)
            # Add allowed combinations to the model.
            if allowed:
                # Add to model.
                ct = model.AddAllowedAssignments(splx_vars, allowed)
                # Only enforce if the simplex is kept.
                ct.OnlyEnforceIf(drop.Not())
            # If the simplex can never be satisfied, it must be dropped already.
            else:
                model.Add(drop == 1)
        # If pure satisfiability.
        else:
            if allowed:
                model.AddAllowedAssignments(splx_vars, allowed)
            else:
                unfeasible_facets.append(splx_idx)
    # Comment.
    if verbose:
        sys.stdout.write(f"Duration {formatting_time_elapsed(start_time)}. ")
        sys.stdout.flush()
        start_time = time.time()
    # If certain faces are unfeasible, return them.
    if len(unfeasible_facets) > 0:
        if verbose:
            sys.stdout.write(
                f"{len(unfeasible_facets)} simplices have \033[91mno admissible image\033[0m.\n"
            )
            sys.stdout.flush()
        return (
            False,
            None,
            simplices_domain[unfeasible_facets],
            len(simplices_domain),
        )

    # (3) Solve optimization problem: drop as few simplices as possible.
    # Add hint if provided.
    if hint is not None:
        for v, val in enumerate(hint):
            model.AddHint(x_vars[v], val)
    # Comment.
    if verbose:
        sys.stdout.write(f"Solve. ")
        sys.stdout.flush()
        start_time = time.time()
    # Define model.
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = max_workers
    # (3.1) Solve directly: no objective (pure satisfiability).
    if not allow_dropping:
        _ = solver.Solve(model)
        # Extract results.
        feasible = _ in (cp_model.OPTIMAL, cp_model.FEASIBLE)
        assignment = (
            [int(solver.Value(var)) for var in x_vars.values()] if feasible else None
        )
        dropped_splx = None
    # (3.2) Minimize the number of dropped simplices.
    if allow_dropping:
        # Set maximal time.
        solver.parameters.max_time_in_seconds = max_time
        # Solve: minimize.
        objective = cp_model.LinearExpr.Sum(drop_bools)
        model.Minimize(objective)
        status = solver.Solve(model)
        # Extract results.
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            nb_dropped_splx = int(solver.ObjectiveValue())
            feasible = nb_dropped_splx == 0
            assignment = [int(solver.Value(var)) for v, var in x_vars.items()]
            dropped_splx_idx = [
                i for i, b in enumerate(drop_bools) if solver.Value(b) == 1
            ]
            dropped_splx = simplices_domain[dropped_splx_idx]
        else:
            # No solution found within time or proven infeasible.
            feasible = False
            assignment = None
            dropped_splx = None
    # Comment.
    if verbose:
        sys.stdout.write(f"Duration {formatting_time_elapsed(start_time)}. ")
        if not allow_dropping:
            feasible_str = (
                "\033[35mfeasible\033[0m" if feasible else "\033[91mnot feasible\033[0m"
            )
            sys.stdout.write(f"Problem {feasible_str}. ")
        elif allow_dropping and dropped_splx is not None:
            sys.stdout.write(f"\033[91mDropped\033[0m {nb_dropped_splx} simplices.")
        else:
            sys.stdout.write(f"\033[91mNo solution found.\033[0m")
        sys.stdout.write(f"\n")
        sys.stdout.flush()
    return feasible, assignment, dropped_splx, len(simplices_domain)


def _is_simplicial_map(
    domain_facets: list[list[int]],
    codomain_st: "SimplexTree",
    simplicial_map: dict[int, int] | list[int],
    verbose: bool = False,
) -> bool:
    """
    Checks if a given map is simplicial, i.e., if the image of every simplex in the domain is a simplex in the codomain.
    If "simplicial_map" is a dictionary, it is assumed that its keys are the vertices' names, as in "domain_facets". If
    it is a list, we assume the vertices are ordered from 0 to n-1, where n is the number of vertices in the domain.

    Parameters:
        domain_facets (list[list[int]]): List of simplices (facets) in the domain.
        codomain_st (SimplexTree): Simplex tree representing the codomain.
        simplicial_map (dict[int, int] or list[int]): Mapping of vertices in the domain to vertices in the codomain.
        verbose (bool, optional): If True, prints the result in the console. Defaults to False.

    Returns:
        bool: True if the map is simplicial, False otherwise.
    """
    is_simplicial = True
    # Parse all facets of the domain.
    for simplex in domain_facets:
        # Take its image under the simplicial map.
        simplex_image = list(set([simplicial_map[v] for v in simplex]))
        # Check if it belongs to the codomain. Note that gudhi does not need the simplex to be sorted.
        if not codomain_st.find(simplex_image):
            is_simplicial = False
            break
    # Write output if asked.
    if verbose:
        if is_simplicial:
            # Print.
            sys.stdout.write(f"The map is simplicial. ")
            sys.stdout.flush()
        else:
            sys.stdout.write(
                f"The map is not simplicial: simplex {simplex} is sent to {simplex_image}.\n"
            )
            sys.stdout.flush()
    return is_simplicial


""" Functions being tested """


def _is_injective(
    facets_domain: list[list[int]], simplicial_map: list[int], verbose=True
):
    if verbose:
        sys.stdout.write(formatting_output("Is injective coloring"))
        sys.stdout.flush()

    import gudhi

    # Build a simplex tree.
    st = gudhi.SimplexTree()
    for splx in facets_domain:
        st.insert(splx)

    # Check the condition on each star.
    feasible = True
    nb_not_feasible = 0
    for splx, _ in st.get_skeleton(0):
        neighbors = set()
        for edge, _ in st.get_cofaces(splx, 1):
            neighbors.add(edge[0])
            neighbors.add(edge[1])
        neighbors.discard(splx[0])
        neighbors_image = set([simplicial_map[v] for v in neighbors])
        if len(neighbors_image) != len(neighbors):
            feasible = False
            nb_not_feasible += 1

    if verbose:
        if feasible:
            sys.stdout.write(f"\033[35mYes\033[0m. ")
        else:
            msg = f"Degenerate vertices: {nb_not_feasible}/{len(list(st.get_skeleton(0)))}. "
            sys.stdout.write(f"\033[91mNo\033[0m. " + msg)
        sys.stdout.write("\n")


def _is_2distance_injective(
    facets_domain: list[list[int]], simplicial_map: list[int], verbose=True
):
    if verbose:
        sys.stdout.write(formatting_output("Is 2-distance injective"))
        sys.stdout.flush()

    import gudhi

    # Build a simplex tree.
    st = gudhi.SimplexTree()
    for splx in facets_domain:
        st.insert(splx)

    # Check the condition on each star.
    feasible = True
    for splx, _ in st.get_skeleton(0):
        neighbors = set()
        for edge, _ in st.get_cofaces(splx, 1):
            neighbors.add(edge[0])
            neighbors.add(edge[1])
        neighbors_image = set([simplicial_map[v] for v in neighbors])
        if len(neighbors_image) != len(neighbors):
            feasible = False
            break

    if not feasible:
        # Find whether it is locally injective.
        nb_not_injective = 0
        for splx in facets_domain:
            splx_image = set([simplicial_map[v] for v in splx])
            if len(splx) != len(splx_image):
                nb_not_injective += 1
        msg1 = f"Not injective on {nb_not_injective}/{len(facets_domain)} facets. "

        # Count vertices that are close to a degenerate simplex.
        degenerate = {splx[0]: False for splx, _ in st.get_skeleton(0)}
        for splx in facets_domain:
            splx_image = set([simplicial_map[v] for v in splx])
            if len(splx) != len(splx_image):
                for v in splx:
                    degenerate[v] = True
        nb_degenerate = len([v for v in degenerate if degenerate[v]])
        msg2 = f"Degenerate vertices: {nb_degenerate}/{len(degenerate)}. "

    if verbose:
        if feasible:
            sys.stdout.write(f"\033[35mYes\033[0m. ")
        else:
            sys.stdout.write(f"\033[91mNo\033[0m. " + msg1 + msg2)
        sys.stdout.write("\n")


def _find_constrained_order(
    facets_domain: list[list[int]], simplicial_map: list[int], verbose=True
):
    if verbose:
        sys.stdout.write(formatting_output("Find constrained order"))
        sys.stdout.flush()
        start_time = time.time()

    def _skeleton_from_facets(
        facets: np.ndarray,
        dim: int,  # 1 for edges, 2 for triangles
    ) -> np.ndarray:
        # Sanity check: at least edges, at most complex dimension.
        n_facets, len_facets = facets.shape
        if not (1 <= dim <= len_facets - 1):
            raise ValueError(f"dim must be in [1, {len_facets}-1]")
        # Precompute which columns to pick to form faces.
        col_combs = np.array(
            list(itertools.combinations(range(len_facets), dim + 1)), dtype=np.int64
        )
        # Gather all faces from all facets.
        subs = facets[:, col_combs]  # advanced indexing
        subs = subs.reshape(-1, dim + 1)
        # Sort the simplices.
        subs.sort(axis=1)
        # Deduplicate.
        unique_simplices = np.unique(subs, axis=0)
        return unique_simplices

    # Get 1-skeleton.
    edges = _skeleton_from_facets(facets_domain, 1)
    edges = [(u, v) if u < v else (v, u) for (u, v) in edges]
    edge_index = {e: i for i, e in enumerate(edges)}

    def dir_lit(u: int, v: int) -> cp_model.BoolVarT:
        """
        Boolean literal that is TRUE iff the directed edge u -> v holds.
        Uses the 'first->second' convention of edges_vars.
        """
        if (u, v) in edge_index:
            return edges_vars[edge_index[(u, v)]]
        elif (v, u) in edge_index:
            return edges_vars[edge_index[(v, u)]].Not()
        else:
            raise KeyError(f"No undirected edge between {u} and {v}")

    # (1) Create allowed values for domain edges (one BoolVar per undirected edge).
    # Convention: edges_vars[i] == 1 means edge (a,b) is oriented a->b where a<b.
    model = cp_model.CpModel()
    edges_vars: dict[int, cp_model.BoolVarT] = {}
    for i, (a, b) in enumerate(edges):
        edges_vars[i] = model.NewBoolVar(f"edge_{a}_{b}")

    # (2) Ensure local order in facets.
    # Do this by creating a local order (ranks 0..d) per facet and reifying all pairwise directions to it.
    dim = len(facets_domain[0]) - 1
    if dim > 1:
        for f_idx, facet in enumerate(facets_domain):
            # Local ranks on this facet: AllDifferent in 0..d (0 = earliest, d = latest)
            rank_f = {v: model.NewIntVar(0, dim, f"rank_f{f_idx}_v{v}") for v in facet}
            model.AddAllDifferent(list(rank_f.values()))
            # For every unordered pair {u,v} in the facet, tie the two opposite directions to the local order.
            # u->v  => rank[u] >= rank[v] + 1
            # v->u  => rank[v] >= rank[u] + 1
            # (Both cannot hold simultaneously since the domain is 0..d.)
            for i in range(len(facet)):
                u = facet[i]
                for j in range(i + 1, len(facet)):
                    v = facet[j]
                    # These dir literals must exist because the 1-skeleton has all edges of each simplex.
                    uv = dir_lit(u, v)
                    vu = dir_lit(v, u)
                    model.Add(rank_f[u] >= rank_f[v] + 1).OnlyEnforceIf(uv)
                    model.Add(rank_f[v] >= rank_f[u] + 1).OnlyEnforceIf(vu)

    # (3) Ensure the condition
    # In dim 2:: if two exiting edges to the same label, either the three vertices form a triangle, or the same label.
    # In general: For each anchor v, each label a ≠ label(v):
    # Let G = { u in N(v) | label(u)=a }.
    # For every subset T ⊆ G with |T| >= 2 and |{v}∪T| <= d+1:
    #   if {v}∪T is NOT a face, forbid all (v->u) for u in T simultaneously.
    # Note: if |T| > d, then {v}∪T has size > d+1 and cannot be a face, so we can forbid those too.

    # (3.1) Get all simplices.
    all_faces: set[frozenset[int]] = set()
    max_dim = len(facets_domain[0]) - 1  # = d

    for facet in facets_domain:
        F = tuple(facet)
        # add all non-empty subsets (you can add empty if you like; not used here)
        for r in range(1, len(F) + 1):
            for S in itertools.combinations(F, r):
                all_faces.add(frozenset(S))

    def is_face(vertices: list[int] | set[int]) -> bool:
        return frozenset(vertices) in all_faces

    # (3.2) Get neighbors
    adj = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    # (3.3 )Add constraints
    labels = simplicial_map  # vertex -> positive integer label
    for v in adj.keys():
        lv = labels[v]
        # group neighbors of v by label, excluding label(v) (same-label as anchor is allowed)
        by_label = defaultdict(list)
        for u in adj[v]:
            lu = labels[u]
            if lu != lv:
                by_label[lu].append(u)

        for a, group in by_label.items():
            m = len(group)
            if m < 2:
                continue

            # Upper bound on head-set size that could possibly be a face with v:
            # {v} ∪ T must have size ≤ d+1  =>  |T| ≤ d
            max_headset = max_dim  # = d

            # Enumerate all T ⊆ group with size 2..min(m, d) and forbid any non-face {v}∪T
            for r in range(2, min(m, max_headset) + 1):
                for T in itertools.combinations(group, r):
                    if not is_face(set(T) | {v}):
                        # Forbid v->u for all u in T simultaneously:
                        lits = [dir_lit(v, u) for u in T]
                        # not (AND lits)  ≡  OR of their negations
                        model.AddBoolOr([lit.Not() for lit in lits])

            # Additionally, if m > d, ANY choice of d+1 heads cannot form a face with v,
            # so we can forbid every (d+1)-subset outright.
            if m > max_headset:
                for T in itertools.combinations(group, max_headset + 1):
                    # {v}∪T has size d+2 > d+1 => not a face
                    lits = [dir_lit(v, u) for u in T]
                    model.AddBoolOr([lit.Not() for lit in lits])

    # Solve the model and extract an orientation:
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    if feasible:
        orientation = {}
        for (a, b), i in edge_index.items():
            val = solver.Value(edges_vars[i])
            if val == 1:
                orientation[(a, b)] = (a, b)  # a->b
            else:
                orientation[(a, b)] = (b, a)  # b->a

    if verbose:
        if feasible:
            sys.stdout.write(f"\033[35mLocal problem feasible\033[0m. ")
        else:
            sys.stdout.write(f"\033[91mLocal problem not feasible.\033[0m ")

    # Alternative check: can the constraints be satisfied by a SINGLE ORDER of ALL vertices (i.e., orient every edge
    # from later -> earlier in one  global linear order)?

    # Collect all vertices
    all_vertices = sorted({v for facet in facets_domain for v in facet})
    nV = len(all_vertices)
    idx_of = {v: i for i, v in enumerate(all_vertices)}

    # Build a CP model with a total order on all vertices
    model_order = cp_model.CpModel()

    # Positions 0..nV-1; AllDifferent => total order (earliest=0 ... latest=nV-1)
    pos = [model_order.NewIntVar(0, nV - 1, f"pos[{v}]") for v in all_vertices]
    model_order.AddAllDifferent(pos)

    # Helper: directional literal from the global order.
    # We define one Bool per undirected edge (u,v) in its given storage order,
    # meaning "u comes AFTER v" i.e., u -> v if we orient later->earlier.
    out_dir = {}  # (u,v) -> Bool meaning u -> v under the global order
    for a, b in edges:
        # Two directed literals per undirected edge; tie to reified comparisons.
        # out_dir[(a,b)] is True iff pos[a] > pos[b].
        lit_ab = model_order.NewBoolVar(f"order_{a}_gt_{b}")
        ia, ib = idx_of[a], idx_of[b]
        model_order.Add(pos[ia] >= pos[ib] + 1).OnlyEnforceIf(lit_ab)
        model_order.Add(pos[ia] <= pos[ib] - 1).OnlyEnforceIf(lit_ab.Not())
        out_dir[(a, b)] = lit_ab
        # We don't create a second Bool for (b,a); we'll use .Not() when needed.

    def dir_lit_from_order(u: int, v: int) -> cp_model.BoolVarT:
        """
        Return a Bool literal for u -> v induced by the single global order.
        Uses the out_dir[(a,b)] created for the stored undirected edge (a,b) with a<b in 'edges'.
        """
        if (u, v) in out_dir:
            return out_dir[(u, v)]
        elif (v, u) in out_dir:
            return out_dir[(v, u)].Not()
        else:
            raise KeyError(f"No undirected edge between {u} and {v}")

    # Reuse STEP (3) constraints verbatim, but with dir_lit_from_order
    # (the global order automatically yields a transitive tournament on each facet,
    # so we do NOT need local facet ranks here).
    # (3.2) neighbors (we already have 'adj' from above)
    # (3.3) label constraint generalized: all same-label heads from v must form a face with v
    for v in adj.keys():
        lv = labels[v]
        by_label = defaultdict(list)
        for u in adj[v]:
            lu = labels[u]
            if lu != lv:
                by_label[lu].append(u)

        mxd = max_dim  # = d
        for a, group in by_label.items():
            m = len(group)
            if m < 2:
                continue

            # For subsets T with |T| >= 2 and |{v}∪T| <= d+1, forbid non-faces.
            for r in range(2, min(m, mxd) + 1):
                for T in itertools.combinations(group, r):
                    if not is_face(set(T) | {v}):
                        lits = [dir_lit_from_order(v, u) for u in T]
                        model_order.AddBoolOr([lit.Not() for lit in lits])

            # If m > d, any (d+1)-subset with v is too big to be a face; forbid those too.
            if m > mxd:
                for T in itertools.combinations(group, mxd + 1):
                    lits = [dir_lit_from_order(v, u) for u in T]
                    model_order.AddBoolOr([lit.Not() for lit in lits])

    # Solve the alternative model
    solver2 = cp_model.CpSolver()
    status2 = solver2.Solve(model_order)
    feasible2 = status2 in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    if feasible2:
        # Extract the global order (earliest -> latest)
        order = sorted(all_vertices, key=lambda v: solver2.Value(pos[idx_of[v]]))
        # And the induced orientation from "later -> earlier"
        orientation_from_order = {}
        for a, b in edges:
            if solver2.Value(pos[idx_of[a]]) > solver2.Value(pos[idx_of[b]]):
                orientation_from_order[(a, b)] = (a, b)  # a -> b
            else:
                orientation_from_order[(a, b)] = (b, a)  # b -> a

    if verbose:
        if feasible2:
            sys.stdout.write(f"\033[35mGlobal problem feasible\033[0m. ")
        else:
            sys.stdout.write(f"\033[91mGlobal problem not feasible.\033[0m ")
        sys.stdout.write("\n")
