"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/simplifications.py

------------------------------------------------------------------------------------------------------------------------

Implementation of the Delaunay simplification procedure.

------------------------------------------------------------------------------------------------------------------------

To do:
    - Improve the selection of the next vertex (make it faster) in
        vertices_idx_reordered = sorted(state.vertex_to_star_inradii, key=state.vertex_to_star_inradii.get)
    - Simplify the "_check_simplex_condition". Either assume that the map is deterministic (not a multimap), or call a
        CSP solver to quickly find the feasible images.
    - Change name of "Simplex condition" by "simplicial re-star".
    In "simplification", remove the unused argument "continuous_map", "_check_simplex_condition".
    - Write a proper docstring for "_simplification_initialize".
    - More generally, reorganize this whole module and make it faster.

------------------------------------------------------------------------------------------------------------------------

Constants:
    QHULL_OPTIONS
    TOL_ORIGIN_IN_HULL

Classes:
    SimplificationState
        absent_facets_idx
        facet_idx_to_inradius
        facet_satisfy_lipschitz_criterion
        facet_to_idx
        idx_to_facet
        multimap
        multimap_vertex_to_facets
        vertex_origin_below_new_star
        vertex_satisfy_lipschitz_criterion
        vertex_satisfy_simplex_condition
        vertex_to_facets_idx
        vertex_to_offsets
        vertex_to_star_inradii
        vertex_to_strict_neighbors
        vertices_idx
        planner_condition

Functions:
    simplification
    _simplification_initialize
    _simplification_update
    _star_filling
    _check_simplex_condition
    _check_planner_condition
    _maximal_elements_inclusion_pairs
    _union_of_lists
    _intersection_of_lists
    _intersection_is_nonempty

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import itertools
import sys
import time
from dataclasses import dataclass
from typing import Optional, Union

# Third-party library imports.
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform

# Local imports.
from spherical_delaunay import SphericalDelaunay
from geometric_predicates import get_simplex_insphere
from homology import get_facets_simplex_tree
from utils import (
    formatting_output,
    formatting_time_elapsed,
    formatting_time_counter,
)

# # Profiling.
# from line_profiler import profile
# LINE_PROFILE = 1

""" Constants """


# Force triangulated output in Qhull (in _star_filling).
QHULL_OPTIONS = "Qt"
# Check origin belongs to convex hull (in _star_filling).
TOL_ORIGIN_IN_HULL = 1e-14


""" Classes """


@dataclass(slots=True)
class SimplificationState:
    """
    A data class to store the state of the Delaunay simplification process.

    Attributes:
        vertices_idx (list[int]): List of vertex indices.
        idx_to_facet (dict[int, list[int]]): Dictionary from index to facet.
        facet_to_idx (dict[tuple[int], int]): Dictionary from facet to index.
        vertex_to_facets_idx (dict[int, list[int]]): Dictionary from vertex to its facets.
        vertex_to_strict_neighbors (dict[int, np.ndarray]): Dictionary from vertex to its strict neighbors.
        facet_idx_to_inradius (dict[int, np.float64]): Dictionary from facet index to its inradius.
        vertex_to_star_inradii (dict[int, np.float64]): Dictionary from vertex to inradii of its star facets.
        multimap (dict[int, list[int]]): Dictionary from vertex to its images by the simplicial multimap.
        multimap_vertex_to_facets (dict[int, set[int]]): Dictionary from vertex to the facets of the codomain that
            contains one of its images by the simplicial multimap.
        vertex_origin_below_new_star (dict[int, bool]): Dictionary from vertex to whether the origin is below the new
            star.
        vertex_satisfy_simplex_condition (dict[int, bool]): Dictionary from vertex to whether it satisfies the
            simplex condition (i.e., after removal, the new facets are simplicial).
        vertex_satisfy_lipschitz_criterion (dict[int, bool]): Dictionary from vertex to whether it satisfies the
            Lipschitz criterion (i.e., after removal, the new facets are Lipschitz).
        absent_facets_idx (list[int]): List of facet indices missing (i.e., the discrepancy between idx_to_facet.keys()
            and range(len(idx_to_facet))). This allows for a faster selection of the new index in the function
            _simplification_update.
        planner_condition (dict[tuple[int, ...], bool]) Whether domain facets satisfy the planner condition.
    """

    vertices_idx: list[int]
    idx_to_facet: dict[int, list[int]]
    facet_to_idx: dict
    vertex_to_facets_idx: dict[int, list[int]]
    vertex_to_strict_neighbors: dict
    facet_idx_to_inradius: dict[int, float]
    vertex_to_star_inradii: dict[int, list[float]]
    multimap: dict[int, frozenset[int]]
    multimap_vertex_to_facets: dict[int, frozenset[int]]
    vertex_origin_below_new_star: dict[int, bool]
    vertex_satisfy_simplex_condition: dict[int, bool]
    vertex_satisfy_lipschitz_criterion: dict[int, bool]
    absent_facets_idx: list[int]
    planner_condition: dict[tuple[int, ...], bool]


""" Functions """


# @profile
def simplification(
    sd_domain: SphericalDelaunay,
    tr_codomain: Optional[
        Union["TriangulationSphere", "TriangulationBall", "TriangulationCW"]
    ] = None,
    simplicial_multimap: Optional[list[list[int]]] = None,
    locations: list["LocationCW"] = None,
    continuous_map=None,  #: Callable[[np.ndarray], np.ndarray],
    lipschitz_constant: Optional[float] = None,
    return_first_found_multimap: bool = True,
    verbose: bool = False,
) -> tuple[SphericalDelaunay, list[list[int]]]:
    """
    Simplify a Delaunay triangulation by iteratively removing vertices. A vertex is removable if three conditions are
    satisfied: after re-triangulation of its star,
        (origin below star) The origin lies on the correct side,
        (simplex condition) The neighbors admit a consistent choice of (multi)-images,
        (Lipschitz criterion) The image simplices are not too large, so that a homotopy can be defined.
    To choose the next vertex to remove, we sort them through the lexicographic order on the tuples formed by the
    increasing sequence of inradius of the simplices of their star.

    Main steps:
        (1) Process inputs.
            (1.1) If no codomain is provided, create dummy variables.
            (1.2) Otherwise, extract information from the codomain (idx_to_facets_codomain & vertex_to_facets_codomain).
                (1.2.1) Create a list of frozen sets for quicker facets membership testing.
                (1.2.2) Build the dict that associates each codomain vertex to its cofacets.
            (1.3) Convert simplicial_multimap to dict[int, frozenset[int] (for faster membership testing).
        (1) Initialize data class SimplificationState.
        (3) Main loop.
            (3.1) Find vertex to delete.
            (3.2) Delete vertex if possible. Otherwise, exit loop.
        (4) Re-build final hull and simplicial map.

    Parameters:
        sd_domain (SphericalDelaunay): The initial Delaunay triangulation.
        tr_codomain (a triangulation class, optional): The codomain triangulation. Defaults to None.
        simplicial_multimap (dict[int, list[int]], optional): A simplicial multimap, typically the output of simplicial
            approximation. Defaults to None.
        return_first_found_multimap (bool): If True, returns the first valid multimap found. Defaults to False.
        verbose (bool): If True, prints progress information. Defaults to False.

    Returns:
        sd_simplified (SphericalDelaunay): The simplified Delaunay triangulation.
        simplicial_multimap_simplified (dict): The updated simplicial multimap.
    """
    # Initial comment
    if verbose:
        msg1 = formatting_output("Delaunay simplification") + "Initialize. "
        sys.stdout.write(msg1)
        sys.stdout.flush()
        start_time = time.time()

    # (1) Process inputs.
    # (1.1) If no codomain is provided, create dummy variables.
    if tr_codomain is None or simplicial_multimap is None:
        # Dummy simplicial multimap (constant).
        simplicial_multimap = [[0] for _ in range(len(sd_domain.hull.points))]
        # Dummy idx_to_facets_codomain.
        idx_to_facets_codomain = [frozenset([0])]
        # Dummy vertex_to_facets_codomain.
        vertex_to_facets_codomain = {0: [0]}
    # (1.2) Otherwise, extract information from the codomain (idx_to_facets_codomain & vertex_to_facets_codomain).
    else:
        # (1.2.1) Create a list of frozen sets for quicker facets membership testing.
        codomain_facets = get_facets_simplex_tree(tr_codomain.st)
        idx_to_facets_codomain = [frozenset(facet) for facet in codomain_facets]
        # (1.2.2) Build the dict that associates each codomain vertex to its cofacets.
        vertex_to_facets_codomain = {
            v: list() for v in range(tr_codomain.st.num_vertices())
        }
        for facet_idx, facet in enumerate(codomain_facets):
            for v in facet:
                vertex_to_facets_codomain[v].append(facet_idx)
        # Convert to dict of frozen sets (for faster union) computation.
        for v in vertex_to_facets_codomain:
            vertex_to_facets_codomain[v] = frozenset(vertex_to_facets_codomain[v])
    # (1.3) Convert simplicial_multimap to dict[int, frozenset[int] (for faster membership testing).
    simplicial_multimap = {
        vertex_idx: frozenset(image)
        for vertex_idx, image in enumerate(simplicial_multimap)
    }

    # (2) Initialize data class SimplificationState.
    state = _simplification_initialize(
        locations=locations,
        initial_points=sd_domain.hull.points,
        initial_simplices=sd_domain.hull.simplices,
        initial_multimap=simplicial_multimap,
        idx_to_facets_codomain=idx_to_facets_codomain,
        vertex_to_facets_codomain=vertex_to_facets_codomain,
        tr_codomain=tr_codomain,
        lipschitz_constant=lipschitz_constant,
    )

    if verbose:
        elapsed_time = formatting_time_elapsed(start_time)
        msg1 = msg1 + f"Duration {elapsed_time}. "
        sys.stdout.write("\r\033[K" + msg1)
        sys.stdout.flush()
        start_time = time.time()
        nb_vertices = len(sd_domain.hull.points)

    # (3) Main loop
    vertex_to_delete = -1
    while vertex_to_delete is not None:
        # (3.1) Find vertex to delete.
        # Sort vertices in increasing order of their star inradii.
        # We consider the lexicographic order on non-decreasing tuples.
        vertices_idx_reordered = sorted(
            state.vertex_to_star_inradii, key=state.vertex_to_star_inradii.get
        )
        # Find first vertex satisfying the three conditions (origin below star, simplex condition, Lipschitz criterion).
        vertex_to_delete = next(
            (
                idx
                for idx in vertices_idx_reordered
                if state.vertex_origin_below_new_star[idx]
                and state.vertex_satisfy_simplex_condition[idx]
                and state.vertex_satisfy_lipschitz_criterion[idx]
            ),
            None,
        )
        # (3.2) Delete vertex if possible. Otherwise, exit loop.
        if vertex_to_delete is not None:
            # Remove vertex and refresh state.
            _simplification_update(
                locations=locations,
                tr_codomain=tr_codomain,
                lipschitz_constant=lipschitz_constant,
                state=state,
                vertex_to_delete=vertex_to_delete,
                initial_points=sd_domain.hull.points,
                idx_to_facets_codomain=idx_to_facets_codomain,
                vertex_to_facets_codomain=vertex_to_facets_codomain,
                st_codomain=tr_codomain.st,
                return_first_found_multimap=return_first_found_multimap,
            )

            if verbose:
                # Print elapsed time.
                i = nb_vertices - len(state.vertices_idx)
                elapsed_time, expected_time = formatting_time_counter(
                    start_time, nb_vertices, i
                )
                msg2 = f"Vertex {i + 1}/{nb_vertices}. Duration {elapsed_time}. Remaining {expected_time}."
                sys.stdout.write("\r\033[K" + msg1 + msg2)

    # Final comment (without remaining time)
    if verbose:
        i = nb_vertices - len(state.vertices_idx)
        elapsed_time, _ = formatting_time_counter(start_time, nb_vertices, i)
        msg2 = f"Vertex {i + 1}/{nb_vertices}. Duration {elapsed_time}."
        sys.stdout.write("\r\033[K" + msg1 + msg2 + "\n")
        sys.stdout.flush()

    # (4) Re-build final hull and simplicial map.
    points_simplified = sd_domain.hull.points[state.vertices_idx]
    sd_simplified = SphericalDelaunay(points_simplified, checks=("vertices",))
    simplicial_multimap_simplified = {
        i: sorted(state.multimap[vertex_idx])
        for i, vertex_idx in enumerate(state.vertices_idx)
    }

    # # Convert simplicial multimap back to a list.
    simplicial_multimap_simplified = list(simplicial_multimap_simplified.values())

    return sd_simplified, simplicial_multimap_simplified


def _simplification_initialize(
    locations,
    initial_points: np.ndarray,
    initial_simplices: list[list[int]],
    initial_multimap: dict[int, frozenset[int]],
    idx_to_facets_codomain: list[frozenset[int]],
    vertex_to_facets_codomain: dict[int, frozenset[int]],
    tr_codomain,  #: TriangulationSphere | TriangulationBall | TriangulationCW,
    lipschitz_constant: float,
):
    """
    Initialize the data class for Delaunay simplifications. The function creates the fields one by one:
        (1) vertices_idx
        (2) idx_to_facet
        (3) facet_to_idx
        (4) vertex_to_facets_idx
        (5) vertex_to_strict_neighbors
        (6) facet_idx_to_inradius
        (7) vertex_to_star_inradius
        (8) multimap
        (9) multimap_vertex_to_facets
        (10) vertex_origin_below_new_star
        (11) vertex_satisfy_simplex_condition
        (12) vertex_satisfy_lipschitz_criterion
        (13) absent_facets_idx

    Parameters:
        initial_points (np.ndarray): Array of points representing the vertices.
        initial_simplices (np.ndarray): Array of simplices representing the initial triangulation.

    Returns:
        state (SimplificationState): The initialized state for the Delaunay simplification process.
    """
    # (1) vertices_idx
    # The initial idx vertices
    vertices_idx = list(range(len(initial_points)))

    # (2) idx_to_facet
    # A dict that associates to each domain facet index its (sorted) facet.
    idx_to_facet = {idx: sorted(facet) for idx, facet in enumerate(initial_simplices)}

    # (3) facet_to_idx
    # A dict that associates to each (sorted) domain facet its index.
    facet_to_idx = {tuple(facet): idx for idx, facet in idx_to_facet.items()}

    # (4) vertex_to_facets_idx
    # A dict that associates each domain vertex to its domain facets index.
    vertex_to_facets_idx = {v: list() for v in vertices_idx}
    for facet_idx, facet in idx_to_facet.items():
        for v in facet:
            vertex_to_facets_idx[v].append(facet_idx)

    # (5) vertex_to_strict_neighbors
    # A Build dict that associates each domain vertex to its strict neighbors (vertex itself not included).
    vertex_to_strict_neighbors = {
        v: sorted(
            set(
                itertools.chain.from_iterable(
                    initial_simplices[facet_idx]
                    for facet_idx in vertex_to_facets_idx[v]
                )
            )
        )
        for v in vertices_idx
    }
    # Remove vertex itself
    for v in vertex_to_strict_neighbors:
        vertex_to_strict_neighbors[v].remove(v)
        vertex_to_strict_neighbors[v] = np.array(vertex_to_strict_neighbors[v])

    # (6) facet_idx_to_inradius
    # Compute inradius of domain simplices.
    facet_idx_to_inradius = {
        idx: get_simplex_insphere(initial_points[facet], spherical=True)[1]
        for idx, facet in idx_to_facet.items()
    }

    # (7) vertex_to_star_inradii
    # Compute minimal inradius of domain stars.
    vertex_to_star_inradii = {
        v: sorted(
            (facet_idx_to_inradius[facet_idx] for facet_idx in vertex_to_facets_idx[v])
        )
        for v in vertices_idx
    }

    # (8) multimap
    multimap = initial_multimap.copy()

    # (9) multimap_vertex_to_facets
    # To each vertex "v" of the domain is associated a list "multimap[v]" of admissible vertices in the codomain.
    # On the other hand, to each vertex "w" of the codomain is associated the list "vertex_to_facets_codomain[w]" of
    # maximal faces containing "w". Taking the union of the "vertex_to_facets_codomain[w]", where "w" is in
    # "multimap[v]", is referred to as "multimap_vertex_to_facets[v]".
    multimap_vertex_to_facets = {
        v: frozenset().union(*[vertex_to_facets_codomain[w] for w in multimap[v]])
        for v in multimap
    }

    # (10) & (11) & (12)
    vertex_origin_below_new_star = {v: None for v in vertices_idx}
    vertex_satisfy_simplex_condition = {v: True for v in vertices_idx}
    vertex_satisfy_lipschitz_criterion = {v: True for v in vertices_idx}
    state_planner_condition: dict[tuple[int, ...], bool] = dict()
    for vertex_to_delete in vertices_idx:
        vertex_coords = initial_points[vertex_to_delete]
        strict_neighbors_idx = vertex_to_strict_neighbors[vertex_to_delete]
        strict_neighbors_coords = initial_points[strict_neighbors_idx]

        # (10) vertex_origin_below_new_star
        # Check whether the star can be removed while still containing the origin.
        (
            vertex_origin_below_new_star[vertex_to_delete],
            facets_old_star_ordered,
            facets_new_star_ordered,
        ) = _star_filling(
            vertex_idx=vertex_to_delete,
            vertex_coords=vertex_coords,
            strict_neighbors_idx=strict_neighbors_idx,
            strict_neighbors_coords=strict_neighbors_coords,
        )

        # (11) vertex_satisfy_simplex_condition
        # Check simplex condition.
        vertex_satisfy_simplex_condition[vertex_to_delete], _ = (
            _check_simplex_condition(
                multimap=multimap,
                multimap_vertex_to_facets=multimap_vertex_to_facets,
                vertex_to_delete=vertex_to_delete,
                strict_neighbors_idx=strict_neighbors_idx,
                facets_new_star_ordered=facets_new_star_ordered,
                idx_to_facets_codomain=idx_to_facets_codomain,
                st_codomain=tr_codomain.st,
                return_first_found_multimap=True,
            )
        )

        # (12) vertex_satisfy_lipschitz_criterion
        vertex_satisfy_lipschitz_criterion[vertex_to_delete] = _check_planner_condition(
            state_planner_condition=state_planner_condition,
            locations=locations,
            initial_points=initial_points,
            domain_facets=facets_new_star_ordered,
            tr_codomain=tr_codomain,
            lipschitz_constant=lipschitz_constant,
        )

    # (13) absent_facets_idx
    absent_facets_idx = list()

    state = SimplificationState(
        vertices_idx=vertices_idx,
        idx_to_facet=idx_to_facet,
        facet_to_idx=facet_to_idx,
        vertex_to_facets_idx=vertex_to_facets_idx,
        vertex_to_strict_neighbors=vertex_to_strict_neighbors,
        facet_idx_to_inradius=facet_idx_to_inradius,
        vertex_to_star_inradii=vertex_to_star_inradii,
        multimap=multimap,
        multimap_vertex_to_facets=multimap_vertex_to_facets,
        vertex_origin_below_new_star=vertex_origin_below_new_star,  # noqa
        vertex_satisfy_lipschitz_criterion=vertex_satisfy_lipschitz_criterion,
        vertex_satisfy_simplex_condition=vertex_satisfy_simplex_condition,
        absent_facets_idx=absent_facets_idx,
        planner_condition=state_planner_condition,
    )
    return state


# @profile
def _simplification_update(
    locations,
    tr_codomain,
    lipschitz_constant: float,
    state: SimplificationState,
    vertex_to_delete: int,
    initial_points: np.ndarray,
    idx_to_facets_codomain: list[frozenset[int]],
    vertex_to_facets_codomain: dict[int, frozenset[int]],
    st_codomain: "SimplexTree",
    return_first_found_multimap: bool = False,
):
    """
    Update all the lists and dicts above, as an effect of the deletion of the vertex "vertex_to_delete". In addition to
    this deletion, the facets of its star must be removed, and that of the new star must be added. The function goes
    through the fields:
        (1) vertices_idx
        (2) idx_to_facet
        (3) facet_to_idx
        (4) vertex_to_facets_idx
        (5) vertex_to_strict_neighbors
        (6) facet_idx_to_inradius
        (7) vertex_to_star_inradii
        (8) multimap
        (9) multimap_vertex_to_facets
        (10) vertex_origin_below_new_star
        (11) vertex_satisfy_simplex_condition
        (12) vertex_satisfy_lipschitz_criterion
        (12) absent_facets_idx

        (13) vertex_to_offsets
        (14) facet_satisfy_lipschitz_criterion
        (15) vertex_satisfy_lipschitz_criterion

    Main steps:
        (1) Compute the old and new star.
        (2) Remove vertex and its cofacets from the fields of "state".
        (3) Add the facets of the new star to the fields of "state".
    It will be convenient to process the fields in the order 2(4), 2(1), 2(3), 2(2), 2(5), 2(6), 2(7), 2(10), 2(11),
    2(12), 3(1), 3(12) & 3(2) & 3(3), 3(4), 3(5), 3(6), 3(7), 3(8), 3(9), 3(10) & 3(11), 2(8), 2(9).

     Parameters:
        state (SimplificationState): The current state of the Delaunay simplification process.
        vertex_to_delete (int): The index of the vertex to delete.
        initial_points (np.ndarray): Array of points representing the vertices.

     Returns:
         None
    """
    # (1) Compute the old and new star.
    vertex_coords = initial_points[vertex_to_delete]
    strict_neighbors_idx = state.vertex_to_strict_neighbors[vertex_to_delete]
    strict_neighbors_coords = initial_points[strict_neighbors_idx]
    origin_below_new_star, facets_old_star, facets_new_star = _star_filling(
        vertex_to_delete,
        vertex_coords,
        strict_neighbors_idx,
        strict_neighbors_coords,
    )
    # Get the neighbors of vertex_to_delete.
    # We create a new variable since the name "strict_neighbors_idx" will be used below (in 3(10) & 3(11)).
    vertices_modified = list(strict_neighbors_idx)
    # Get facets in star of vertex_to_delete.
    facets_to_delete_idx = state.vertex_to_facets_idx[vertex_to_delete].copy()
    # Check simplex condition.
    satisfy_simplex_condition, new_multimap = _check_simplex_condition(
        multimap=state.multimap,
        multimap_vertex_to_facets=state.multimap_vertex_to_facets,
        vertex_to_delete=vertex_to_delete,
        strict_neighbors_idx=strict_neighbors_idx,
        facets_new_star_ordered=facets_new_star,
        idx_to_facets_codomain=idx_to_facets_codomain,
        st_codomain=st_codomain,
        return_first_found_multimap=return_first_found_multimap,
    )
    # Check Lipschitz criterion.
    satisfy_lipschitz_criterion = _check_planner_condition(
        state_planner_condition=state.planner_condition,
        locations=locations,
        initial_points=initial_points,
        domain_facets=facets_new_star,
        tr_codomain=tr_codomain,
        lipschitz_constant=lipschitz_constant,
    )

    # Sanity check: the three conditions should be satisfied.
    if not all(
        (origin_below_new_star, satisfy_simplex_condition, satisfy_lipschitz_criterion)
    ):
        raise ValueError(
            f"In _simplification_update, Conditions not satisfied: {origin_below_new_star},"
            f" {satisfy_simplex_condition}, and {satisfy_lipschitz_criterion}."
        )
    # Sanity check: the star should also be obtained from the complete cone in _star_filling
    facets_to_delete_idx_from_star_filling = [
        state.facet_to_idx[facet] for facet in facets_old_star
    ]
    if not sorted(facets_to_delete_idx) == sorted(
        facets_to_delete_idx_from_star_filling
    ):
        raise ValueError(
            f"In _simplification_update, inconsistency in star triangulation: {facets_to_delete_idx} !="
            f" {facets_to_delete_idx_from_star_filling}."
        )

    # (2) Remove vertex and its cofacets (its star).
    # (2(4)) vertex_to_facets_idx
    # Remove facets.
    for facet_idx in facets_to_delete_idx:
        facet = state.idx_to_facet[facet_idx]
        for v in facet:
            state.vertex_to_facets_idx[v].remove(facet_idx)
    # Remove vertex (the corresponding list must be empty at this point).
    del state.vertex_to_facets_idx[vertex_to_delete]

    # (2(1)) vertices_idx
    state.vertices_idx.remove(vertex_to_delete)

    # (2(3)) facet_to_idx
    for facet_idx in facets_to_delete_idx:
        del state.facet_to_idx[tuple(state.idx_to_facet[facet_idx])]

    # (2(2)) idx_to_facet
    for facet_idx in facets_to_delete_idx:
        del state.idx_to_facet[facet_idx]

    # (2(5)) vertex_to_strict_neighbors
    # Delete the occurrences of the vertex in values
    for v in state.vertex_to_strict_neighbors[vertex_to_delete]:
        new_neighbors = list(state.vertex_to_strict_neighbors[v])
        new_neighbors.remove(vertex_to_delete)
        state.vertex_to_strict_neighbors[v] = np.array(new_neighbors)
    # Delete the vertex key itself
    del state.vertex_to_strict_neighbors[vertex_to_delete]

    # (2(6)) facet_idx_to_inradius
    for facet_idx in facets_to_delete_idx:
        del state.facet_idx_to_inradius[facet_idx]

    # (2(7)) vertex_to_star_inradii
    del state.vertex_to_star_inradii[vertex_to_delete]

    # (2(10)) vertex_origin_below_new_star
    del state.vertex_origin_below_new_star[vertex_to_delete]

    # (2(11)) vertex_satisfy_simplex_condition
    del state.vertex_satisfy_simplex_condition[vertex_to_delete]

    # (2(12)) absent_facets_idx
    for facet_idx in facets_to_delete_idx:
        state.absent_facets_idx.append(facet_idx)

    # (3) Add the facets of the new star.
    # (3(1)) No modification in vertices_idx.

    # (3(12)) & (3(2)) & (3(3)) absent_facets_idx & idx_to_facet & facet_to_idx
    # Add facets in both. The new indices are chosen as the smallest non-negative integer not already used as an index.
    for facet in facets_new_star:
        # Find new index for the facet
        if state.absent_facets_idx:  # If the list is not empty
            first_absent_idx = state.absent_facets_idx[0]
            del state.absent_facets_idx[0]
        else:  # If the list is empty
            first_absent_idx = len(state.idx_to_facet)
        # Update idx_to_facet & facet_to_idx
        state.idx_to_facet[first_absent_idx] = list(facet)
        state.facet_to_idx[facet] = first_absent_idx

    # (3(4)) vertex_to_facets_idx
    for facet in facets_new_star:
        for v in facet:
            state.vertex_to_facets_idx[v].append(state.facet_to_idx[facet])

    # (3(5)) vertex_to_strict_neighbors
    # It must be recomputed for each vertex that had its star modified.
    for v in vertices_modified:
        state.vertex_to_strict_neighbors[v] = sorted(
            set(
                itertools.chain.from_iterable(
                    state.idx_to_facet[facet_idx]
                    for facet_idx in state.vertex_to_facets_idx[v]
                )
            )
        )
        state.vertex_to_strict_neighbors[v].remove(v)
        state.vertex_to_strict_neighbors[v] = np.array(
            state.vertex_to_strict_neighbors[v]
        )

    # (3(6)) facet_idx_to_inradius
    for facet in facets_new_star:
        facet_idx = state.facet_to_idx[facet]
        inradius = get_simplex_insphere(initial_points[list(facet)], spherical=True)[1]
        state.facet_idx_to_inradius[facet_idx] = inradius

    # (3(7)) vertex_to_star_inradii
    # Add facets in vertex_to_star_inradii
    # It must be recomputed for each vertex that had its star modified.
    for v in vertices_modified:
        state.vertex_to_star_inradii[v] = sorted(
            (
                state.facet_idx_to_inradius[facet_idx]
                for facet_idx in state.vertex_to_facets_idx[v]
            )
        )

    # (2(8)) multimap
    for vertex_idx in vertices_modified:
        state.multimap[vertex_idx] = new_multimap[vertex_idx]

    # (2(9)) multimap_vertex_to_facets
    # It must be recomputed for each vertex that had its star modified.
    for vertex_idx in vertices_modified:
        state.multimap_vertex_to_facets[vertex_idx] = frozenset().union(
            *[vertex_to_facets_codomain[w] for w in state.multimap[vertex_idx]]
        )

    # (3(10)) & (3(11)) vertex_origin_below_new_star & vertex_satisfy_simplex_condition
    # vertex_origin_below_new_star must be recomputed for each vertex that had its star modified (i.e.,
    # strict neighbors of vertex_to_delete), but vertex_satisfy_simplex_condition for also their neighbors (i.e.,
    # strict double neighbors). For simplicity, we update both in the double star.
    # Take the neighbors of each neighbors of "vertex_to_delete".
    strict_double_neighbors = [
        state.vertex_to_strict_neighbors[vertex_idx] for vertex_idx in vertices_modified
    ] + [vertices_modified]
    # Take the union of the neighbors.
    strict_double_neighbors = list(_union_of_lists(strict_double_neighbors))
    # Update the fields vertex_origin_below_new_star & vertex_satisfy_simplex_condition
    for vertex_idx in strict_double_neighbors:
        vertex_coords = initial_points[vertex_idx]
        strict_neighbors_idx = state.vertex_to_strict_neighbors[vertex_idx]
        strict_neighbors_coords = initial_points[strict_neighbors_idx]

        # (3(10)) vertex_origin_below_new_star
        (
            state.vertex_origin_below_new_star[vertex_idx],
            facets_old_star_ordered,
            facets_new_star_ordered,
        ) = _star_filling(
            vertex_idx=vertex_idx,
            vertex_coords=vertex_coords,
            strict_neighbors_idx=strict_neighbors_idx,
            strict_neighbors_coords=strict_neighbors_coords,
        )

        # (3(11)) vertex_satisfy_simplex_condition
        state.vertex_satisfy_simplex_condition[vertex_idx], _ = (
            _check_simplex_condition(
                multimap=state.multimap,
                multimap_vertex_to_facets=state.multimap_vertex_to_facets,
                vertex_to_delete=vertex_idx,
                strict_neighbors_idx=strict_neighbors_idx,
                facets_new_star_ordered=facets_new_star_ordered,
                idx_to_facets_codomain=idx_to_facets_codomain,
                st_codomain=st_codomain,
                return_first_found_multimap=True,
            )
        )

        # (3(12)) vertex_satisfy_lipschitz_criterion
        state.vertex_satisfy_lipschitz_criterion[vertex_idx] = _check_planner_condition(
            state_planner_condition=state.planner_condition,
            locations=locations,
            initial_points=initial_points,
            domain_facets=facets_new_star_ordered,
            tr_codomain=tr_codomain,
            lipschitz_constant=lipschitz_constant,
        )

    # (2(8)) multimap
    del state.multimap[vertex_to_delete]

    # (2(9)) multimap_vertex_to_facets
    del state.multimap_vertex_to_facets[vertex_to_delete]


def _star_filling(
    vertex_idx: int,
    vertex_coords: np.ndarray,
    strict_neighbors_idx: list[int],
    strict_neighbors_coords: np.ndarray,
) -> (bool, list[list[int]], list[list[int]]):
    """
    Remove a vertex (vertex_idx) and re-triangulate its star, via the computation of a convex hull.
    Two sets of points are considered: the cone from the strict neighbors of v (cone_strict_coords), and the cone
    from the neighbors including v (cone_complete_coords). In both cases, the cone is obtained by adding the antipodal
    point, and taking its convex hull. We point out that both cones may contain three kinds of facets: those included
    in the (geometric realization of the) star of the vertex, those containing the antipodal points, and other facets,
    caused by the potential non-convexity of the star. These last facets may not be part of the initial triangulation.

    Note: deleting a vertex may produce facets of lower aspect (inradius here).

    Input:
        vertex_idx: Index of the vertex in the initial triangulation.
        vertex_coords: Its coordinates.
        strict_neighbors_idx: Indices of the strict neighbors of the vertex in the initial triangulation.
        strict_neighbors_coords: Their coordinates.

    Output:
        origin_below_new_star: Whether the new star has the origin below.
        facets_old_star_ordered: Facets of the old star (i.e., facets containing vertex_idx) wrt the initial indices.
        facets_new_star_ordered: Facets of the new star wrt the initial indices.

    Mains steps:
    (1) Build the strict and complete cone.
        (1.1) Define the sets of points.
        (1.2) Compute both convex hulls.
    (2) Get facets of the star in both cones.
        (2.1) Get facets of the new star.
        (2.2) Get facets of the old star.
    (3) Check whether origin lies under the facets of the new star.
    (4) Convert back to initial indices.

    """
    # (1) Build the strict and complete cone.
    # (1.1) Define the sets of points.
    cone_strict_coords = np.vstack(
        (strict_neighbors_coords, -vertex_coords.reshape(1, -1))
    )
    cone_complete_coords = np.vstack((cone_strict_coords, vertex_coords.reshape(1, -1)))

    # (1.2) Compute both convex hulls.
    hull_strict = ConvexHull(
        cone_strict_coords, incremental=False, qhull_options=QHULL_OPTIONS
    )
    hull_complete = ConvexHull(
        cone_complete_coords, incremental=False, qhull_options=QHULL_OPTIONS
    )

    # (2) Get facets of the star in both cones.
    # (2.1) Get facets of the new star. That is, from the facets of the strict cone, discard those already contained in
    # the complete cone. This includes the cofacets of the antipodal point, but also certain facets triangulating the
    # convex hull of the star (these are present when the star is not convex).
    # In order to compare both hulls, the facets must be ordered, since their internal order may differ.
    cone_complete_facets_ordered = [sorted(facet) for facet in hull_complete.simplices]
    cone_strict_facets_ordered = [sorted(facet) for facet in hull_strict.simplices]
    new_star_facets_idx = [
        facet_idx
        for facet_idx, facet in enumerate(cone_strict_facets_ordered)
        if facet not in cone_complete_facets_ordered
    ]

    # (2.2) Get facets of the old star.
    # Alternatively, this can be obtained from the initial convex hull. Nevertheless, computing it again allows for a
    # sanity check (that both triangulations of stars coincide) later (when removing these faces).
    vertex_new_idx = len(cone_complete_coords) - 1  # The vertex has been appended last
    old_star_facets_idx = [
        facet_idx
        for facet_idx, facet in enumerate(cone_complete_facets_ordered)
        if vertex_new_idx in facet
    ]

    # (3) Check whether origin lies under the facets of the new star.
    origin = np.zeros(len(vertex_coords))
    origin_below_new_star = np.all(
        np.dot(hull_strict.equations[new_star_facets_idx, :-1], origin)
        + hull_strict.equations[new_star_facets_idx, -1]
        <= TOL_ORIGIN_IN_HULL
    )

    # (4) Convert back to initial indices.
    # The strict neighbors have been added first, then the antipodal point then the vertex itself.
    new_to_old_idx = np.hstack((strict_neighbors_idx, [None, vertex_idx]))
    facets_new_star_ordered = [
        tuple(sorted(new_to_old_idx[hull_strict.simplices[facet_idx]]))
        for facet_idx in new_star_facets_idx
    ]
    facets_old_star_ordered = [
        tuple(sorted(new_to_old_idx[hull_complete.simplices[facet_idx]]))
        for facet_idx in old_star_facets_idx
    ]
    return origin_below_new_star, facets_old_star_ordered, facets_new_star_ordered


# @profile
def _check_simplex_condition(
    multimap: dict[int, frozenset[int]],
    multimap_vertex_to_facets,
    vertex_to_delete: int,
    strict_neighbors_idx: list[int],
    facets_new_star_ordered: list[list[int]],
    idx_to_facets_codomain: list[frozenset[int]],
    st_codomain: "SimplexTree",
    return_first_found_multimap: bool = True,
) -> tuple[bool, dict[int, frozenset[int]]]:
    """
    Check whether the vertex "vertex_to_delete" can be removed from the sphere triangulation, through the simplex
    condition.
    """
    # (0) Special case: if all the star is a simplex of the codomain.
    neighbors_vtx_included = [vertex_to_delete] + list(strict_neighbors_idx)
    potential_simplex = list(
        set().union(*[multimap[v] for v in neighbors_vtx_included])
    )
    if st_codomain.find(potential_simplex):
        return True, {v: multimap[v] for v in neighbors_vtx_included}

    # (1) Define vertex_to_new_facets
    # A dict that associates each strict neighbor of "vertex_to_delete" to the list of (indices of) facets that contain
    # it, in the new triangulation of the star. The new facets are indexed by they order in "facets_new_star_ordered",
    # i.e., they are parsed through range(len(facets_new_star_ordered)).
    vertex_to_new_facets = {v: [] for v in strict_neighbors_idx}
    for facet_idx, facet in enumerate(facets_new_star_ordered):
        for v in facet:
            if v in vertex_to_new_facets:
                vertex_to_new_facets[v].append(facet_idx)

    # (2) Find maximal admissible labeled (codomain) simplices for each (domain) new facet.
    # These simplices are built on top of the images of the facet. In addition, they are labeled by a subset of
    # images of "vertex_to_delete", such that the _union_of_lists of both sets is still a simplex of the codomain.
    # Thus, the labeled simplices are pairs. Last, we consider the "maximal" labeled simplices with respect to the
    # partial order of inclusion of both coordinates.
    # (2.1) Associates each new facet to the image of its vertices through the simplicial multimap.
    new_facet_idx_to_image = {
        idx: set().union(*(multimap[v] for v in facet))
        for idx, facet in enumerate(facets_new_star_ordered)
    }

    # (2.2) For each (domain) new facet, find admissible labeled (codomain) simplices.
    # These are the simplices in the image of the new facet via the simplicial multimap.
    # In addition, we label the image simplices by certain images of "vertex_to_delete".
    new_facet_idx_to_simplices_labeled = {
        idx: set() for idx in range(len(facets_new_star_ordered))
    }
    # Iterate over each codomain facet into which vertex_to_delete maps.
    for facet_codomain_idx in multimap_vertex_to_facets.get(vertex_to_delete, []):
        for idx, facet in enumerate(facets_new_star_ordered):
            # Check if each vertex in the facet lands in the given codomain facet.
            if all(
                facet_codomain_idx in multimap_vertex_to_facets.get(v, set())
                for v in facet
            ):
                # Label: the images of vertex_to_delete that also lie in the codomain facet.
                label = frozenset(
                    w
                    for w in multimap[vertex_to_delete]
                    if w in idx_to_facets_codomain[facet_codomain_idx]
                )
                # Intersection of the image of the facet with the codomain facet.
                simplex = frozenset(
                    new_facet_idx_to_image[idx].intersection(
                        idx_to_facets_codomain[facet_codomain_idx]
                    )
                )
                new_facet_idx_to_simplices_labeled[idx].add((simplex, label))

    # (2.3) For each facet, keep only the maximal pairs (with respect to inclusion).
    for idx in new_facet_idx_to_simplices_labeled:
        new_facet_idx_to_simplices_labeled[idx] = _maximal_elements_inclusion_pairs(
            new_facet_idx_to_simplices_labeled[idx]
        )

    # (3) Get admissible gluing of image simplices.
    # (3.1) Build a list where each entry corresponds to the list of (simplex, label) for a facet.
    facets_simplices = [
        list(new_facet_idx_to_simplices_labeled[idx])
        for idx in range(len(facets_new_star_ordered))
    ]

    # (3.2) Instead of taking the full Cartesian product, use recursive backtracking.
    def backtrack(index, current_tuple, current_label):
        # Base case: we've chosen a candidate for every facet.
        if index == len(facets_simplices):
            yield [simp for simp, lbl in current_tuple]
            return
        # Try each candidate for the current facet.
        for simplex, label in facets_simplices[index]:
            new_label = label if current_label is None else (current_label & label)
            # Prune this branch if the intersection of labels is empty.
            if not new_label:
                continue
            yield from backtrack(
                index + 1, current_tuple + [(simplex, label)], new_label
            )

    # (4) Get all new multimaps.
    # (4.1) Parse all the admissible tuples of simplices (those that can be glued).
    new_multimaps = []
    for admissible_tuple in backtrack(0, [], None):
        # Build new_multimap.
        new_multimap = {}
        valid = True
        for v in strict_neighbors_idx:
            candidate = multimap[v].copy()
            for facet_idx in vertex_to_new_facets[v]:
                candidate &= admissible_tuple[facet_idx]
                # candidate &= multimap[vertex_to_delete]  # HERE, new line
                if not candidate:
                    valid = False
                    break
            if not candidate:
                valid = False
                break
            new_multimap[v] = candidate
        if valid:
            # Process or update best_multimap on the fly.
            new_multimaps.append(new_multimap)
            if return_first_found_multimap:
                best_multimap = {v: set(s) for v, s in new_multimap.items()}
                return True, best_multimap

    # (4.2) Select a new multimap with larger image (wrt the cardinal),  if any exist; otherwise, return False.
    if not new_multimaps:
        return False, None
    else:
        best_multimap = max(
            new_multimaps, key=lambda mm: sum(len(s) for s in mm.values())
        )
        # Convert each set back to a list if needed.
        best_multimap = {v: set(s) for v, s in best_multimap.items()}
        return True, best_multimap


def _check_planner_condition(
    state_planner_condition: dict[tuple[int, ...], bool],
    locations,
    initial_points: np.ndarray,
    domain_facets: np.ndarray,
    tr_codomain,  #: TriangulationSphere | TriangulationBall | TriangulationCW,
    lipschitz_constant: float,
) -> bool:
    satisfy = True
    for facet in domain_facets:
        # Find whether the planner condition has already been computed.
        facet_tup = tuple(sorted(facet))
        if facet_tup in state_planner_condition:
            facet_satisfy = state_planner_condition[facet_tup]
            satisfy = satisfy and facet_satisfy
        # Otherwise, compute it from scratch, and save it at the end.
        else:
            # Compute pairwise geodesic distances (on the sphere).
            facet_verts = [initial_points[v] for v in facet]
            facet_lengths = squareform(pdist(facet_verts, metric="euclidean"))
            facet_lengths = 2 * np.arcsin(np.clip(facet_lengths / 2, 0.0, 1.0))
            # Check criterion on the triangulation.
            facet_locs = [locations[v] for v in facet]
            facet_satisfy, _ = tr_codomain.equiconnecting_map_domain(
                locations=facet_locs,
                pairwise_distances=facet_lengths,
                lipschitz_constant=lipschitz_constant,
            )
            satisfy = satisfy and facet_satisfy
            # Save the planner condition.
            state_planner_condition[facet_tup] = facet_satisfy
    return satisfy


def _maximal_elements_inclusion_pairs(list_of_pairs):
    """
    Optimized: Given a set of pairs (simplex, label) (both are frozen sets), returns only the maximal pairs with
    respect to inclusion. We first sort the pairs by the cardinal of simplex and label to prune comparisons.
    """
    pairs_list = list(list_of_pairs)
    # Sort by size of simplex and label (smaller sets come first).
    pairs_list.sort(key=lambda pair: (len(pair[0]), len(pair[1])))
    maximal = []
    n = len(pairs_list)
    for i in range(n):
        s, l = pairs_list[i]
        dominated = False
        # Only check pairs that come later (cardinal of simplex and label are larger or equal).
        for j in range(i + 1, n):
            s2, l2 = pairs_list[j]
            if s.issubset(s2) and l.issubset(l2):
                dominated = True
                break
        if not dominated:
            maximal.append((s, l))
    return set(maximal)


def _union_of_lists(lists):
    union_elements = set()
    for lst in lists:
        union_elements |= set(lst)  # Union
    return union_elements


def _intersection_of_lists(lists):
    common_elements = set(lists[0])
    for lst in lists[1:]:
        common_elements &= set(lst)  # Intersection
    return common_elements


def _intersection_is_nonempty(lists):
    common_elements = set(lists[0])
    for lst in lists[1:]:
        common_elements &= set(lst)  # Intersection
        if not common_elements:
            return False
    return True
