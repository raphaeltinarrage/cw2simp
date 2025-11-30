"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/triangulations.py

------------------------------------------------------------------------------------------------------------------------

This module gathers the three classes of triangulations (TriangulationSphere, TriangulationBall, TriangulationCW), i.e.,
the data of a simplicial complex embedded in a Euclidean space, together with an implementation of its location map (a
function that projects points of the ambient space on it, and return the barycentric coordinates). Although the three
classes share a common structure, we have kept them separate to distinguish their specific features.

Each triangulation objet contains at least the attributes:
    st (gudhi.SimplexTree): The simplicial complex.
    dimension (int): The dimension of the simplicial complex.
    facets (np.ndarray or list of lists): The facets (maximal simplices) of the complex, for faster access.
and the methods:
    point_location: take a point of the domain, and returns a dict containing "simplex" (a simplex to which the point
        belongs) and "bary_coords" (its barycentric coordinates wrt this simplex).
    equiconnecting_map: take two points on the domain, check whether the pair is admissible, and return a path between
        them.

------------------------------------------------------------------------------------------------------------------------

To do:
    - Study the impact of the different tolerances and hyperparameters.
    - Modify "parameter_intermediary_norm_push" and "parameter_intermediary_duration_push" in accordance with
        "BALL_RADIUS_INNER_LAYER".
    - Tentative "offset_infinity" in "TriangulationSphere.circular_path". Find the best choice.
    - Replace "np.isclose()" with "abs()<".
    - Perform location in sphere through gnomonic projection (instead of stereographic). Potentially faster.
    - Modify "TriangulationSphere.circular_path" to accept locations and use it in "TriangulationBall.circular_path".
    - Add "norm_spc" in "LocationBall". Would potentially speed avoid repeated computations.
    - Write an "equiconnecting_map_domain" for "TriangulationSphere" that takes into account a Lipschitz constant.
    - Say "radial normalization" instead of "apothem normalization".
    - In "TriangulationSphere.circular_path", handle better the points close to a ridge (t_out may be zero).
    - In "TriangulationBall._pull_to_origin", the line "piece.length_in_space = norm_spc - end_cpx_norm" should account
        for the radial normalization.
    - In "TriangulationBall", improve the planner condition in "equiconnecting_map_domain_carrier" and
        "equiconnecting_map_domain_boundary". Using variations of the lemma, one could obtain coarser results.
    - Improve "TriangulationBall.location_complex_to_full". To identify facet index from the sector, one could store a
        dictionary "facet_to_idx".
    - In "TriangulationCW", make "equiconnecting_map", "equiconnecting_map_domain" and "equiconnecting_map_domain_1cell"
        clearer.
    - In "TriangulationCW.equiconnecting_map", make sure that paths in the inner ball are not pushed.
    - Make jump-and-walk an independent function; currently in "TriangulationSphere.point_location" and "circular_path".
    - Write proper docstring for "parameter_intermediary_duration_push", "TriangulationBall.sample_on_path_location",
        "TriangulationBall.equiconnecting_map_domain_carrier", "TriangulationBall.equiconnecting_map_domain_boundary"

------------------------------------------------------------------------------------------------------------------------

Constants:
    _TWO_PI
    _TWO_PI_OVER_3
    _FOUR_PI_OVER_3
    SPHERE_TOL_LOCATION
    SPHERE_TOL_ABOVE_HYPERPLANE
    BALL_TOL_LOCATION
    BALL_TOL_ANTIPODAL
    BALL_TOL_BARYCENTRICS
    CW_TOL_LOCATION
    SPHERE_OFFSET_GNOMONIC
    BALL_RADIUS_INNER_LAYER
    BALL_OFFSET_BOUNDARY
    BALL_OFFSET_INNER_DISK
    CW_RADIUS_HOMOTOPY_CONE

Functions:
    sample_on_path
    parameter_interpolation_arc_segment
    parameter_intermediary_norm
    parameter_intermediary_norm_push
    parameter_intermediary_duration_push

Dataclasses:
    PointInManifold
    PointInComplex
    PointInSpace
    PointTangent
    Location
    LocationSphere
    LocationBall
    LocationBallComplex
    LocationCW
    LinearPathSphere
    LinearPathBall
    Triangulation
        domain
        equiconnecting_map
        equiconnecting_map_domain
        facets
        parent
        point_location
        st

Classes:
    TriangulationSphere
        Initialization:
            __init__
        Utils:
            apothem_from_facet
            facet_to_index
            _above_hyperplane
            _basis_tangent_space_sphere
            to_triangulation
        Point location:
            domain
            point_location
            _stereographic_projection
            _barycentric_coordinates_stereographic
        Circular path:
            circular_path
            _gnomonic_projection
            _inverse_gnomonic_projection
            _linear_path_between_points_in_facet
        Equiconnecting map:
            equiconnecting_map
            location_complex_to_full

    TriangulationBall
        Initialization:
            __init__
            _triangulate_ball_from_sphere
        Utils:
            sample_on_path_location
            scale_location
            _barycentrics_from_sector
            to_triangulation
        Point location:
            domain
            point_location
            _point_location_1ball
            _point_location_in_facet
            _linear_path_between_locations
            _change_location_facet
        Circular path:
            circular_path
            _split_linear_path_in_sector
        Ray-arc-climb path:
            path_ray_arc_climb
            _get_representative_loc
            _get_inner_loc
            _push_from_origin
            _pull_to_origin
            equiconnecting_path
        Equiconnecting map:
            equiconnecting_map
        Lift locations:
            location_complex_to_full
            simplex_to_facet_and_sector_idx
            simplex_to_sector_idx
            equiconnecting_map_domain_carrier
            equiconnecting_map_domain_boundary

    TriangulationCW
        Initialization:
            __init__
        Utils:
            _lift_location_to_ball
            _is_inner_vertex
            _quotient_out_location_ball
            to_triangulation
        Point location:
            domain
            point_location
        Equiconnecting map:
            equiconnecting_map
            _equiconnecting_map_1cell
            _loc_to_angle_1cell
            length_circular_path
            equiconnecting_map_domain
            equiconnecting_map_domain_1cell

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import sys
from dataclasses import dataclass
from collections import defaultdict

# import itertools
from typing import (
    Optional,
    Union,
    TypeAlias,
    Any,
    SupportsFloat,
    Callable,
)

# Third-party imports.
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import circmean
from gudhi.simplex_tree import SimplexTree

# Local imports.
from homology import get_facets_simplex_tree
from geometric_predicates import (
    identify_piece,
    barycentric_to_euclidean_coordinates,
    quotient_distance,
    intersection_ray_hyperplane,
    intersection_ray_line,
    intersection_line_hyperplane,
    intersection_line_simplex,
    euclidean_to_geodesic_distance,
    get_minimal_distance,
    get_mesh_ratio_sphere,
    project_onto_affine_subspace,
)
from spherical_delaunay import SphericalDelaunay
from utils import formatting_output

# # Profiling.
# from line_profiler import profile
# LINE_PROFILE = 1

""" Constants: Fixed values """

_TWO_PI = 2 * np.pi
_TWO_PI_OVER_3 = _TWO_PI / 3
_FOUR_PI_OVER_3 = 2 * _TWO_PI_OVER_3


""" Constants: Tolerances """
# Note that Python machine precision for float64 is about 2e-16 (check print(sys.float_info))


# Tolerance for zero distance in TriangulationSphere.
SPHERE_TOL_LOCATION: float = 1e-14
# In TriangulationSphere._above_hyperplane
SPHERE_TOL_ABOVE_HYPERPLANE: float = 1e-7
# Check zero or unit norm, or zero bary coords (in TriangulationBall.point_location, circular_path, _pull_to_origin)
BALL_TOL_LOCATION: float = 1e-14
#
BALL_TOL_ANTIPODAL = 1e-10
#
BALL_TOL_BARYCENTRICS = 1e-10
# Check zero bary coords (in TriangulationCW._quotient_out_location_ball, _interpolate_between_locations)
CW_TOL_LOCATION: float = 1e-14
# CW_TOL_LOCATION: float = 1e-12


def SPHERE_OFFSET_GNOMONIC(x: "PointInSpace", y: "PointInSpace") -> Optional[float]:
    # offset_infinity = None
    # TOL = 1e-10
    TOL = 1e-8
    z = (x + y) / np.linalg.norm(x + y)
    offset_infinity = min(np.dot(z, v) for v in [x, y]) * TOL
    offset_infinity = min(offset_infinity, TOL)  # Tentative value
    return offset_infinity


""" Constants: Hyperparameters """

# Radius of inner layer when triangulation the ball (in TriangulationBall._triangulate_ball_from_sphere)
BALL_RADIUS_INNER_LAYER: float = 0.5
# ...
BALL_OFFSET_BOUNDARY: float = 0.1
# ...
BALL_OFFSET_INNER_DISK: float = 0.1
# Parameter to define the homotopy equivalence between mapping cones (in TriangulationCW.point_location)
CW_RADIUS_HOMOTOPY_CONE: float = 0.9  # Previously 0.5


""" Types """

PointInManifold: TypeAlias = Any
PointInComplex: TypeAlias = np.ndarray
PointInSpace: TypeAlias = np.ndarray
PointTangent: TypeAlias = np.ndarray


@dataclass(slots=True, frozen=True)
class Location:
    simplex: Union[np.ndarray, list[int]]
    bary_coords: np.ndarray


@dataclass(slots=True, frozen=True)
class LocationSphere:
    apothem: float
    point_in_complex: PointInComplex
    point_in_space: PointInSpace
    facet_idx: int
    bary_coords: Optional[np.ndarray]

    def to_location(self, tr: "TriangulationSphere") -> Location:
        return Location(
            simplex=tr.facets[self.facet_idx],
            bary_coords=self.bary_coords,
        )


@dataclass(slots=True, frozen=True)
class LocationBall:
    apothem: float
    point_in_complex: PointInComplex
    point_in_space: PointInSpace
    facet_idx: int
    bary_coords: np.ndarray
    sector_idx: int

    def to_location(self, tr: "TriangulationBall") -> Location:
        return Location(
            simplex=tr.facets[self.facet_idx],
            bary_coords=self.bary_coords,
        )


@dataclass(slots=True, frozen=True)
class LocationBallComplex:
    simplex: Union[np.ndarray, list[int]]
    bary_coords: np.ndarray


@dataclass(slots=True, frozen=True)
class LocationCW:
    simplex: Union[np.ndarray, list[int]]
    bary_coords: np.ndarray

    def to_location(self) -> Location:
        return Location(
            simplex=self.simplex,
            bary_coords=self.bary_coords,
        )


@dataclass(slots=True, frozen=True)
class LinearPathSphere:
    """This class is restricted to paths that lie in a single facet."""

    start_loc: LocationSphere
    end_loc: LocationSphere
    facet_idx: int
    length_in_complex: float
    length_in_space: float


@dataclass(slots=True, frozen=False)
class LinearPathBall:
    """This class is not restricted to paths in a single facet. In particular, facet_idx and sector_idx are optional.
    The length_in_space is defined either when both points have equal norm or lie on the same ray.
    """

    start_loc: LocationBall
    end_loc: LocationBall
    length_in_complex: float
    length_in_space: Optional[float]
    facet_idx: Optional[int]
    sector_idx: Optional[int]


""" Functions """


def sample_on_path(
    path: list[Union[LinearPathSphere, LinearPathBall]], t: float
) -> PointInComplex:
    """ """
    # durations = [piece.length_in_complex for piece in path]
    durations = [piece.length_in_space for piece in path]
    piece_idx, t_piece = identify_piece(durations, t)
    x = path[piece_idx].start_loc.point_in_complex
    y = path[piece_idx].end_loc.point_in_complex
    z: PointInComplex = (1 - t_piece) * x + t_piece * y
    return z


def parameter_interpolation_arc_segment(x_norm: float) -> float:
    s = (
        x_norm - (BALL_RADIUS_INNER_LAYER - BALL_OFFSET_INNER_DISK)
    ) / BALL_OFFSET_INNER_DISK
    s = np.clip(s, 0.0, 1.0)
    return s


def parameter_intermediary_norm(
    norm_min: SupportsFloat, norm_max: SupportsFloat
) -> float:
    """Compute the interpolation parameter "s" for the intermediary norm delta."""
    norm_min, norm_max = float(norm_min), float(norm_max)
    s = (norm_max - BALL_RADIUS_INNER_LAYER) / (1 - BALL_RADIUS_INNER_LAYER)
    s = np.clip(s, 0.0, 1.0)
    intermediary_norm = (1 - s) * norm_min + s * norm_max
    intermediary_norm = np.clip(intermediary_norm, norm_min, norm_max)
    return intermediary_norm


def parameter_intermediary_norm_push(norm_intermediary, circular_length):
    """
    Parameters norm_intermediary in [0, 1], circular_length in [0, pi]. We normalize  circular_length/pi.
    For rho_in not equal to 1/2, as in our current implementation, it should be multiplied by (1-rho_in)/rho_in.
    """
    # Sanity check: parameters must belong to correct intervals.
    if not (0.0 <= norm_intermediary <= 1.0):
        raise ValueError(
            f"In parameter_intermediary_norm_push, norm_intermediary not in [0, 1]: {norm_intermediary}."
        )
    if not (0.0 <= circular_length <= np.pi):
        raise ValueError(
            f"In parameter_intermediary_norm_push, circular_length not in [0, pi]: {circular_length}."
        )
    # Special case: zero circular length (points are identical).
    if circular_length == 0.0:
        return norm_intermediary
    # Compute normalized circular length.
    circular_length = circular_length / np.pi
    # Interpolate.
    s = 2 * (1 - norm_intermediary) / circular_length - 1
    s = np.clip(s, 0.0, 1.0)
    norm_intermediary_pushed = (1 - s) * 1.0 + s * norm_intermediary
    return norm_intermediary_pushed


def parameter_intermediary_duration_push(norm1, norm_intermediary, circular_length):
    """..."""
    # Compute normalized circular length.
    circular_length = circular_length / np.pi
    # Interpolate.
    if circular_length == 0.0:
        arc_pushed_param = 1.0
        arc_pushed_duration = circular_length
    else:
        arc_pushed_param = 2 * (1 - norm_intermediary) / circular_length
        arc_pushed_param = np.clip(arc_pushed_param, 0.0, 1.0)
        arc_pushed_duration = (
            1 - arc_pushed_param
        ) * norm1 + arc_pushed_param * circular_length
    return arc_pushed_param, arc_pushed_duration


""" Classes """


@dataclass(slots=True, frozen=True)
class Triangulation:
    """
    Class representing the data of a triangulation X -> |K|, where X is a topological space and K a geometric simplicial
    complex. It is an object on which cells can be glued via "tr_base" of TriangulationCW.

    It contains at least the following mandatory attributes:
        - st (gudhi.SimplexTree): A simplicial complex representing the underlying space.
        - facets: The list of facets of the simplicial complex.
        - domain: A predicate
                    PointInSpace -> bool,
            representing the domain of the location map
                    X -> |K|.
        - point_location: A map
                    np.ndarray -> Location,
            representing the location
                    map X -> |K|.
        - equiconnecting_map: A map
                    [PointInSpace, PointInSpace, float] -> PointInSpace,
            representing the equiconnecting map
                    X x X x [0,1] -> X.
        - equiconnecting_map_domain: A predicate
                    (PointInSpace, PointInSpace, float) -> bool,
            representing the domain of the equiconnecting map.
    """

    parent: Optional[
        Union["TriangulationSphere", "TriangulationBall", "TriangulationCW"]
    ]
    st: SimplexTree
    facets: Optional[list[list[int]]]
    domain: Callable[[PointInSpace], bool]
    point_location: Callable[[PointInSpace], Location]
    equiconnecting_map: Callable[[Location, Location, SupportsFloat], PointInSpace]
    equiconnecting_map_domain: Callable[
        [Location, Location, SupportsFloat], tuple[bool, list[list[int]]]
    ]


class TriangulationSphere:
    """
    Class representing a triangulation of a sphere, seen as a spherical simplicial complex. Note that this triangulation
    can be seen as an abstract complex (combinatorial, as encoded in "st"), as a geometric complex (embedded linearly in
    the ambient space, as the facets are encoded in "equation"), or as a spherical complex (subset of the sphere, built
    out of geodesic simplices, encoded implicitly through "vertices").

    The vertices are indexed by they order in the array "vertices", and the facets by their order in the aray "facets".
    In addition, the attribute "facets_neighbors" allows for a faster walk on the triangulation (during point location),
    and "equations" for a faster testing of the position of the origin wrt the facets.

    The class is initialized from the argument "input_data" which is either:
        A specific sampling of points ("random", "standard_simplex", "evenly_spaced"),
        A given set of points, or
        A given SphericalDelaunay object.
    See the docstring of TriangulationSphere.__init__ for details.

    The point location is performed through Jump-and-Walk on the sphere, linearizing the triangulation on the tangent
    space via stereographic projection (see docstring of TriangulationSphere.point_location). This way, we convert the
    problem of location in a spherical triangulation to that of a Euclidean triangulation. The correctness of this
    approach is ensured by a lemma. For 0-dimensional spheres, point location is not needed and not implemented. In this
    case, the optional attributes "facets_neighbors", "equations", "kdt", and "vertex_to_facets" are None‑valued.

    Different from the class TriangulationBall, the method "TriangulationSphere.distance_to_link" is not specifically
    optimized, and implemented mainly for illustrations.

    Attributes:
        st (gudhi.SimplexTree): The simplicial complex.
        dimension (int): The dimension of the simplicial complex.
        vertices (np.ndarray): The coordinates of vertices of the triangulation.
        facets (np.ndarray): The facets (maximal simplices) of the complex (they all have the same dimension).
        facets_neighbors (np.ndarray, optional): The neighbors of each facet. Following Qhull's convention, the ith
            neighboring facet is that opposite to the ith vertex of the facet.
        equations (np.ndarray, optional): The equations of the hyperplanes defining the facets, as in Qhull.
        kdt (scipy.spatial.cKDTree, optional): A kd-tree for fast nearest-neighbor lookup.
        vertex_to_facets (dict, optional): A dictionary mapping each vertex to the indices of facets that contain it.
            Defined only for positive-dimensional spheres.

    Methods:
        __init__: Initializes the triangulation of the sphere.
        point_location: Implements the point location in the spherical simplicial complex.
        _above_hyperplane (static): Checks whether a point lies above a hyperplane.
        _basis_tangent_space_sphere (static): Computes an orthonormal basis for the tangent space of the sphere.
        _stereographic_projection (static): Computes the stereographic projection of a point onto a given tangent space.
        _barycentric_coordinates_stereographic (static): Computes the barycentric coordinates of a point wrt a simplex
            after stereographic projection above the point.
    """

    __slots__ = (
        "st",
        "dimension",
        "vertices",
        "facets",
        "facets_neighbors",
        "equations",
        "kdt",
        "vertex_to_facets",
    )

    st: SimplexTree
    dimension: int
    vertices: np.ndarray
    facets: np.ndarray
    facets_neighbors: Optional[np.ndarray]
    equations: Optional[np.ndarray]
    kdt: Optional[cKDTree]
    vertex_to_facets: Optional[dict[int, list[int]]]

    # --- Initialization -----------------------------------------------------------------------------------------------

    def __init__(
        self,
        input_data: str | np.ndarray | SphericalDelaunay = "standard_simplex",
        dimension: Optional[int] = None,
        nb_points: Optional[int] = None,
        subdivide: Optional[int] = None,
        method_subdivision: str = "centroid",
        verbose: bool = False,
    ) -> None:
        """
        Creates the object from a specified "input_data":
            If it is a string ("standard_simplex", "random", "evenly_spaced"), we first sample a specific set of points
                on the sphere, from which a spherical Delaunay triangulation is built. In this case, the argument
                "dimension" is required. For "random" and "evenly_spaced", the argument "nb_points" is required.
            If it is a set of points (np.ndarray), the spherical Delaunay triangulation is directly built.
            If it is a SphericalDelaunay object, data are extracted from it and directly inserted into the object.

        In addition, in the first two cases, the arguments "subdivide" (number of subdivision) and "method_subdivision"
        (type of Steiner points) allow to apply refinements to the triangulation.

        In all the cases, it is checked that the origin belongs to the convex hull (it is a required assumption).
        Moreover, a sanity checks a performed on Qhull output (no hidden points, no small edges, no sliver simplices).

        Main steps:
            (1) Special case: If the sphere has dimension 0, define the attributes directly.
            (2) If the sphere has positive dimension, compute a spherical Delaunay triangulation via Qhull.
                (2.1) Build the spherical Delaunay triangulation from a set of points.
                (2.2) Define a triangulation from a given convex hull.
                (2.3) Initialize the attributes.

        Parameters:
            input_data (str, np.ndarray, or SphericalDelaunay): Specifies the input data for the triangulation.
                "standard_simplex": Use the standard simplex vertices.
                "random": Generate random points on the sphere.
                "evenly_spaced": Generate evenly spaced points on the sphere.
                np.ndarray: A custom set of points.
                SphericalDelaunay: A precomputed spherical Delaunay triangulation.
            dimension (int, optional): The dimension of the sphere. Required for "standard_simplex", "random", and
                "evenly_spaced" input types.
            nb_points (int, optional): Number of points to generate for "random" or "evenly_spaced" input types.
            subdivide (int, optional): Number of times to subdivide the triangulation.
            method_subdivision (str, optional): Method for subdivision. Options are "centroid", "edgewise",
                "barycentric", "circumcenter", and "minicenter". Default is "centroid".
            verbose (bool, optional): If True, prints additional information during initialization.

        Raises:
            ValueError: If the input parameters is not recognized.
        """
        if verbose:
            sys.stdout.write(formatting_output("Triangulation of sphere"))
            sys.stdout.flush()

        # (1) Special case:  If the sphere has dimension 0, define the attributes directly.
        # The triangulation consists of two disconnected points.
        if dimension == 0:
            self.st = SimplexTree()
            for v in range(2):
                self.st.insert([v])
            self.dimension = 0
            self.vertices = np.array([[1], [-1]])
            self.facets = np.array([[0], [1]])

        # (2) If the sphere has positive dimension, compute a spherical Delaunay triangulation via Qhull.
        # The "input_data" can be either a string, a np.ndarray, or a SphericalDelaunay. We process them sequentially.
        else:
            if isinstance(input_data, str) or isinstance(input_data, np.ndarray):
                # (2.1) Build the spherical Delaunay triangulation from a set of points.
                input_data = SphericalDelaunay(
                    input_data,
                    dim_sphere=dimension,
                    nb_points=nb_points,
                    subdivide=subdivide,
                    method_subdivision=method_subdivision,
                    incremental=subdivide is not None,
                    checks=(),
                )
                # Free resources.
                if subdivide is not None:
                    input_data.close()
            if isinstance(input_data, SphericalDelaunay):
                # (2.2) Define a triangulation from a given convex hull.
                # Sanity check (origin in hull, presence of close points or degenerate simplices).
                input_data.sanity_check(checks=("all",))
                # Build the simplicial complex.
                st = SimplexTree()
                st.insert_batch(
                    input_data.hull.simplices.T,
                    np.zeros(len(input_data.hull.simplices)),
                )
                # Build the dict that associates each vertex to its maximal cofaces.
                vertex_to_facets = {
                    v: list() for v in range(len(input_data.hull.points))
                }
                for facet_idx, facet in enumerate(input_data.hull.simplices):
                    for v in facet:
                        vertex_to_facets[v].append(facet_idx)
                # (2.3) Initialize the attributes.
                self.st = st
                self.dimension = input_data.hull.points.shape[1] - 1
                self.vertices = input_data.hull.points
                self.facets = input_data.hull.simplices
                self.facets_neighbors = input_data.hull.neighbors
                self.equations = input_data.hull.equations
                self.kdt = cKDTree(input_data.hull.points)
                self.vertex_to_facets = vertex_to_facets
            else:
                # Error if neither of the cases above (which amounts to checking the last case).
                raise ValueError(
                    f"In TriangulationSphere, not expected type: {type(input_data)}."
                )
        # Print information.
        if verbose:
            # Print combinatorial information.
            dim = self.st.dimension()
            msg = (
                f"Dim/Verts/Facets/Splx = {dim}/{self.st.num_vertices()}/{len(self.facets)}"
                f"/{self.st.num_simplices()}. "
            )
            sys.stdout.write(msg)
            sys.stdout.flush()
            # Print geometric information (flush later, in case the computation takes time).
            min_dist = get_minimal_distance(self.kdt, spherical=True) if dim > 0 else 2
            mesh_ratio = get_mesh_ratio_sphere(self.kdt) if dim > 0 else 1
            msg = f"Min dist {min_dist:.1e}. Mesh ratio {mesh_ratio:.1e}.\n"
            sys.stdout.write(msg)
            sys.stdout.flush()

    # --- Utils --------------------------------------------------------------------------------------------------------

    sample_on_path = staticmethod(sample_on_path)

    def apothem_from_facet(self, x: PointInSpace, facet_idx: int) -> float:
        """Computes the apothem of the point x wrt the facet of given index. The point must have unit norm."""
        apothem = intersection_ray_hyperplane(x, self.equations[facet_idx])
        return apothem

    def facet_to_index(self, facet: list[int]) -> int:
        """Returns the index of a given facet. We find it with a trick: the only facet index that is present in all its
        vertices' cofacets (using self.vertex_to_facets). This allows to avoid pre-defining a dictionary.
        """
        indices_set = set(self.vertex_to_facets[facet[0]])
        for v in facet[1:]:
            indices_set.intersection_update(self.vertex_to_facets[v])
        # Sanity check: the intersection must contain exactly one element.
        if len(indices_set) != 1:
            raise ValueError(
                f"In TriangulationSphere.facet_to_index, could not find the index of facet {facet}."
            )
        return indices_set.pop()

    @staticmethod
    def _above_hyperplane(x: PointInSpace, equation: np.ndarray) -> bool:
        """Checks whether the point "x" lies above the hyperplane defined by "equations" (i.e., lies in the half-space
        not containing the origin)."""
        return np.dot(equation[:-1], x) + equation[-1] > -SPHERE_TOL_ABOVE_HYPERPLANE

    @staticmethod
    def _basis_tangent_space_sphere(x: PointInSpace) -> np.ndarray:
        """Computes an orthonormal basis for the tangent space  of the sphere at x using QR decomposition. The point x
        must have unit norm."""
        q, _ = np.linalg.qr(x.reshape(-1, 1), mode="complete")
        return q[:, 1:].T

    def to_triangulation(self) -> Triangulation:
        """Convert to a Triangulation object."""
        return Triangulation(
            parent=self,
            st=self.st,
            facets=self.facets,
            domain=self.domain,
            point_location=lambda x: self.point_location(x).to_location(self),
            equiconnecting_map=lambda x, y, t: self.equiconnecting_map(
                x, y, t
            ).to_location(self),
            equiconnecting_map_domain=lambda locations, pairwise_distances, lipschitz_constant: (
                True,
                [loc.simplex for loc in locations],
            ),
        )

    # --- Point location -----------------------------------------------------------------------------------------------

    def domain(self, x: PointInSpace, raise_error: bool = False) -> bool:
        """Checks whether the point x lies on the unit sphere (correct type, shape, and norm)."""
        # Verify type.
        if not isinstance(x, np.ndarray):
            if not raise_error:
                return False
            else:
                raise TypeError(
                    f"In TriangulationSphere.domain, expected numpy.ndarray, got {type(x).__name__}: {x}."
                )
        # Verify shape.
        if x.shape != (self.dimension + 1,):
            if not raise_error:
                return False
            else:
                raise ValueError(
                    f"In TriangulationSphere.domain, expected shape {(self.dimension + 1,)}, "
                    f"got {x.shape}: {x}."
                )
        # Verify norm.
        if abs(np.linalg.norm(x) - 1) > SPHERE_TOL_LOCATION:
            if not raise_error:
                return False
            else:
                raise ValueError(
                    f"In TriangulationSphere.domain, expected norm 1, got {np.linalg.norm(x)}: {x}."
                )
        return True

    # @profile
    def point_location(self, x: PointInSpace) -> LocationSphere:
        """
        Implement the point location in a spherical triangulation of S^{n-1}. More precisely, the simplicial complex,
        seen as a geometric complex, is a polyhedron K, linearly embedded in R^n, with vertices belonging to the sphere.
        One sees it as a spherical complex by projecting it on the sphere, via the radial projection. Equivalently,
        the associated spherical complex is that made of geodesic simplices from the input points.

        In our implementation, K is the convex hull of a finite subset of the sphere, but this function works for any
        polyhedron, as long as it contains the origin of the Euclidean space. As a matter of fact, the radial
        projection is well-defined (and is a homeomorphism) if and only if K contains the origin.

        The function takes a point x of S^{n-1} as an input, and seeks a simplex sigma of K such that x lies in its
        spherical realization. Equivalently, x lies in the radial projection of the geometric (Euclidean) realization of
        sigma. To do so, the simplices are lifted onto the tangent space of the sphere at x, and the point is localized
        in this triangulation of the ambient space. Note that there is a discrepancy between the projection of the
        spherical triangulation on the tangent space, and the Euclidean triangulation of the tangent space obtained
        from these vertices: the former is made of curved simplices, and the second one of (linear) convex hulls.
        However, one shows that, after stereographic projection of the spherical triangulation of the tangent space
        at x, x does not lie only in the projection of the corresponding spherical simplex, but also in its linear
        convex hull. That is, the location of x in the projected spherical triangulation is the same as that in its
        linearized version (this relies on the fact that the stereographic projecting is computed at x).

        In the linear triangulation of the tangent space, now seen as the ambient space, the location is performed via
        Jump-and-Walk. To initialize, note that one has to take care of not selecting a facet that lies on the other
        side of the sphere; thus, in Jump, we select a facet for which x lies above. In addition, Walk is performed
        by walking to the neighbor facet opposite to the vertex of most negative barycentric coordinates.

        Different from TriangulationBall.point_location and TriangulationCW.point_location, the returned simplex is
        always a facet of the sphere (with potentially some zero barycentric coordinates). This is a feature of the
        algorithm and do not have a specific meaning.

        When the sphere is 0-dimension, point location is not needed and not implemented.

        Main steps:
            (1) Check that the point is in domain (correct type, shape, and unit norm).
            (2) Jump: find an initial facet close to x.
                (2.1) Find the vertex closest to x.
                (2.2) Take the first cofacet of the vertex such that x lies above the facet.
            (3) Walk from facet to facet until finding one that contains x.
            (4) Find projection of x on the facet.
                (4.1) Compute apothem.
                (4.2) Sanity check: intersection point must belong to the affine subspace.
                (4.3) Sanity check: barycentric coordinates must be positive.
            (5) Save results.
                (5.1) Identify the minimal sub-simplex of the facet that contains the point.
                (5.2) Store results in a dictionary.

        Input:
            self (TriangulationSphere): A triangulation of the sphere, representing the simplicial complex K.
            x (np.ndarray of size (1xm)): The point to project.

        Output:
            Location: A dictionary containing:
                "simplex" (np.ndarray): A facet to which the projection point belongs (it can be on the boundary).
                "bary_coords" (np.ndarray): The barycentric coordinates of the point wrt this facet (some can be 0).
                "apothem" (np.floating): The distance from the origin to the projection of x onto the facet.
        """
        # (1) Check that the point is on the sphere.
        self.domain(x, raise_error=True)

        # (2) Jump: find an initial facet close to x.
        # (2.1) Find the vertex closest to x. Using kdtree is expected to be faster than a simple search with
        # np.linalg.norm, although this does not seem to be particularly significant here.
        _, closest_vertex = self.kdt.query(x)
        # (2.2) Take the first cofacet of the vertex such that x lies above the facet.
        # Such a facet exists since the convex hull contains the origin.
        for facet_idx in self.vertex_to_facets[closest_vertex]:
            if TriangulationSphere._above_hyperplane(x, self.equations[facet_idx]):
                break
        else:
            raise RuntimeError(
                f"In TriangulationSphere.point_location, Jump failed (no facet found with the point "
                f"above): {x}."
            )

        # (3) Walk from facet to facet until finding one that contains x.
        # Compute a basis for tangent space of the sphere at x, only once.
        x_basis = TriangulationSphere._basis_tangent_space_sphere(x)
        # Main loop. We impose at most N iterations, where N is the numer of facets. Otherwise, the algorithm is stuck.
        for it in range(len(self.facets)):
            # Project the facet on tangent space (via stereographic proj) and compute barycentric coordinates of x.
            bary_coords = TriangulationSphere._barycentric_coordinates_stereographic(
                x_basis, x, self.vertices[self.facets[facet_idx]]
            )
            # Check whether x projects inside the facet.
            if all(bary_coords >= -SPHERE_TOL_LOCATION):
                break
            else:
                # Walk to facet opposite to the vertex of most negative barycentric coordinates
                facet_idx = self.facets_neighbors[facet_idx][np.argmin(bary_coords)]
        else:
            raise RuntimeError(
                f"In TriangulationSphere.point_location, Walk failed (did not terminate after {it} iterations with "
                f"the hyperparameter {SPHERE_TOL_LOCATION})."
            )

        # (4) Find projection of x on the facet.
        # (4.1) Compute apothem.
        apothem = self.apothem_from_facet(x, facet_idx)
        x_cpx: PointInComplex = apothem * x
        # (4.2) Sanity check: intersection point must belong to the affine subspace.
        facet = self.facets[facet_idx]
        _, bary_coords = project_onto_affine_subspace(
            x_cpx, self.vertices[facet], check_in_subspace=True
        )

        # (5) Save results.
        loc = LocationSphere(
            apothem=apothem,
            point_in_complex=x_cpx,
            point_in_space=x,
            facet_idx=int(facet_idx),
            bary_coords=bary_coords,
        )
        return loc

    @staticmethod
    def _stereographic_projection(
        basis: np.ndarray, x: PointInSpace, y: PointInSpace
    ) -> PointTangent:
        """
        Computes the stereographic projection of a point y (on the unit sphere) onto the tangent space at x (also on the
        unit sphere) in R^n. The inputs are assumed to be unit numpy vectors, and not antipodal. The projected point is
        given through its coordinates in the tangent space specified in "basis".

        Put in equation, we seek the parameter t such that the line -x + t*(y+x) hits the tangent space {z | z·x = 1}.
        This is t = 1 / (1 + x·y). The solution is then written as z = t*y + (t-1)*x.

        Parameters:
            basis (np.ndarray): Orthonormal basis of the tangent space at x (the north pole).
            x (PointInSpace): The north pole (point of tangency) on the unit sphere.
            y (PointInSpace): The point on the unit sphere to project.

        Returns:
            PointTangent: The coordinates of the projected point in the tangent space.
        """
        # Find the stereographic projection in ambient space.
        t = 1.0 / (1.0 + np.dot(x, y))
        y_projection = t * y + (t - 1.0) * x
        # Express y_projection in the basis of tangent space.
        y_projection = basis @ y_projection
        return y_projection

    @staticmethod
    def _barycentric_coordinates_stereographic(
        basis: np.ndarray, x: PointInSpace, vertices: np.ndarray
    ) -> np.ndarray:
        """
        Computes the barycentric coordinates of the point x wrt the simplex defined by "vertices", after stereographic
        projection of both x and the simplex on the tangent space of the sphere at x.

        Parameters:
            basis (np.ndarray): Orthonormal basis of the tangent space at x.
            x (np.ndarray): The point on the sphere for which barycentric coordinates are computed.
            vertices (np.ndarray): The vertices of the simplex on the sphere.

        Returns:
            np.ndarray: The barycentric coordinates of x with respect to the simplex.
        """
        origin = np.zeros(len(x) - 1)
        # Project simplex vertices onto tangent space.
        vertices_in_tangent_space = np.array(
            [
                TriangulationSphere._stereographic_projection(basis, x, v)
                for v in vertices
            ]
        )
        # Compute barycentric coordinates in tangent space (the simplex is then full-dimensional).
        bary_coords = project_onto_affine_subspace(origin, vertices_in_tangent_space)[1]
        return bary_coords

    # --- Circular path ------------------------------------------------------------------------------------------------

    # @profile
    def circular_path(
        self,
        x: PointInSpace,
        y: PointInSpace,
        facet_idx: Optional[int] = None,
    ) -> list[LinearPathSphere]:
        """
        Draw a circular path between two points in the triangulated sphere. The output is a tuple (length, path), where
        "length" is the length of the path (which should be equal to the geodesic distance between the inputs), and a
        list "path" describing the path as a sequence of pieces. Each piece is a tuple (x_i, x_{i+1}, splx, length).
        Note that, because our choice of homeomorphism between the polyhedron and the Euclidean ball is the radial
        normalization, a sphere geodesic corresponds to a piecewise linear path in the Euclidean polyhedron.

        The algorithm works by lifting the triangulation on the tangent space at the geodesic midpoint z of x and y, via
        gnomonic projection (which maps geodesics to lines). Then, we perform a walk in this linearized triangulation to
        identify the intersections of the segment [x,y] with the ridges.

        Note that the gnomonic projection if only defined in the hemisphere centered at z. While x and y belong to it,
        the vertices of simplices that contain x or y might not. To avoid this issue, we use the parameter
        offset_infinity in TriangulationSphere._gnomonic_projection: it takes points away from z closer. However, this
        strategy may fail if the simplices considered contain the opposite point, -z.

        Strategy when points are too distant:
        If the angle between x and y is larger than pi/2, we split the path into two pieces, with the geodesic midpoint
        z as intermediary point.

        facet_idx: If provided, it is used as the facet index of the first point, to avoid recomputing point location.

        In the main loop, we use the stopping criterion
                if t_out >= 1.0:
                    break
        but one could have also considered
                if facet_idx_current == y_facet_idx:
                    break


        Main steps:
            (1) Convert inputs to locations if needed.
            (2) Special case: points are equal.
            (3) Initialize gnomonic projection.
                (3.1) Compute their geodesic midpoint.
                (3.2) Compute basis of tangent space at midpoint.
                (3.3) Compute gnomonic projections of x and y on tangent space at midpoint.
            (4) Walk on the triangulation in gnomonic projection.
                (4.1) Initialize.
                (4.2) Iterate while y_gno has not been reached.
                (4.3) Save the last piece of path (from last intersection point to y_gno).
            (5) Sanity check: lengths must be equal.

        Input:
            x (np.ndarray of size (1xm)): The first point on the sphere.
            y (np.ndarray of size (1xm)): The second point on the sphere.

        Output:
            length (float): The length of the path.
            path (list): A list of pieces describing the path. Each piece is a tuple (x_i, x_{i+1}, splx, length).
                x_i (np.ndarray of size (1xm)): The starting point of the piece.
                x_{i+1} (np.ndarray of size (1xm)): The ending point of the piece.
                splx (list[int] ): The simplex to which the piece belongs.
                length (float): The length of the piece (geodesic distance between x_i and x_{i+1}).
        """
        # Sanity check: points cannot be antipodal.
        if np.linalg.norm(x + y) < SPHERE_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationSphere.circular_path, points cannot be antipodal: {x} and {y}."
            )
        # (0) If the points are too distant, we split the path into two, with the geodesic midpoint.
        # This allows to circumvent the fact that gnomonic projection is well-defined only in a hemisphere.
        angle = np.arccos(np.clip(np.dot(x, y), -1.0, 1.0))
        if angle > np.pi / 2:
            z = (x + y) / np.linalg.norm(x + y)
            path1 = self.circular_path(x, z, facet_idx)
            facet_idx = path1[-1].end_loc.facet_idx
            path2 = self.circular_path(z, y, facet_idx)
            return path1 + path2

        # (1) If facet is not provided, compute location of the first point.
        if facet_idx is None:
            facet_idx = self.point_location(x).facet_idx

        # (2) Special case: points are equal.
        length_in_complex = float(np.linalg.norm(x - y))
        length_in_space = euclidean_to_geodesic_distance(length_in_complex, 1)
        if length_in_complex < SPHERE_TOL_LOCATION:
            return []

        # (3) Initialize gnomonic projection.
        # Compute their geodesic midpoint.
        z = (x + y) / np.linalg.norm(x + y)
        # Compute basis of tangent space at z.
        z_basis = TriangulationSphere._basis_tangent_space_sphere(z)
        # Compute gnomonic projections of x and y on tangent space at z.
        x_gno = TriangulationSphere._gnomonic_projection(z_basis, z, x)
        y_gno = TriangulationSphere._gnomonic_projection(z_basis, z, y)
        # Compute offset for future gnomonic projections.
        offset_infinity = SPHERE_OFFSET_GNOMONIC(x, y)

        # (4) Walk on the triangulation in gnomonic projection.
        # (4.1) Initialize.
        path = []
        pt_current = x_gno
        facet_idx_current = facet_idx
        verts_current = np.array(
            [
                TriangulationSphere._gnomonic_projection(z_basis, z, v, offset_infinity)
                for v in self.vertices[self.facets[facet_idx_current]]
            ]
        )
        # Find intersection between [x_gno, y_gno] and the simplex.
        t_in, t_out = intersection_line_simplex(
            x=x_gno, y=y_gno, vertices=verts_current
        )
        # Numerical fix: if x_gno is close to a ridge, t_out may be zero. We therefore choose another facet.
        if t_out < SPHERE_TOL_LOCATION:
            # Find the vertices with negligible barycentric coordinate.
            _, bary_coords = project_onto_affine_subspace(x_gno, verts_current)
            # candidate_verts = np.where(bary_coords > SPHERE_TOL_LOCATION)[0]
            candidate_verts = [
                v
                for v, b in zip(self.facets[facet_idx_current], bary_coords)
                if b > SPHERE_TOL_LOCATION
            ]
            # Find facets that contain these vertices.
            codimension = self.dimension - (len(candidate_verts) - 1)
            if codimension == 0:
                raise ValueError(
                    f"In TriangulationSphere.circular_path, Walk failed (could not find candidate facets)."
                )
            candidate_facets = self.st.get_cofaces(candidate_verts, codimension)
            # Find index of these facets.
            candidate_facets_idx = [
                self.facet_to_index(facet) for facet, _ in candidate_facets
            ]
            # Collect t_out for all candidate facets.
            dict_t_out = dict()
            for candidate_facet_idx in candidate_facets_idx:
                verts_neighbor = np.array(
                    [
                        TriangulationSphere._gnomonic_projection(
                            z_basis, z, v, offset_infinity
                        )
                        for v in self.vertices[self.facets[candidate_facet_idx]]
                    ]
                )
                try:
                    _, t_out_neighbor = intersection_line_simplex(
                        x=x_gno, y=y_gno, vertices=verts_neighbor
                    )
                except:
                    pass
                else:
                    if not np.isnan(t_out_neighbor):
                        dict_t_out[candidate_facet_idx] = (
                            verts_neighbor,
                            t_out_neighbor,
                        )
            # Take the best candidate.
            if len(dict_t_out) == 0:
                raise RuntimeError(
                    f"In TriangulationSphere.circular_path, Walk failed (could not find alternative facet)."
                )
            facet_idx_current = max(dict_t_out, key=lambda i: dict_t_out[i][1])
            verts_current, t_out = dict_t_out[facet_idx_current]
        # Enter the loop only if y_gno has not been reached already (points in same simplex).
        TOL = 1e-10
        if t_out <= 1 - TOL:
            # (4.2) Iterate while y_gno has not been reached.
            # We impose at most N iterations, where N is the numer of facets. Otherwise, the algorithm is stuck.
            for it in range(len(self.facets)):
                # (4.2.1) Define next point.
                pt_next = x_gno + t_out * (y_gno - x_gno)
                # (4.2.2) Save the piece of path.
                pt1_spc = self._inverse_gnomonic_projection(z_basis, z, pt_current)
                pt2_spc = self._inverse_gnomonic_projection(z_basis, z, pt_next)
                piece = self._linear_path_between_points_in_facet(
                    pt1_spc, pt2_spc, facet_idx_current
                )
                path.append(piece)
                # (4.2.3) Walk to the next simplex.
                pt_current = pt_next
                # Find the barycentric coordinates of pt_current wrt the simplex.
                _, bary_coords = project_onto_affine_subspace(pt_current, verts_current)
                # Identify the vertex with smallest barycentric coordinate.
                idx_min = np.argmin(bary_coords)
                # Walk to the neighbor opposite to this vertex.
                facet_idx_current = self.facets_neighbors[facet_idx_current][idx_min]
                verts_current = np.array(
                    [
                        TriangulationSphere._gnomonic_projection(
                            z_basis, z, v, offset_infinity
                        )
                        for v in self.vertices[self.facets[facet_idx_current]]
                    ]
                )
                # (4.2.4) Find intersection between [x_gno, y_gno] and the current simplex.
                _, t_out_new = intersection_line_simplex(
                    x=x_gno, y=y_gno, vertices=verts_current
                )
                # Sanity check: t_out must be increasing.
                if t_out_new < t_out - SPHERE_TOL_LOCATION:
                    raise ValueError(
                        f"In TriangulationSphere.circular_path, Walk failed (t_out is not increasing): {t_out} vs {t_out_new}."
                    )
                t_out = t_out_new
                if t_out >= 1.0 - SPHERE_TOL_LOCATION:
                    break
            else:
                t_in, t_out = intersection_line_simplex(
                    x=x_gno, y=y_gno, vertices=verts_current
                )
                raise RuntimeError(
                    f"In TriangulationSphere.circular_path, Walk failed (did not terminate after {it} iterations), "
                    f"last values: {t_in} and {t_out}."
                )
        pt_next = y_gno
        pt1_spc = self._inverse_gnomonic_projection(z_basis, z, pt_current)
        pt2_spc = self._inverse_gnomonic_projection(z_basis, z, pt_next)
        piece = self._linear_path_between_points_in_facet(
            pt1_spc, pt2_spc, facet_idx_current
        )
        path.append(piece)

        # (5) Sanity check: the geodesic lengths (computed from Euclidean points) must be equal.
        length_path_sphere = sum(piece.length_in_space for piece in path)
        if abs(length_path_sphere - length_in_space) > SPHERE_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationSphere.circular_path, lengths do not coincide: {length_path_sphere} vs {length_in_space}."
            )
        return path

    @staticmethod
    def _gnomonic_projection(
        basis: np.ndarray,
        x: PointInSpace,
        y: PointInSpace,
        offset_infinity: Optional[float] = None,
    ) -> PointTangent:
        """
        Compute the gnomonic projection of a point y (on the unit sphere) onto the tangent space at x in R^n. The
        inputs are assumed to be unit numpy vectors, and their geodesic distance less than pi/2 (i.e., y is in the
        hemisphere centered at x). The projected point is given through its coordinates in the tangent space specified
        in "basis". The specifications of this function are similar to _stereographic_projection.

        Put in equation, we seek the parameter t such that the line t*y, t>=0, hits the tangent space {z | z·x = 1}.
        This is t = 1 / x·y. The solution is then written as z = y / x·y.

        If "offset_infinity" is provided, the points at distance greater than pi/2 from x are first converted to points
        in its hemisphere, and then projected. If None (default), no scaling is applied, and such points will raise
        an error. More precisely to move y towards x, we seek the point
            z(t) = y + t*x / || y + t*x ||, t>=0,
        that satisfies x·z(t) = offset_infinity. This is equivalent to
            x·y + t = offset_infinity + ||y + t*x||,
        whose solution is
            t = -x·y + offset_infinity * sqrt( (1-(x·y)^2) / (1-offset_infinity^2) ).

        Parameters:
            basis (np.ndarray): Orthonormal basis of the tangent space at x (the north pole).
            x (PointInSpace): The north pole (point of tangency) on the unit sphere.
            y (PointInSpace): The point on the unit sphere to project.
            offset_infinity (Real or None): If a real value is provided, it allows inputs y that are not in the
                hemisphere around x, by moving them closer to x before projection.

        Returns:
            PointTangent: The coordinates of the projected point in the tangent space.
        """
        # Check that y is in the hemisphere of x (or rescale it if allowed).
        scalar_product = np.dot(x, y)
        if scalar_product < SPHERE_TOL_LOCATION:
            # Raise an error if required.
            if offset_infinity is None:
                raise ValueError(
                    "In TriangulationSphere._gnomonic_projection, y is not in x's hemisphere."
                )
            # Otherwise, rescale y to bring it back in the hemisphere.
            else:
                t = -scalar_product + offset_infinity * np.sqrt(
                    (1 - scalar_product**2) / (1 - offset_infinity**2)
                )
                y = y + t * x
                y /= np.linalg.norm(y)
                scalar_product = np.dot(x, y)
                # Sanity check: the dot product must be equal to offset_infinity.
                if abs(scalar_product - offset_infinity) > SPHERE_TOL_LOCATION:
                    raise ValueError(
                        f"In TriangulationSphere._gnomonic_projection, rescaling failed: {scalar_product} vs {offset_infinity}."
                    )
        # Find the gnomonic projection in ambient space.
        y_projection = y / scalar_product
        # Express y_projection in the basis of tangent space.
        y_projection = basis @ y_projection
        # Sanity check: cannot contain NaN values.
        if np.any(np.isnan(y_projection)):
            raise ValueError(
                f"In TriangulationSphere._inverse_gnomonic_projection, {y_projection} contains NaNs. "
                f"From basis = {basis}, x = {x}, y = {y}, offset_infinity = {offset_infinity}."
            )
        return y_projection

    @staticmethod
    def _inverse_gnomonic_projection(
        basis: np.ndarray, x: PointInSpace, y_tangent: PointTangent
    ) -> PointInSpace:
        """
        Compute the inverse gnomonic projection of a point y_tangent in the tangent space at x back onto the unit
        sphere. The inputs are assumed to be unit numpy vectors, and their geodesic distance less than pi/2 (i.e., y is
        in the hemisphere centered at x). The projected point is given through its coordinates in the tangent space
        specified in "basis".

        Parameters:
            basis (np.ndarray): Orthonormal basis of the tangent space at x (the north pole).
            x (PointInSpace): The north pole (point of tangency) on the unit sphere.
            y_tangent (PointTangent): The point in the tangent space to project back onto the sphere.

        Returns:
            PointInSpace: The coordinates of the projected point on the unit sphere.
        """
        # Express y_tangent in ambient space.
        y_ambient = basis.T @ y_tangent + x
        y_sphere = y_ambient / np.linalg.norm(y_ambient)
        # Sanity check: cannot contain NaN values.
        if np.any(np.isnan(y_sphere)):
            raise ValueError(
                f"In TriangulationSphere._inverse_gnomonic_projection, {y_sphere} contains NaNs. "
                f"From basis = {basis}, x = {x}, y_tangent = {y_tangent}."
            )
        return y_sphere

    def _linear_path_between_points_in_facet(
        self, pt1_spc: PointInSpace, pt2_spc: PointInSpace, facet_idx: int
    ) -> LinearPathSphere:
        """Construct a linear path piece between two points known to belong to the same facet of the triangulation."""
        # Define locations.
        pt1_apothem = self.apothem_from_facet(pt1_spc, facet_idx)
        pt2_apothem = self.apothem_from_facet(pt2_spc, facet_idx)
        pt1_cpx: PointInComplex = pt1_spc * pt1_apothem
        pt2_cpx: PointInComplex = pt2_spc * pt2_apothem
        pt1_loc = LocationSphere(
            apothem=pt1_apothem,
            point_in_complex=pt1_cpx,
            point_in_space=pt1_spc,
            facet_idx=facet_idx,
            bary_coords=None,
        )
        pt2_loc = LocationSphere(
            apothem=pt2_apothem,
            point_in_complex=pt2_cpx,
            point_in_space=pt2_spc,
            facet_idx=facet_idx,
            bary_coords=None,
        )
        # Define linear path.
        length_in_complex = float(np.linalg.norm(pt1_cpx - pt2_cpx))
        length_in_space = euclidean_to_geodesic_distance(
            np.linalg.norm(pt1_spc - pt2_spc), 1
        )
        piece = LinearPathSphere(
            start_loc=pt1_loc,
            end_loc=pt2_loc,
            facet_idx=facet_idx,
            length_in_complex=length_in_complex,
            length_in_space=length_in_space,
        )
        return piece

    # --- Equiconnecting map -------------------------------------------------------------------------------------------

    def equiconnecting_map(
        self,
        loc1: Union[Location, LocationCW, LocationSphere],
        loc2: Union[Location, LocationCW, LocationSphere],
        t: float,
    ) -> LocationSphere:
        """Simply a SLERP."""
        # (1) Turn into full locations, if not already.
        # First location.
        if isinstance(loc1, LocationBall):
            pass
        elif isinstance(loc1, LocationCW) or isinstance(loc1, Location):
            loc1 = self.location_complex_to_full(loc1)
        else:
            raise TypeError(
                f"In TriangulationBall.equiconnecting_map, expected a location for loc1, got {type(loc1)}."
            )
        # Second location.
        if isinstance(loc2, LocationBall):
            pass
        elif isinstance(loc2, LocationCW) or isinstance(loc2, Location):
            loc2 = self.location_complex_to_full(loc2)
        else:
            raise TypeError(
                f"In TriangulationBall.equiconnecting_map, expected a location for loc2, got {type(loc2)}."
            )
        x_spc = loc1.point_in_space
        y_spc = loc2.point_in_space
        # Sanity check: t in [0,1].
        if t < 0.0 or t > 1.0:
            raise ValueError(
                f"In TriangulationSphere.equiconnecting_map, expected t in [0,1], got {t}."
            )
        # Sanity check: point cannot be antipodal.
        dot_product = np.dot(x_spc, y_spc)
        if dot_product < -1 + SPHERE_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationSphere.equiconnecting_map, expected non-antipodal points, got {loc1} and {loc2}."
            )
        # Spherical linear interpolation.
        dot_product = np.clip(dot_product, -1.0, 1.0)
        geodesic_distance = np.arccos(dot_product)
        if geodesic_distance < SPHERE_TOL_LOCATION:
            return loc1
        else:
            s = t * geodesic_distance
            denom = np.sin(geodesic_distance)
            t1 = np.sin(geodesic_distance - s) / denom
            t2 = np.sin(s) / denom
            z_spc = t1 * x_spc + t2 * y_spc
            z_spc /= np.linalg.norm(z_spc)
            loc = self.point_location(z_spc)
            return loc

    def location_complex_to_full(
        self, loc: Union[Location, LocationCW]
    ) -> LocationSphere:
        """Convert a location in the simplicial complex (simplex and barycentric coordinates) into a full location
        (containing apothem, point in complex, point in space, and facet index)."""
        # (1) Identify point in polyhedron.
        pt_cpx = barycentric_to_euclidean_coordinates(
            vertices=self.vertices[loc.simplex], bary_coords=loc.bary_coords
        )
        # Special case: if the point is the origin.
        pt_cpx_norm = np.linalg.norm(pt_cpx)
        # (2) Identify facet.
        # Take any facet that contains the simplex.
        codimension = self.dimension - (len(loc.simplex) - 1)
        if codimension > 0:
            facet, _ = self.st.get_cofaces(loc.simplex, codimension)[0]
        else:
            facet = loc.simplex
        # Get index.
        facet_idx = self.facet_to_index(facet)
        # (3) Update the barycentric coordinates accordingly.
        facet = self.facets[facet_idx]
        bary_coords_dict = dict(zip(loc.simplex, loc.bary_coords))
        bary_coords_full = [bary_coords_dict.get(v, 0.0) for v in facet]
        bary_coords_full = np.array(bary_coords_full)
        # Sanity check: barycentric coordinates must sum to 1.
        if not np.isclose(np.sum(bary_coords_full), 1.0):
            raise ValueError(
                f"In TriangulationBall.location_complex_to_full, barycentric coordinates do not sum to 1: "
                f"{loc.bary_coords} -> {bary_coords_full}."
            )
        # (3) Compute apothem.
        apothem = float(np.linalg.norm(pt_cpx))
        # (4) Obtain the point in space.
        pt_spc = pt_cpx / apothem
        # (5) Build the result.
        loc_full = LocationSphere(
            apothem=apothem,
            point_in_complex=pt_cpx,
            point_in_space=pt_spc,
            facet_idx=facet_idx,
            bary_coords=bary_coords_full,
        )
        return loc_full


class TriangulationBall:
    """
    Class representing a triangulation of a ball, endowed with a homeomorphism to the ball. Seen as a geometric
    simplicial complex, its vertices lie inside the ball. However, different from the triangulation of the sphere,
    there is no obvious choice of homeomorphism between this geometric complex and the full ball. Our choice here is
    the radial apothem normalization: starting from a point on the ball, one considers its projection on the sphere,
    computes the apothem of sector to which it belongs in that direction, and eventually multiplies it by this value.

    The class is initialized from a given TriangulationSphere object (see the docstring of TriangulationBall.__init__).
    The attributes "st" and "vertices" are built such that the first vertices of the ball are precisely the vertices of
    the sphere. In particular, self.tr_sphere.st is a simplicial subcomplex of self.st. The new vertices are,
    consecutively, the origin (coning point) and the inner vertices, obtained normalizing the vertices of the sphere by
    the constant RADIUS_INNER_LAYER.

    Just as in TriangulationSphere, the vertices are indexed by their order in the array "vertices", and the facets by
    their order in "facets". In addition, the attribute sector_to_facets indicates, for each facet (idx) of the
    sphere, the facets of the ball found in the sector it defines. This allows for a faster point location.

    Point location if performed in two steps: first identifying in which sector the points lies (through location on
    the sphere), and then testing all the simplices of the sector (stored in sector_to_facets). For 1-dimensional
    balls, point location is performed directly, by computing the two closest neighbors. In this case, the attributes
    "cone_idx" and "sector_to_facets" are arbitrarily set to -1 and empty dictionary.

    Attributes:
        st (gudhi.SimplexTree): The simplicial complex.
        dimension (int): The dimension of the simplicial complex.
        vertices (np.ndarray): The coordinates of vertices of the triangulation.
        facets (np.ndarray): The facets (maximal simplices) of the complex (they all have the same dimension).
        cone_idx (int): The index of the coning point (the origin). Arbitrarily set to -1 if the ball is 1-dimensional.
        sector_to_facets (dict): A dictionary mapping each facet index of the sphere to the indices of the facets
            of the ball contained in the sector it defines. The inner facet of each sector is found last.
        tr_sphere (TriangulationSphere): The triangulation of the sphere used to build the ball.

    Methods:
        __init__: Initializes the triangulation of the ball.
        point_location: Implements the location map from the ball to the simplicial complex.
        _triangulate_ball_from_sphere (static): From a simplicial complex triangulating the sphere, build the
            corresponding triangulation of the ball.
    """

    __slots__ = (
        "st",
        "dimension",
        "vertices",
        "facets",
        "cone_idx",
        "sector_to_facets",
        "tr_sphere",
    )

    st: SimplexTree
    dimension: int
    vertices: np.ndarray
    facets: np.ndarray
    cone_idx: int
    sector_to_facets: dict[int, list[int]]
    tr_sphere: TriangulationSphere

    # --- Initialization -----------------------------------------------------------------------------------------------

    def __init__(
        self,
        tr_sphere: TriangulationSphere,
        verbose: bool = False,
    ) -> None:
        """
        Create the object from a specified "tr_sphere". The ball is constructed by adding an inner layer of vertices,
        and coning them to the origin (please see the docstring of TriangulationBall._triangulate_ball_from_sphere),

        Parameters:
            tr_sphere (TriangulationSphere): The triangulation of the sphere used to construct the ball.
            verbose (bool, optional): If True, prints additional information during initialization. Default is False.

        Raises:
            ValueError: If the input "tr_sphere" is not a "TriangulationSphere" object.
        """
        if verbose:
            sys.stdout.write(formatting_output("Triangulation of ball"))
            sys.stdout.flush()

        # Define simplicial complex from the given sphere.
        st, vertices, cone_idx, facets, sector_to_facets = (
            TriangulationBall._triangulate_ball_from_sphere(tr_sphere)
        )

        # Initialize the structure.
        self.st = st
        self.dimension = tr_sphere.dimension + 1
        self.vertices = vertices
        self.facets = facets
        self.cone_idx = cone_idx
        self.sector_to_facets = sector_to_facets
        self.tr_sphere = tr_sphere

        # Print information.
        if verbose:
            # Print combinatorial information.
            msg = f"Dim/Verts/Facets/Splx = {st.dimension()}/{st.num_vertices()}/{len(facets)}/{st.num_simplices()}. "
            sys.stdout.write(msg)
            sys.stdout.flush()
            # Print geometric information (flush later, in case the computation takes time).
            min_dist = np.min(cKDTree(self.vertices).query(self.vertices, k=2)[0][:, 1])
            msg = f"Min dist {min_dist:.1e}.\n"
            sys.stdout.write(msg)
            sys.stdout.flush()

    @staticmethod
    def _triangulate_ball_from_sphere(
        tr_sphere: TriangulationSphere,
    ) -> tuple[SimplexTree, np.ndarray, int, np.ndarray, dict[int, list[int]]]:
        """
        Give a triangulation L of the unit ball B^n of R^n, based on a triangulation K of the sphere S^{n-1}.

        When n=1, the sphere is the 0-dimensional simplex on two vertices, and we simply add two new vertices. Note that,
        after quotient, the simplicial complex will be a triangle.

        In higher dimension, we build a simplicial complex with three layers of vertices:
            The outer sphere (at distance 1 from the origin),
            An inner sphere (at distance RADIUS_INNER_LAYER), and
            A coning point (the origin).
        The sphere will be a subset of the ball (same vertex indices). Note that the triangulation of the outer shell
        depends on an order on the vertices. When n=2, we use the cyclic order on the circle. When n>2, we use the order
        of the points in the input list.

        Main steps:
            (1) Special case: Triangulation of the ball when it has dimension 1.
            (2) Define new vertices.
            (3) Define the facets of the ball.
                (3.1) Triangulate the product K x [0,1].
                    (3.1.1) Copy the outer sphere.
                    (3.1.2) Add the hyperprisms.
                (3.2) Cone the inner sphere.

        Input:
            tr_sphere (TriangulationSphere): A triangulation of the sphere (the simplicial complex K).

        Output:
            st_ball (gudhi.SimplexTree): The simplex tree representing the triangulation of the ball.
            vertices_ball (np.ndarray): The coordinates of the vertices of the ball.
            cone_idx (int): The index of the coning point (the origin).
            facets (np.ndarray): The facets (maximal simplices) of the ball.
            sector_to_facets (dict): A mapping from sphere facet indices to ball facets in the corresponding sector.
        """
        dim_ball = tr_sphere.st.dimension() + 1
        # (1) Special case: Triangulation of the ball when it has dimension 1.
        if dim_ball == 1:
            # In this case, The sphere is the simplicial complex of dimension 0 with vertices {0,1}.
            st_ball = tr_sphere.st.copy()
            # Add three edges. This automatically insert the vertices 2 and 3.
            facets = [[0, 2], [2, 3], [1, 3]]
            for edge in facets:
                st_ball.insert(edge)
            # Define the vertices, consecutively: (1), (-1), (1/3), and (-1/3).
            vertices_ball = tr_sphere.vertices.copy()
            vertices_ball = np.vstack([vertices_ball, vertices_ball * 1 / 3])
            # Convert the list "facets" to a numpy array.
            facets = np.array(facets)
            # Dummy values for the other attributes.
            cone_idx = None
            sector_to_facets = dict()
            return st_ball, vertices_ball, cone_idx, facets, sector_to_facets

        # (2) Define new vertices.
        # Choose new starting index for vertices. The origin will be inserted first.
        cone_idx = len(tr_sphere.vertices)
        # Define, for each vertex of the sphere, the corresponding inner vertex of the ball.
        # They will be inserted in the same order, after the origin (hence the "+ 1").
        dict_inner_vertices = {
            i: (i + cone_idx + 1) for i in range(len(tr_sphere.vertices))
        }
        # Get coordinates of vertices.
        vertices_ball = tr_sphere.vertices.copy()
        # Add the origin.
        origin = np.zeros(dim_ball)
        vertices_ball = np.vstack([vertices_ball, origin])
        # Add the inner vertices. The inner sphere has radius RADIUS_INNER_LAYER.
        vertices_ball = np.vstack(
            [vertices_ball, tr_sphere.vertices * BALL_RADIUS_INNER_LAYER]
        )

        # (3) Define the facets of the ball.
        # (3.0) Prepare facets of the sphere.
        if tr_sphere.st.dimension() == 1:
            sphere_facets = []
            for facet in tr_sphere.facets:
                # Signed angle.
                a = tr_sphere.vertices[facet[0]]
                b = tr_sphere.vertices[facet[1]]
                cross = a[0] * b[1] - a[1] * b[0]  # det(a,b) = |a||b|sin(theta)
                dot = a[0] * b[0] + a[1] * b[1]  # a.b = |a||b|cos(theta)
                angle = np.arctan2(cross, dot)
                if angle > 0:
                    sphere_facets.append(facet)
                else:
                    sphere_facets.append(facet[::-1])
        else:
            sphere_facets = tr_sphere.facets
        facet_idx = 0
        facets = list()
        sector_to_facets = {idx: list() for idx in range(len(sphere_facets))}
        # (3.1) Triangulate the product K x [0,1]. Its boundary is identified with the inner and outer sphere.
        # (3.1.1) Copy the outer sphere.
        st_ball = tr_sphere.st.copy()
        # (3.1.2) Add the hyperprisms.
        for facet_sphere_idx, facet_sphere in enumerate(sphere_facets):
            # Join vertices of both layers.
            simplex_concatenate = list(facet_sphere) + [
                dict_inner_vertices[i] for i in facet_sphere
            ]
            # Triangulate the product facet x [0,1].
            for i in range(dim_ball):
                # Create facet.
                facet = simplex_concatenate[i : (i + dim_ball + 1)]
                # Insert in simplex tree.
                st_ball.insert(facet)  # Add to simplex tree
                # Insert in list "facets".
                facets.append(facet)
                # Insert in dict "sector_to_facets".
                sector_to_facets[facet_sphere_idx].append(facet_idx)
                # Update facet index.
                facet_idx += 1
        # (3.2) Cone the inner sphere.
        for facet_sphere_idx, facet_sphere in enumerate(sphere_facets):
            # Create facet.
            facet_sphere_inner = [dict_inner_vertices[i] for i in facet_sphere]
            facet = facet_sphere_inner + [cone_idx]
            # Insert in simplex tree.
            st_ball.insert(facet)
            # Insert in list "facets".
            facets.append(facet)
            # Insert in dict "sector_to_facets".
            sector_to_facets[facet_sphere_idx].append(facet_idx)  # Record in dict
            # Update facet index.
            facet_idx += 1
        # Convert the list "facets" to a numpy array.
        facets = np.array(facets)

        return st_ball, vertices_ball, cone_idx, facets, sector_to_facets

    # --- Utils --------------------------------------------------------------------------------------------------------

    sample_on_path = staticmethod(sample_on_path)

    def sample_on_path_location(
        self, path: list[LinearPathBall], t: float
    ) -> LocationBall:
        durations = [piece.length_in_space for piece in path]
        piece_idx, t_piece = identify_piece(durations, t)
        loc1 = path[piece_idx].start_loc
        loc2 = path[piece_idx].end_loc
        # Speed-up: when both locations must belong to the same facet, compute location by hand.
        if loc1.facet_idx == loc2.facet_idx:
            z_cpx = (
                1 - t_piece
            ) * loc1.point_in_complex + t_piece * loc2.point_in_complex
            bary_coords = (1 - t_piece) * loc1.bary_coords + t_piece * loc2.bary_coords
            apothem = self.tr_sphere.apothem_from_facet(
                z_cpx / np.linalg.norm(z_cpx), loc1.sector_idx
            )
            z_spc = z_cpx / apothem
            loc = LocationBall(
                apothem=apothem,
                point_in_complex=z_cpx,
                point_in_space=z_spc,
                bary_coords=bary_coords,
                facet_idx=loc1.facet_idx,
                sector_idx=loc1.sector_idx,
            )
        # Otherwise, we compute the location from scratch.
        else:
            z_spc = (1 - t_piece) * loc1.point_in_space + t_piece * loc2.point_in_space
            loc = self.point_location(z_spc)
        return loc

    def scale_location(
        self, loc: Union[LocationSphere, LocationBall], target_norm: float
    ) -> LocationBall:
        """Move the point away from the origin along the ray passing through it (i.e., radial normalization). The
        target norm is understood as a norm in space."""
        # Identify sector.
        if isinstance(loc, LocationSphere):
            sector_idx = loc.facet_idx
        elif isinstance(loc, LocationBall):
            sector_idx = loc.sector_idx
        else:
            raise TypeError(
                f"In TriangulationBall.scale_location, expected LocationSphere or LocationBall, got {type(loc)}."
            )
        # Sanity check: point cannot be too close to origin.
        norm_spc = float(np.linalg.norm(loc.point_in_space))
        if norm_spc < BALL_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationBall.scale_location, point too close to origin: {norm_spc}."
            )
        # Scale the points.
        dil_factor = target_norm / norm_spc
        pt_cpx = loc.point_in_complex * dil_factor
        pt_spc = loc.point_in_space * dil_factor
        # Sanity check: the point cannot contain NaNs.
        if np.any(np.isnan(pt_cpx)):
            raise ValueError(
                f"In TriangulationBall.scale_location, {pt_cpx} contains NaNs. "
                f"From loc = {loc}, target_norm = {target_norm}, dil_factor = {dil_factor}."
            )
        # Identify simplex and barycentric coordinates.
        facet_idx, bary_coords = self._barycentrics_from_sector(
            pt_cpx, sector_idx, target_norm
        )
        # Create the result.
        loc_dil = LocationBall(
            apothem=loc.apothem,
            point_in_complex=pt_cpx,
            point_in_space=pt_spc,
            bary_coords=bary_coords,
            sector_idx=sector_idx,
            facet_idx=facet_idx,
        )
        return loc_dil

    def _barycentrics_from_sector(
        self,
        x: PointInComplex,
        sector_idx: int,
        norm_in_space: Optional[float],
    ) -> tuple[int, np.ndarray]:
        """
        Find the facet containing the point. If provided, norm_in_space is used as a hint (order to parse facets).

        Note that the following is not reliable:
            for facet_idx in facets:
                facet = self.facets[facet_idx]
                _, bary_coords = project_onto_affine_subspace(x, self.vertices[facet])
                # Check if x is inside the facet (i.e., all barycentric coordinates non-negative).
                if all(bary_coords > -BALL_TOL_EQUAL_BARYCENTRICS):
                    break
        Indeed, for badly shaped simplices, BALL_TOL_EQUAL_BARYCENTRICS should be adaptative. Instead, we compute all
        barycentric coordinates, and pick the facet that has maximal minimal barycentric coordinate.
        """
        # Get the facets in the sector.
        facets_idx = self.sector_to_facets[sector_idx]
        if norm_in_space is not None:
            if norm_in_space <= BALL_RADIUS_INNER_LAYER:
                # Only pick the inner facet.
                facets_idx = [facets_idx[-1]]
            else:
                # Discard the inner facet.
                facets_idx = facets_idx[:-1]
        # Parse the facets in sector.
        bary_coords_all_facets = [
            project_onto_affine_subspace(x, self.vertices[self.facets[facet_idx]])[1]
            for facet_idx in facets_idx
        ]
        argmax_idx = np.argmax(
            [np.min(bary_coords) for bary_coords in bary_coords_all_facets]
        )
        facet_idx = facets_idx[argmax_idx]
        bary_coords = bary_coords_all_facets[argmax_idx]
        # Numerical fix: make barycentric coordinates positive.
        bary_coords = np.clip(bary_coords, 0.0, 1.0)
        bary_coords /= bary_coords.sum()
        return facet_idx, bary_coords

    def to_triangulation(self) -> Triangulation:
        """Convert to a Triangulation object."""
        return Triangulation(
            parent=self,
            st=self.st,
            facets=self.facets,
            domain=self.domain,
            point_location=lambda x: self.point_location(x).to_location(self),
            equiconnecting_map=lambda x, y, t: self.equiconnecting_map(
                x, y, t
            ).to_location(self),
            equiconnecting_map_domain=lambda x, y, t: True,
        )

    # --- Point location -----------------------------------------------------------------------------------------------

    def domain(self, x: PointInSpace, raise_error: bool = False) -> bool:
        """Check whether the point x lies in the unit ball (correct type, shape, and norm)."""
        # Verify type.
        if not isinstance(x, np.ndarray):
            if not raise_error:
                return False
            else:
                raise TypeError(
                    f"In TriangulationSphere.domain, expected numpy.ndarray, got {type(x).__name__}: {x}."
                )
        # Verify shape.
        if x.shape != (self.dimension,):
            if not raise_error:
                return False
            else:
                raise ValueError(
                    f"In TriangulationBall._point_in_domain, expected shape {(self.dimension,)}, got {x.shape}: {x}."
                )
        # Verify norm.
        if np.linalg.norm(x) > 1 + BALL_TOL_LOCATION:
            if not raise_error:
                return False
            else:
                raise ValueError(
                    f"In TriangulationBall._point_in_domain, expected norm less than 1, got {np.linalg.norm(x)}: {x}."
                )
        return True

    # @profile
    def point_location(
        self,
        x: PointInSpace,
    ) -> LocationBall:
        """
        Implement the location map in the ball B^n, from a simplicial complex K linearly embedded in B^m and
        continuously covering the ball via the radial apothem normalization. More precisely, the homeomorphism
        f:B^d->|K| is obtained by radially scaling the ball by the apothem of the polyhedron in the radial direction.

        The function takes a point x of B^m as an input, and seeks a simplex sigma of K such f(x) lies in it. To do so,
        x is first projected on the boundary sphere, then located on it (via self.tr_sphere.point_location), normalized
        by its apothem, and finally all the facets of the ball in the corresponding sector are tested. When the ball has
        dim 1, no radial normalization is needed, and we simply locate the point by computing its two closest neighbors.

        Different from TriangulationSphere.point_location, the location can be a facet (maximal simplex with potentially
        some zero barycentric coordinates) or the 0-simplex containing the origin.

        Note that, while a "Location" variable (simplex and barycentric coordinates) identify univocally a point in
        the (geometric realization) of the simplicial complex, an ambient space point can be understood in two ways:
            - as a point in the Euclidean ball of radius 1, referred to as a PointInSpace,
            - as a point in the polyhedron (convex hull of the vertices), referred to as PointInComplex.
        The former is obtained from the latter by dividing the point by the apothem of the polyhedron in its direction.
        For points lying on a ray connecting the origin to a vertex on the sphere, the apothem is 1.

        Mains steps:
            (1) Check that the point is in domain (correct type, shape, and unit norm).
            (2) Special case: Location when the ball has dimension 1.
            (3) Special case: when x is the origin.
            (4) Locate x on the sphere and update its location.
                (4.1) Project x on the sphere and locate it.
                (4.2) Scale x according to its apothem.
                (4.3) Parse the facets of the ball until finding one that contains x.

        Parameters:
            x (PointInSpace): The point in B^n to locate.

        Returns:
            LocationBall: A dictionary containing:
                "simplex" (list of int): The simplex containing the point.
                "bary_coords" (np.ndarray): The barycentric coordinates of the point with respect to the simplex.
                "apothem" (optional, float): If cell has dimension greater than 1, the apothem of the polyhedron in the
                    direction of the point. It is undefined for the origin (None).
                "sector_idx" (optional, list of int): If cell has dimension greater than 1, the boundary simplex that spans
                    the sector to which the point belongs. It is undefined for the origin (None).

        Raises:
            ValueError: If the point is not in the domain, or if the location process fails.
        """
        # (1) Check that the point is in the ball.
        self.domain(x, raise_error=True)

        # (2) Special case: when the ball has dimension 1.
        if self.dimension == 1:
            return self._point_location_1ball(x)

        # (3) Special case: when x is the origin.
        # If so, return the 0-simplex containing the origin.
        x_norm = float(np.linalg.norm(x))
        if x_norm < BALL_TOL_LOCATION:
            # Take any facet that contains the origin (the coning point).
            sector_idx = 0
            facet_idx = self.sector_to_facets[sector_idx][-1]
            # Define barycentric coordinates accordingly.
            bary_coords = [
                1.0 if v == self.cone_idx else 0.0 for v in self.facets[facet_idx]
            ]
            bary_coords = np.array(bary_coords)
            loc = LocationBall(
                apothem=1.0,
                point_in_complex=x,
                point_in_space=x,
                facet_idx=facet_idx,
                bary_coords=bary_coords,
                sector_idx=sector_idx,
            )

        # (4) Locate x on the sphere and update its location.
        else:
            # (4.1) Project x on the sphere and locate it.
            loc_sphere = self.tr_sphere.point_location(x / x_norm)
            # (4.2) Scale x according to its apothem.
            loc = self.scale_location(loc_sphere, x_norm)

        return loc

    def _point_location_1ball(self, x: PointInSpace) -> LocationBall:
        """
        Specialized point location for 1-dimensional balls. In this case, the simplicial complex is the straight line on
        top of the points 1, 3, 2, 0 (ordered on the x-axis) of coordinates -1, -1/3, 1/3, 1. The facets are indexed as
                0: [0,2], 1: [2,3], 2: [1,3].
        Point location is performed by finding the two closest neighbors, and deducing the barycentric coordinates.

        Later, to obtain a circle in TriangulationCW, the quotient map will be
                {0:0, 1:0, 2:1, 3:2}.
        In particular, in TriangulationCW.equiconnecting_map_1cell(), these quotient points will be associated to angles
                0 -> 0,  1 -> 2pi/3,  2 -> 4pi/3.

        Parameters:
            x (PointInSpace): The point in B^1 to locate.

        Returns:
            LocationBall: The location of the point.
        """
        # Compute distance to all vertices.
        distances = np.linalg.norm(self.vertices - x, axis=1)
        # Find the two closest neighbors.
        neighbors = np.argsort(distances)[:2]
        distances = distances[neighbors]
        # Sort by neighbor index.
        order = np.argsort(neighbors)
        # Sort the distances accordingly.
        distances = distances[order]
        # Identify the facet.
        facet = tuple(neighbors[order])
        if facet == (0, 2):
            facet_idx = 0
        elif facet == (2, 3):
            facet_idx = 1
        elif facet == (1, 3):
            facet_idx = 2
        else:
            raise ValueError(
                f"In TriangulationBall.point_location, could not identify facet for neighbors {neighbors}."
            )
        # Deduce the barycentric coordinates.
        # These are the distances to opposite vertices, normalized by the length of the simplex, which is 2/3.
        bary_coords = distances[::-1] / (2 / 3)
        # Sanity check: barycentric coordinates must sum to 1.
        if not np.isclose(sum(bary_coords), 1):
            raise ValueError(
                f"In TriangulationBall._point_location_1ball, barycentric coordinates do not sum to 1: {bary_coords}"
            )
        # Save results.
        loc = LocationBall(
            apothem=1.0,
            point_in_complex=x,
            point_in_space=x,
            facet_idx=facet_idx,
            bary_coords=np.array(bary_coords),
            sector_idx=None,  # dummy value (no sectors in dimension 1)
        )
        return loc

    def _point_location_in_facet(
        self, x: PointInComplex, facet_idx: int, sector_idx: int
    ) -> LocationBall:
        """..."""
        # Find barycentric coordinates.
        facet = self.facets[facet_idx]
        _, bary_coords = project_onto_affine_subspace(
            x, self.vertices[facet], check_in_subspace=True
        )
        # Find apothem.
        apothem = self.tr_sphere.apothem_from_facet(x / np.linalg.norm(x), sector_idx)
        x_spc: PointInSpace = x / apothem
        # Save results.
        loc = LocationBall(
            apothem=apothem,
            point_in_complex=x,
            point_in_space=x_spc,
            facet_idx=facet_idx,
            bary_coords=bary_coords,
            sector_idx=sector_idx,
        )
        return loc

    @staticmethod
    def _linear_path_between_locations(
        loc1: LocationBall,
        loc2: LocationBall,
        norm_in_space: Optional[float],
        facet_idx: Optional[int],
        sector_idx: Optional[int],
    ) -> LinearPathBall:
        # Compute lengths.
        length_in_complex = np.linalg.norm(
            loc1.point_in_complex - loc2.point_in_complex
        )
        # If norm is provided, compute geodesic length.
        if norm_in_space is None:
            length_in_space = None
        else:
            # The points have equal norm.
            length_in_space = np.linalg.norm(loc1.point_in_space - loc2.point_in_space)
            length_in_space = euclidean_to_geodesic_distance(
                length_in_space, norm_in_space
            )
        piece = LinearPathBall(
            start_loc=loc1,
            end_loc=loc2,
            length_in_complex=float(length_in_complex),
            length_in_space=length_in_space,
            facet_idx=facet_idx,
            sector_idx=sector_idx,
        )
        return piece

    # --- Circular path ------------------------------------------------------------------------------------------------

    # @profile
    def circular_path(
        self,
        x: Union[PointInSpace, LocationBall],
        y: Union[PointInSpace, LocationBall],
    ) -> list[LinearPathBall]:
        """
        Computes a piecewise linear path between two points x and y inside the triangulated ball. The method first
        projects both points onto the boundary sphere, computes the path between in the sphere triangulation, and then
        dilates this path back into the ball by following the sectors. If the points lie in the inner ball, the path is
        interpolated with a linear segment. If they lie in the outer shell, the path is returned as is. If they lie in
        the protected inner ball, the path is simply the linear segment.

        Warning:
            - if x_norm < BALL_RADIUS_INNER_LAYER - BALL_OFFSET_INNER_DISK, the path may cross several sectors
            - choice of TOL

        Main steps:
            (1) Compute locations if not provided.
            (2) If the points are equal, return the trivial path.
            (3) If they lie in the protected inner ball, return the Euclidean segment.
            (4) Interpolate between linear and circular path.
                (4.1) Compute circular path on the ball.
                (4.1.1) Compute path on the sphere.
                (4.1.2) Normalize pieces of the path by the initial norm.
                (4.2) If points belong to outer shell, return path as is.
                (4.3) If points belong to inner ball, interpolate through parameter "s".
                    (4.3.1) Compute interpolation parameter "s".
                    (4.3.2) Define equation of the line through points in complex.
                    (4.3.3) Parse the pieces of the path, and dilate them accordingly.

        Parameters:
            x (np.ndarray): The starting point in the ball.
            y (np.ndarray): The ending point in the ball.

        Returns:
            list[LinearPath]: A list of dictionaries, each describing a segment of the path with keys:
                - "start_loc": LocationBall for the segment's start.
                - "end_loc": LocationBall for the segment's end.
                - "length_in_complex": Length of the segment in the ball's polyhedral complex.
                - "length_in_space": Geodesic length of the segment in the ambient space.
                - "sector_idx": Index of the sector (facet of the sphere) traversed.
                - "simplex": The simplex of the ball traversed by the segment.
        """
        # (1) Compute locations if not provided.
        # First point.
        if isinstance(x, PointInSpace):
            x_loc = self.point_location(x)
        elif isinstance(x, LocationBall):
            x_loc = x
            x = x_loc.point_in_space
        else:
            raise TypeError(
                f"In TriangulationBall.circular_path, expected PointInSpace or LocationBall for x, got {type(x)}."
            )
        # Second point.
        if isinstance(y, PointInSpace):
            y_loc = self.point_location(y)
        elif isinstance(y, LocationBall):
            y_loc = y
            y = y_loc.point_in_space
        else:
            raise TypeError(
                f"In TriangulationBall.circular_path, expected PointInSpace or LocationBall for y, got {type(y)}."
            )
        # Sanity check: points must have equal norm.
        x_norm, y_norm = float(np.linalg.norm(x)), float(np.linalg.norm(y))
        if abs(x_norm - y_norm) > BALL_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationBall.circular_path, distinct norms: {x_norm} vs {y_norm}."
            )
        # (2) If the points are equal, return the trivial path.
        if np.linalg.norm(x - y) < BALL_TOL_LOCATION:
            return []
        # (3) If they lie in the protected inner ball, return the Euclidean segment.
        if x_norm < BALL_RADIUS_INNER_LAYER - BALL_OFFSET_INNER_DISK:
            # The points may lie in different sectors / facets.
            piece = self._linear_path_between_locations(
                loc1=x_loc,
                loc2=y_loc,
                norm_in_space=x_norm,
                facet_idx=None,
                sector_idx=None,
            )
            return [piece]
        # Sanity check: points cannot be antipodal (if they are not in the protected inner ball).
        dot_product = np.dot(x, y) / (x_norm * y_norm)
        if dot_product < -1 + BALL_TOL_ANTIPODAL:
            raise ValueError(
                f"In TriangulationBall.circular_path, points are antipodal: {x} vs {y}."
            )
        # (4) Interpolate between linear and circular path.
        else:
            # (4.1) Compute circular path on the ball.
            # Check if they belong to a common facet.
            carriers = [
                set(
                    [
                        v
                        for v, b in zip(self.facets[loc.facet_idx], loc.bary_coords)
                        if b > BALL_TOL_LOCATION
                    ]
                )
                for loc in [x_loc, y_loc]
            ]
            union_carrier = list(set(carriers[0].union(carriers[1])))
            # (4.1.1) Special case: if they belong to a common facet.
            if self.st.find(union_carrier):
                self.simplex_to_sector_idx(union_carrier)

                # If they are not cast in the same facet, recast them.
                if x_loc.facet_idx != y_loc.facet_idx:
                    facet_idx, sector_idx = self.simplex_to_facet_and_sector_idx(
                        union_carrier
                    )
                    x_loc = self._change_location_facet(x_loc, facet_idx, sector_idx)
                    y_loc = self._change_location_facet(y_loc, facet_idx, sector_idx)
                piece = self._linear_path_between_locations(
                    loc1=x_loc,
                    loc2=y_loc,
                    norm_in_space=x_norm,
                    facet_idx=x_loc.facet_idx,
                    sector_idx=x_loc.sector_idx,
                )
                path_ball = [piece]
            # (4.1.2) Otherwise, compute first the path on the sphere and deduce it in the ball.
            else:
                # (4.1.2.1) Compute path on the sphere.
                x_bd, y_bd = x / x_norm, y / y_norm
                sector_idx = x_loc.sector_idx
                path_sphere = self.tr_sphere.circular_path(x_bd, y_bd, sector_idx)
                # (4.1.2.2) Deduce path in the ball.
                path_ball = []
                for piece in path_sphere:
                    loc1, loc2 = piece.start_loc, piece.end_loc
                    # Dilate locations.
                    loc1 = self.scale_location(loc1, x_norm)
                    loc2 = self.scale_location(loc2, x_norm)
                    # (4.1.2.1) If points belong to outer shell, subdivide the path.
                    if x_norm > BALL_RADIUS_INNER_LAYER:
                        # Split into pieces in the staircase triangulation of the ball.
                        pieces = self._split_linear_path_in_sector(loc1, loc2)
                        path_ball.extend(pieces)
                    # (4.1.2.2) If points belong to inner ball, keep the piece as is, to be interpolated below.
                    else:
                        piece_ball = self._linear_path_between_locations(
                            loc1=loc1,
                            loc2=loc2,
                            norm_in_space=x_norm,
                            facet_idx=loc1.facet_idx,
                            sector_idx=sector_idx,
                        )
                        path_ball.append(piece_ball)
            # (4.3) If points belong to inner ball, interpolate through parameter "s".
            if x_norm <= BALL_RADIUS_INNER_LAYER:
                # (4.3.1) Compute interpolation parameter "s".
                s = parameter_interpolation_arc_segment(x_norm)
                # (4.3.2) Define equation of the line through points in complex.
                x_cpx = x_loc.point_in_complex
                y_cpx = y_loc.point_in_complex
                direction = y_cpx - x_cpx
                direction /= np.linalg.norm(direction)
                offset = x_cpx - direction * np.dot(direction, x_cpx)
                equation = np.stack([direction, offset])
                # (4.3.3) Parse the pieces of the path, and dilate them accordingly.
                target_norm2 = x_norm
                for idx, piece in enumerate(path_ball):
                    # Define factors.
                    target_norm1 = target_norm2
                    pt2_arc_cpx = piece.end_loc.point_in_complex
                    apo = intersection_ray_line(pt2_arc_cpx, equation)
                    target_norm2 = ((1 - s) * apo + s * 1) * x_norm
                    # Scale linear path.
                    loc1 = self.scale_location(piece.start_loc, target_norm1)
                    loc2 = self.scale_location(piece.end_loc, target_norm2)
                    piece_dilated = self._linear_path_between_locations(
                        loc1=loc1,
                        loc2=loc2,
                        norm_in_space=None,  # the points may have distinct norms after dilation
                        facet_idx=piece.facet_idx,
                        sector_idx=piece.sector_idx,
                    )
                    # Associate, arbitrarily, with the length in space before dilation.
                    piece_dilated.length_in_space = piece.length_in_space
                    path_ball[idx] = piece_dilated
                # Sanity check: the last factor must be 1.
                if not np.isclose(target_norm2, x_norm):
                    raise ValueError(
                        f"In TriangulationBall.circular_path, inconsistent final factor: {target_norm2} vs {x_norm}."
                    )
        return path_ball

    def _split_linear_path_in_sector(
        self, loc1: LocationBall, loc2: LocationBall
    ) -> list[LinearPathBall]:
        """Split a linear path piece into smaller pieces, each contained in a single simplex of the ball."""
        # Sanity check: points must have equal norm.
        x_spc = loc1.point_in_space
        y_spc = loc2.point_in_space
        x_norm, y_norm = float(np.linalg.norm(x_spc)), float(np.linalg.norm(y_spc))
        if abs(x_norm - y_norm) > BALL_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationBall._split_linear_path_in_sector, distinct norms: {x_norm} vs {y_norm}."
            )
        # Sanity check: both points must lie in the same sector.
        if loc1.sector_idx != loc2.sector_idx:
            raise ValueError(
                f"In TriangulationBall._split_linear_path_in_sector, points are in different sectors: "
                f"{loc1.sector_idx} vs {loc2.sector_idx}."
            )
        sector_idx = loc1.sector_idx

        # Walk on the triangulation.
        x = loc1.point_in_complex
        y = loc2.point_in_complex
        x_facet_idx = loc1.facet_idx
        y_facet_idx = loc2.facet_idx

        # If both points lie in the same simplex, return the piece as is.
        if x_facet_idx == y_facet_idx:
            piece = self._linear_path_between_locations(
                loc1, loc2, x_norm, x_facet_idx, sector_idx
            )
            return [piece]
        # Otherwise, walk from x to y.
        else:
            # Only outer facets
            facet_idx_in_sector = self.sector_to_facets[sector_idx][:-1]
            # Get paths of facets to cross.
            if x_facet_idx < y_facet_idx:
                facet_idx_path = [
                    idx
                    for idx in facet_idx_in_sector
                    if x_facet_idx <= idx < y_facet_idx
                ]
            else:
                facet_idx_path = [
                    idx
                    for idx in facet_idx_in_sector
                    if y_facet_idx < idx <= x_facet_idx
                ]
                facet_idx_path = reversed(facet_idx_path)
            # Walk
            path = []
            current_loc = loc1
            for facet_idx in facet_idx_path:
                # Recast loc into the current facet.
                current_loc = self._change_location_facet(
                    current_loc, facet_idx, sector_idx
                )
                # Find intersection.
                verts = self.vertices[self.facets[facet_idx]]
                t_in, t_out = intersection_line_simplex(x=x, y=y, vertices=verts)
                # Define next point.
                pt_next = x + t_out * (y - x)
                next_loc = self._point_location_in_facet(pt_next, facet_idx, sector_idx)
                # Save the piece of path.
                piece = self._linear_path_between_locations(
                    current_loc, next_loc, x_norm, facet_idx, sector_idx
                )
                path.append(piece)
                current_loc = next_loc
            # Sanity check: we must have reached loc2.
            current_loc = self._change_location_facet(
                current_loc, loc2.facet_idx, sector_idx
            )
            # Last piece to loc2
            piece = self._linear_path_between_locations(
                current_loc, loc2, x_norm, loc2.facet_idx, sector_idx
            )
            path.append(piece)
            # Sanity check: the lengths (in Euclidean ball) must be equal.
            length_path = sum(piece.length_in_space for piece in path)
            distance = np.linalg.norm(x_spc - y_spc)
            distance = euclidean_to_geodesic_distance(distance, x_norm)
            if abs(length_path - distance) > SPHERE_TOL_LOCATION:
                raise ValueError(
                    f"In TriangulationBall._split_linear_path_in_sector, total lengths do not coincide:"
                    f" {length_path} vs {distance}, {abs(length_path - distance)}."
                )
            return path

    def _change_location_facet(
        self, loc: LocationBall, new_facet_idx: int, sector_idx: int
    ) -> LocationBall:
        """Change the facet of a location, updating barycentric coordinates accordingly. Assumes the point lies in
        the new facet, otherwise raise an error."""
        # Sanity check: new facet must belong to sector.
        if new_facet_idx not in self.sector_to_facets[sector_idx]:
            raise ValueError(
                f"In TriangulationBall._change_location_facet, inconsistent sectors: "
                f"{new_facet_idx} not in {self.sector_to_facets[sector_idx]}."
            )
        # If the facet is the same, return the location as is.
        if loc.facet_idx == new_facet_idx:
            return loc
        # Check that the point lies in the new facet.
        TOL = 1e-9
        bary_dict = {
            v: bary
            for v, bary in zip(self.facets[loc.facet_idx], loc.bary_coords)
            if bary > TOL
        }
        if not all(v in self.facets[new_facet_idx] for v in bary_dict):
            raise ValueError(
                f"In TriangulationBall._change_location_facet, point does not lie in new facet {new_facet_idx} wrt "
                f"tolerance {TOL}: {loc.bary_coords}, {self.facets[new_facet_idx]}, {self.facets[loc.facet_idx]}."
            )
        # Compute new barycentric coordinates.
        bary_coords_change = np.array(
            [bary_dict.get(v, 0.0) for v in self.facets[new_facet_idx]]
        )
        # Create new location.
        loc_change = LocationBall(
            apothem=loc.apothem,
            point_in_complex=loc.point_in_complex,
            point_in_space=loc.point_in_space,
            facet_idx=new_facet_idx,
            bary_coords=bary_coords_change,
            sector_idx=loc.sector_idx,
        )
        return loc_change

    # --- Ray-arc-climb path -------------------------------------------------------------------------------------------

    def path_ray_arc_climb(
        self,
        loc1: LocationBall,
        loc2: LocationBall,
        norm_intermediary: float,
    ) -> tuple[list[LinearPathBall], list[LinearPathBall], list[LinearPathBall]]:
        """
        ...
        """
        # Sanity check: dimension must be at least 2.
        if self.dimension == 1:
            raise NotImplementedError(
                "In TriangulationBall.equiconnecting_path, not implemented for 1-dimensional balls."
            )
        # Sanity check: norm_intermediary must be between pt1 and pt2.
        pt1 = loc1.point_in_space
        pt2 = loc2.point_in_space
        norm1 = float(np.linalg.norm(pt1))
        norm2 = float(np.linalg.norm(pt2))
        if (
            not norm1 - BALL_TOL_LOCATION
            <= norm_intermediary
            <= norm2 + BALL_TOL_LOCATION
        ):
            raise ValueError(
                f"In TriangulationBall.equiconnecting_path, norm_intermediary must be in [{norm1}, {norm2}], got {norm_intermediary}."
            )
        # (1) Get path from pt1: ray.
        # (1.1) Get path.
        ray = self._push_from_origin(loc1, target_norm=norm_intermediary)
        # (1.2) Get end location.
        # ray_end_loc = ray[-1].end_loc if ray else loc1
        ray_end_loc = ray[-1].end_loc
        # (2) Get path from y: climb
        # (2.1) Get path.
        climb = self._pull_to_origin(loc2, target_norm=norm_intermediary)
        # (2.2) Get end location.
        # climb_end_loc = climb[-1].end_loc if climb else loc2
        climb_end_loc = climb[-1].end_loc
        # (2.3) Reverse climb.
        climb = list(reversed(climb))
        for pce in climb:
            pce.start_loc, pce.end_loc = pce.end_loc, pce.start_loc

        # (3) Get circular path.
        # (3.1) If the ball has dimension 2 or if the points lie in the inner layer, directly draw a circular path.
        if norm_intermediary <= BALL_RADIUS_INNER_LAYER or self.dimension == 2:
            arc = self.circular_path(x=ray_end_loc, y=climb_end_loc)
        # (3.2) Otherwise, first connect to representative point in concentric sphere.
        else:
            # (3.2.1) Representative point of ray end.
            loc1_proj = self._get_representative_loc(ray_end_loc)
            path1 = self._split_linear_path_in_sector(ray_end_loc, loc1_proj)
            # (3.2.2)  Representative point of climb end.
            loc2_proj = self._get_representative_loc(climb_end_loc)
            path2 = self._split_linear_path_in_sector(loc2_proj, climb_end_loc)
            # (3.2.3) Concatenate paths.
            arc = self.circular_path(x=loc1_proj, y=loc2_proj)
            arc = path1 + arc + path2
        return ray, arc, climb

    def _get_representative_loc(self, loc: LocationBall) -> LocationBall:
        """Get corresponding representative point, i.e., point of same norm in the same sector, with outer vertices
        coordinates equalized."""
        loc_proj = self.scale_location(
            loc=self._get_inner_loc(loc),
            target_norm=float(np.linalg.norm(loc.point_in_space)),
        )
        return loc_proj

    def _get_inner_loc(self, loc: LocationBall) -> LocationBall:
        """Get corresponding inner point. This is the projection of x on the inner subsimplex."""
        # Sanity check: the point cannot be too close to the boundary.
        if np.linalg.norm(loc.point_in_space) > 1 - BALL_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationBall._get_inner_loc, point too close ot boundary: {loc}"
            )
        # Get inner simplex.
        facet = self.facets[loc.facet_idx]
        # Get inner barycentric coordinates. They must be normalized, to sum to 1.
        # The inner vertices are those with index >= cone_idx.
        bary_coords_inner = [
            loc.bary_coords[i] if v >= self.cone_idx else 0.0
            for i, v in enumerate(facet)
        ]
        bary_coords_inner = np.array(bary_coords_inner)
        bary_coords_inner /= np.sum(bary_coords_inner)
        # Convert barycentric coordinates to point in complex.
        x_inner = barycentric_to_euclidean_coordinates(
            vertices=self.vertices[facet], bary_coords=bary_coords_inner
        )
        apothem = self.tr_sphere.apothem_from_facet(
            x=x_inner / np.linalg.norm(x_inner), facet_idx=loc.sector_idx
        )
        # Create location.
        inner_loc = LocationBall(
            apothem=apothem,
            point_in_complex=x_inner,
            point_in_space=x_inner / apothem,
            facet_idx=loc.facet_idx,
            bary_coords=bary_coords_inner,
            sector_idx=loc.sector_idx,
        )
        return inner_loc

    def _push_from_origin(
        self, loc: LocationBall, target_norm: float
    ) -> list[LinearPathBall]:
        """
        Move the point x away from the origin, by following the ray emanating from it. That is to say, through radial
        normalization. Note that this path descends to the quotient (of boundary vertices of the ball). The variable "x"
        corresponds to the point in Euclidean ball.
        """
        norm_spc = float(np.linalg.norm(loc.point_in_space))
        # (1) First case: point is already at target norm.
        if abs(norm_spc - target_norm) < BALL_TOL_LOCATION:
            # Return constant path.
            return [
                self._linear_path_between_locations(
                    loc1=loc,
                    loc2=loc,
                    norm_in_space=0.0,
                    facet_idx=loc.facet_idx,
                    sector_idx=loc.sector_idx,
                )
            ]
        # Sanity check: point cannot be too close to origin.
        if norm_spc < BALL_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationBall._push_from_origin, point too close to origin: {norm_spc}."
            )
        # Sanity check: norm must not decrease.
        if norm_spc > target_norm + BALL_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationBall._push_from_origin, inconsistent norms: {norm_spc} > {target_norm}."
            )
        # (2) First case: path crosses the inner sphere.
        if norm_spc < BALL_RADIUS_INNER_LAYER < target_norm:
            loc_inner = self.scale_location(loc, BALL_RADIUS_INNER_LAYER)
            path_inner = self._push_from_origin(loc, BALL_RADIUS_INNER_LAYER)
            path_outer = self._push_from_origin(loc_inner, target_norm)
            return path_inner + path_outer

        # (3) Second case: path stays in the same layer (inner or outer).
        else:
            # Dilate location.
            end_loc = self.scale_location(loc, target_norm)
            # Create piece of path.
            piece = self._linear_path_between_locations(
                loc1=loc,
                loc2=end_loc,
                norm_in_space=None,
                facet_idx=None,
                sector_idx=loc.sector_idx,
            )
            # Add length. Note that target_norm - norm_spc = length_in_complex / loc.apothem.
            length_in_space = target_norm - norm_spc
            piece.length_in_space = length_in_space
            return [piece]

    def _pull_to_origin(
        self, loc: LocationBall, target_norm: float
    ) -> list[LinearPathBall]:
        """
        Move a point towards the origin, through a path adapted to the triangulated ball. More precisely, we implement a
        path that descends to the quotient (of boundary vertices of the ball). It is defined in two steps:
            - In the outer annulus of the ball, the point follows a linear path in the simplex (the segment from x to
                its "inner point", obtained by zeroing the barycentric coordinates at vertices on the sphere).
            - In the inner disc, the point simply follows the ray to origin (radial normalisation).
        The path is not well-defined when x has unit norm (lies on the boundary), since several "inner points" may
        exist. In this case, an error is returned.

        The input location must contain the field "simplex" and "bary_coords".

        Main steps:
            (1) If the point belongs to outer layer, follow a linear path in simplex.
                (1.1) Get corresponding inner point.
                    (1.1.1) Get inner simplex.
                    (1.1.2) Get inner barycentric coordinates. They must be normalized to sum to 1.
                    (1.1.3) Convert barycentric coordinates to point in Euclidean ball.
                (1.2) If the requested point lies in the outer layer, interpolate between x and x_inner.
                (1.3) Otherwise, follow the ray, starting from x_inner.
            (2) If the point belongs to inner layer, follow the ray emanating from origin.
        """
        norm_spc = float(np.linalg.norm(loc.point_in_space))
        # (1) Sanity checks.
        # Sanity check: norm must not increase.
        if norm_spc < target_norm - BALL_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationBall._pull_to_origin, inconsistent norms: {norm_spc} < {target_norm}."
            )
        # Sanity check: point cannot be too close to boundary.
        if norm_spc > 1 - BALL_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationBall._pull_to_origin, point too close to boundary: {norm_spc}."
            )
        # (2) First case: point is already at target norm.
        if abs(norm_spc - target_norm) < BALL_TOL_LOCATION:
            # Return constant path.
            return [
                self._linear_path_between_locations(
                    loc1=loc,
                    loc2=loc,
                    norm_in_space=0.0,
                    facet_idx=loc.facet_idx,
                    sector_idx=loc.sector_idx,
                )
            ]
        # (3) If point belongs to inner ball, follow the ray to origin.
        if norm_spc < BALL_RADIUS_INNER_LAYER + BALL_TOL_LOCATION:
            # end_loc = self.scale_location(loc, target_norm / norm_spc)
            end_loc = self.scale_location(loc, target_norm)
            piece = self._linear_path_between_locations(
                loc1=loc,
                loc2=end_loc,
                norm_in_space=None,
                facet_idx=loc.facet_idx,
                sector_idx=loc.sector_idx,
            )
            # Add length in space.
            piece.length_in_space = norm_spc - target_norm
            return [piece]
        # (4) If point belongs to outer shell, follow a linear path in outer shell.
        else:
            # (4.1) Get corresponding inner point. This is the projection of x on the inner subsimplex.
            # (4.1.1) Get inner simplex.
            facet = self.facets[loc.facet_idx]
            # (4.1.2) Get inner barycentric coordinates. They must be normalized, to sum to 1.
            # The inner vertices are those with index >= cone_idx.
            bary_coords_inner = [
                loc.bary_coords[i] if v >= self.cone_idx else 0.0
                for i, v in enumerate(facet)
            ]
            bary_coords_inner = np.array(bary_coords_inner)
            bary_coords_inner /= np.sum(bary_coords_inner)
            # (4.1.3) Convert barycentric coordinates to point in complex.
            x_inner = barycentric_to_euclidean_coordinates(
                vertices=self.vertices[facet], bary_coords=bary_coords_inner
            )
            # (4.2) If target point belongs to inner ball, go until x_inner, then follow the ray to target.
            if target_norm < BALL_RADIUS_INNER_LAYER:
                apothem = self.tr_sphere.apothem_from_facet(
                    x=x_inner / np.linalg.norm(x_inner), facet_idx=loc.sector_idx
                )
                inner_loc = LocationBall(
                    apothem=apothem,
                    point_in_complex=x_inner,
                    point_in_space=x_inner / apothem,
                    facet_idx=loc.facet_idx,
                    bary_coords=bary_coords_inner,
                    sector_idx=loc.sector_idx,
                )
                piece = self._linear_path_between_locations(
                    loc1=loc,
                    loc2=inner_loc,
                    norm_in_space=None,
                    facet_idx=loc.facet_idx,
                    sector_idx=loc.sector_idx,
                )
                # QUICK FIX: add length in space.
                piece.length_in_space = norm_spc - BALL_RADIUS_INNER_LAYER
                # QUICK FIX END
                path_outer = [piece]
                path_inner = self._pull_to_origin(inner_loc, target_norm)
                return path_outer + path_inner
            # (4.3) Otherwise, target point belongs to outer layer.
            # We use here the property that radial normalization, restricted to sectors, transforms spheres into
            # hyperplanes parallels to the sector.
            else:
                # Create equation with new offset.
                equation = self.tr_sphere.equations[loc.sector_idx].copy()
                equation[-1] = equation[-1] * target_norm
                # Compute intersection point.
                end_cpx = intersection_line_hyperplane(
                    x=loc.point_in_complex, y=x_inner, equation=equation
                )
                # Create location for the end point.
                # We deduce the apothem via norm(pt_in_space) = norm(pt_in_complex) / apothem.
                end_cpx_norm = float(np.linalg.norm(end_cpx))
                end_spc = end_cpx * target_norm / end_cpx_norm
                end_apo = end_cpx_norm / target_norm
                _, end_bary_coords = project_onto_affine_subspace(
                    end_cpx, self.vertices[self.facets[loc.facet_idx]]
                )
                end_loc = LocationBall(
                    apothem=end_apo,
                    point_in_complex=end_cpx,
                    point_in_space=end_spc,
                    facet_idx=loc.facet_idx,
                    bary_coords=end_bary_coords,
                    sector_idx=loc.sector_idx,
                )
                # Join locations by a linear path.
                piece = self._linear_path_between_locations(
                    loc1=loc,
                    loc2=end_loc,
                    norm_in_space=None,
                    facet_idx=loc.facet_idx,
                    sector_idx=loc.sector_idx,
                )
                # Add length in space.
                piece.length_in_space = norm_spc - end_cpx_norm
                return [piece]

    def equiconnecting_path(
        self,
        x: Union[PointInSpace, LocationBall],
        y: Union[PointInSpace, LocationBall],
    ) -> list[LinearPathBall]:
        """Draw a circular path between two points in the triangulated ball. See TriangulationSphere.circular_path."""
        # Sanity check: dimension must be at least 2.
        if self.dimension == 1:
            raise NotImplementedError(
                "In TriangulationBall.equiconnecting_path, not implemented for 1-dimensional balls."
            )

        # (1) Compute locations if needed.
        # First point.
        if isinstance(x, PointInSpace):
            x_loc = self.point_location(x)
        elif isinstance(x, LocationBall):
            x_loc = x
            x = x_loc.point_in_space
        else:
            raise TypeError(
                f"In TriangulationBall.equiconnecting_path, expected PointInSpace or LocationBall for x, got {type(x)}."
            )
        # Second point.
        if isinstance(y, PointInSpace):
            y_loc = self.point_location(y)
        elif isinstance(y, LocationBall):
            y_loc = y
            y = y_loc.point_in_space
        else:
            raise TypeError(
                f"In TriangulationBall.equiconnecting_path, expected PointInSpace or LocationBall for y, got {type(y)}."
            )

        # (2) Switch points if needed, so that x is the one closer to the origin.
        x_norm = float(np.linalg.norm(x))
        y_norm = float(np.linalg.norm(y))
        norm_max = max(x_norm, y_norm)
        norm_min = min(x_norm, y_norm)
        switch = False
        if x_norm > y_norm:
            x_loc, y_loc = y_loc, x_loc
            # x_norm, y_norm = y_norm, x_norm
            switch = True

        # (3) Define default parameter.
        intermediary_norm = parameter_intermediary_norm(norm_min, norm_max)

        # (4) Create paths.
        ray, arc, climb = self.path_ray_arc_climb(
            x_loc, y_loc, norm_intermediary=intermediary_norm
        )

        # (4) Switch back if needed.
        def reverse_path(path: list[LinearPathBall]) -> list[LinearPathBall]:
            reversed_path = list(reversed(path))
            for piece in reversed_path:
                piece.start_loc, piece.end_loc = piece.end_loc, piece.start_loc
            return reversed_path

        if switch:
            ray, climb = climb, ray
            ray = reverse_path(ray)
            arc = reverse_path(arc)
            climb = reverse_path(climb)

        path = ray + arc + climb
        return path

    # --- Equiconnecting map -------------------------------------------------------------------------------------------

    def equiconnecting_map(
        self,
        loc1: Union[LocationBall, LocationBallComplex],
        loc2: Union[LocationBall, LocationBallComplex],
        t: float,
    ) -> LocationBall:
        # (1) Turn into full locations, if not already.
        # First location.
        if isinstance(loc1, LocationBall):
            pass
        elif (
            isinstance(loc1, LocationBallComplex)
            or isinstance(loc1, LocationCW)
            or isinstance(loc1, Location)
        ):
            loc1 = self.location_complex_to_full(loc1)
        else:
            raise TypeError(
                f"In TriangulationBall.equiconnecting_map, expected a location for loc1, got {type(loc1)}."
            )
        # Second location.
        if isinstance(loc2, LocationBall):
            pass
        elif (
            isinstance(loc2, LocationBallComplex)
            or isinstance(loc2, LocationCW)
            or isinstance(loc2, Location)
        ):
            loc2 = self.location_complex_to_full(loc2)
        else:
            raise TypeError(
                f"In TriangulationBall.equiconnecting_map, expected a location for loc2, got {type(loc2)}."
            )
        # (2) Interpolate linearly in the Euclidean ball (not the polyhedron).
        x_spc = loc1.point_in_space
        y_spc = loc2.point_in_space
        z_spc = (1 - t) * x_spc + t * y_spc
        loc = self.point_location(z_spc)
        return loc

    # --- Lift locations -----------------------------------------------------------------------------------------------

    def location_complex_to_full(self, loc: LocationBallComplex) -> LocationBall:
        """Converts a location in the simplicial complex (simplex and barycentric coordinates) into a full location
        (containing apothem, point in complex, point in space, and sector index)."""
        # Identify point in polyhedron.
        pt_cpx = barycentric_to_euclidean_coordinates(
            vertices=self.vertices[loc.simplex], bary_coords=loc.bary_coords
        )
        # Special case: if the point is the origin.
        pt_cpx_norm = np.linalg.norm(pt_cpx)
        if np.linalg.norm(pt_cpx_norm) < BALL_TOL_LOCATION:
            # Take any facet that contains the origin (the coning point).
            sector_idx = 0
            facet_idx = self.sector_to_facets[sector_idx][-1]
            # Define barycentric coordinates accordingly.
            bary_coords = [
                1.0 if v == self.cone_idx else 0.0 for v in self.facets[facet_idx]
            ]
            bary_coords = np.array(bary_coords)
            loc = LocationBall(
                apothem=1.0,
                point_in_complex=pt_cpx,
                point_in_space=pt_cpx,
                facet_idx=facet_idx,
                bary_coords=bary_coords,
                sector_idx=sector_idx,
            )
            return loc

        # (2)
        # (2.1) Identify sector.
        sector_idx = self.simplex_to_sector_idx(loc.simplex)
        # (2.2) Compute apothem.
        apothem = self.tr_sphere.apothem_from_facet(pt_cpx / pt_cpx_norm, sector_idx)
        # (2.3) Obtain the point in space.
        pt_spc = pt_cpx / apothem
        # (2.4) Identify facet and index.
        # Take any facet that contains the simplex.
        codimension = self.dimension - (len(loc.simplex) - 1)
        if codimension > 0:
            facet, _ = self.st.get_cofaces(loc.simplex, codimension)[0]
        else:
            facet = loc.simplex
        # Identify facet index from the sector.
        facet = tuple(sorted(facet))
        facet_idx = next(
            idx
            for idx in self.sector_to_facets[sector_idx]
            if facet == tuple(sorted(self.facets[idx]))
        )
        if facet_idx is None:
            raise ValueError(
                f"In TriangulationBall.location_complex_to_full, cannot identify facet index from sector "
                f"{sector_idx} and facet {facet}."
            )
        # (2.5) Update the barycentric coordinates accordingly.
        facet = self.facets[facet_idx]
        bary_coords_dict = dict(zip(loc.simplex, loc.bary_coords))
        bary_coords_full = [bary_coords_dict.get(v, 0.0) for v in facet]
        bary_coords_full = np.array(bary_coords_full)
        # Sanity check: barycentric coordinates must sum to 1.
        if not np.isclose(np.sum(bary_coords_full), 1.0):
            raise ValueError(
                f"In TriangulationBall.location_complex_to_full, barycentric coordinates do not sum to 1: "
                f"{loc.bary_coords} -> {bary_coords_full}."
            )

        # Build the result.
        loc_full = LocationBall(
            apothem=apothem,
            point_in_complex=pt_cpx,
            point_in_space=pt_spc,
            facet_idx=facet_idx,
            bary_coords=bary_coords_full,
            sector_idx=sector_idx,
        )
        return loc_full

    def simplex_to_facet_and_sector_idx(self, simplex: list[int]) -> tuple[int, int]:
        # Find sector.
        sector_idx = self.simplex_to_sector_idx(simplex)
        # Find facet by parsing all facets in sector.
        simplex = set(simplex)
        for facet_idx in self.sector_to_facets[sector_idx]:
            if simplex.issubset(self.facets[facet_idx]):
                break
        else:
            raise ValueError(
                f"In TriangulationBall.simplex_to_facet_and_sector_idx, no facet found for {simplex}."
            )
        return facet_idx, sector_idx

    def simplex_to_sector_idx(self, simplex: list[int]) -> int:
        """Given a simplex of the ball (list of vertex indices), return the index of the sector (facet of the
        sphere). This function allows to avoid pre-defining a dictionary from simplices/facets to sectors.
        """
        # Convert each inner point into corresponding outer point.
        simplex_outer = set()
        for v in simplex:
            if v < self.cone_idx:
                simplex_outer.add(v)
            if v == self.cone_idx:
                continue
            if v > self.cone_idx:
                simplex_outer.add(v - self.cone_idx - 1)  # -1 OR NOT?
        simplex_outer = list(simplex_outer)
        # Sanity check: the simplex cannot be empty.
        if not simplex_outer:
            raise ValueError(
                f"In TriangulationBall.simplex_to_sector_idx, empty outer simplex: {simplex_outer} from {simplex}."
            )
        # Find a facet of the sphere containing the simplex.
        codimension = self.tr_sphere.dimension - (len(simplex_outer) - 1)
        if codimension > 0:
            # Take any coface of appropriate dimension.
            simplex_outer, _ = self.tr_sphere.st.get_cofaces(
                simplex_outer, codimension
            )[0]
        else:
            # Otherwise, it is already a facet.
            pass
        sector_idx = self.tr_sphere.facet_to_index(simplex_outer)
        return sector_idx

    def equiconnecting_map_domain_carrier(
        self,
        locations: list[LocationBall],
        pairwise_distances: np.ndarray,
        lipschitz_constant: float,
    ) -> tuple[bool, Optional[list[list[int]]]]:
        """
        We use the lemma: given two maps f,g: sigma -> R^n with f lambda-Lipschitz and g linear, one has
                ||f-g|| <= ||f-g||_{vertices} + lambda * diam(sigma) * dim(sigma) / ( dim(sigma) + 1 )
        On the other hand, the equiconnecting map is well-defined for pairs of points at distance at most
                rho_in
        Hence we look for vertices w = g(v) such that
                ||f(v)-g(v)|| <= rho_in - lambda * diam(sigma) * dim(sigma) / ( dim(sigma) + 1 )

        We shall choose only vertices in the carrier of f(v).

        Can also be used for only one location in "locations", as long as "pairwise_distances" is complete.
        """
        # Compute a security ball around the simplex.
        centroid = np.mean([loc.point_in_space for loc in locations], axis=0)
        centroid_norm = np.linalg.norm(centroid)
        delta = np.mean(pairwise_distances, axis=0).max()
        delta_scaled = delta * lipschitz_constant
        # If does not attain the origin.
        if centroid_norm - delta_scaled > 0:
            return True, [self.facets[loc.facet_idx] for loc in locations]
        else:
            # If intermediary points lie in protected inner ball.
            norm_min = abs(centroid_norm - delta_scaled)
            norm_max = centroid_norm + delta_scaled
            norm_intermediary = parameter_intermediary_norm(norm_min, norm_max)
            if norm_intermediary < BALL_RADIUS_INNER_LAYER - BALL_OFFSET_INNER_DISK:
                return True, [self.facets[loc.facet_idx] for loc in locations]
            # Otherwise, check that it stays in a hemi-disk
            return False, None

    def equiconnecting_map_domain_boundary(
        self,
        locations: list[LocationBall],
        pairwise_distances: np.ndarray,
        lipschitz_constant: float,
    ) -> tuple[bool, Optional[list[list[int]]]]:
        """We want to avoid the origin here."""
        # Identify inner vertices.
        admissible_vertices = []
        for loc in locations:
            carrier = self.facets[loc.facet_idx]
            loc_adm_vtx = [v for v in carrier if v != self.cone_idx]
            admissible_vertices.append(loc_adm_vtx)
        return True, admissible_vertices


class TriangulationCW:
    """
    Class representing a CW complex triangulation. It serves to initialize a complex with only one point, and glue
    TriangulationBall objects on it recursively. Except when initialized, a TriangulationCW points to two other objects:
        - tr_base: The previous TriangulationCW object, on which a ball is glued.
        - tr_ball: The TriangulationBall object that is glued.
    In particular, the vertices of tr_base are conserved (same indices). The vertices in tr_ball are renamed.

    This implementation also works if "tr_base" is another object (e.g., TriangulationSphere or TriangulationBall), as
    long as they possess the attributes "_point_location" and "equiconnecting_map".

    When first initialized (0-cell), only the attributes "st", "facets" and "cell_data" are defined. For higher
    dimension, all the attributes (in slots) are defined. We point out that this implementation only supports CW
    complexes with only one 0-cell. Different from TriangulationSphere and TriangulationBall, the attribute "facets"
    is not a numpy array but a list. This is because the simplicial complex obtained here may not be pure (maximal
    simplices of different dimension).

    The point location is obtained through the homotopy equivalence between mapping cones, with homotopy coming from an
    equiconnecting map. Except for the 1-cell, for which we use a direct gluing. See TriangulationCW.point_location
    for further details. We point out that the method self.point_location requires as an input a point "x" of type
    "PointInManifold". This is a custom alias, consequence of the fact that the "latent space" to encode the manifold
    may not be simpy a Euclidean space, but any set, and potentially depending on the cell. For instance, we considered
    the following encoding of manifolds (found in the module "cells"):
        - Real projective space: square matrices of size one plus dimension of the cell (encode projection matrices).
        - Complex projective space: vectors of length the dimension of the cell.
        - Grassmannian: pairs of a matrix (encode a plane) and a list of integers (encode its Schubert symbol). While
            the Schubert symbol is a function of the plane, and could be recomputed from it, we choose to join it to the
            plane, to minimize computations.
        - Orthogonal group: a triple of a matrix (the rotation matrix), a list of vectors and a list of integers (both
            encoding the decomposition of the rotation into product of reflections).
    The custom type "PointInManifold" is handled by the methods in "cell_data", namely:
        - cell_data.inverse_characteristic_map: PointInManifold -> np.ndarray
        - cell_data.gluing_map: np.ndarray -> PointInManifold
        - cell_data.domain: PointInManifold -> bool

    Attributes:
        st (gudhi.SimplexTree): The simplicial complex.
        cell_idx (int):
        dimension (int): The dimension of the simplicial complex.
        facets (list): The facets (maximal simplices) of the complex.
        cell_data (CellData): Data of the current cell being glued.
        tr_ball (TriangulationBall): The triangulation of the ball being glued.
        tr_base (TriangulationCW): The base CW complex to which the new cell is glued.
        simplicial_characteristic_map (dict): Map from the vertices of the ball (self.tr_ball) to the current
            triangulation (self.tr). It indicates how the boundary vertices of the ball have been glued to the base,
            and how the inner vertices are named in the cone.
        simplicial_characteristic_map_inverse (dict): Inverse of simplicial_characteristic_map. If a vertex has several
            preimages, it is associated to None.
        injectivity_radius:

    Methods:
        __init__: Initializes the CW complex.
        point_location: Locates a point in the CW complex (returns a simplex and barycentric coordinates).
        _quotient_out_location_ball: Updates a location wrt the quotient map.
        _interpolate_between_locations: Interpolates linearly between two locations.
    """

    __slots__ = (
        "st",
        "cell_idx",
        "dimension",
        "facets",
        "cell_data",
        "tr_ball",
        "tr_base",
        "simplicial_characteristic_map",
        "simplicial_characteristic_map_inv",
        "injectivity_radius",
    )

    st: SimplexTree
    cell_idx: int
    dimension: int
    facets: list[list[int]]
    cell_data: "CellData"  # type: ignore
    tr_ball: Optional[TriangulationBall]
    tr_base: Optional[Triangulation]
    simplicial_characteristic_map: Optional[dict[int, int]]
    simplicial_characteristic_map_inverse: Optional[dict[int, Union[int, None]]]
    injectivity_radius: Optional[float]

    # --- Initialization -----------------------------------------------------------------------------------------------

    def __init__(
        self,
        cell_data: "CellData",  # type: ignore
        tr_ball: Optional[TriangulationBall] = None,
        tr_base: Optional[Triangulation] = None,
        simplicial_gluing_map: Optional[list[int]] = None,
        verbose: bool = False,
    ) -> None:
        """
        Glue the ClassTriangulation tr_ball to tr_base, according to simplicial_map. The gluing comes from a CW
        structure, whose current cell is described in the data class cell_data.

        When cell_data.dimension is 0, the other arguments are optional. Otherwise, they are all required.

        Main steps:
            (1) Initialization when the cell has dimension 0.
            (2) Initialization when the cell has positive dimension.
                (2.1) Rename the vertices of the ball.
                (2.2) Create the glued simplicial complex.
                (2.3) Identify the facets.
                (2.4) Define the attributes.

        Parameters:
            cell_data (CellData): Data of the current cell being glued.
            tr_ball (TriangulationBall, optional): The triangulation of the ball being glued.
            tr_base (TriangulationCW, optional): The base CW complex to which the new cell is glued. Default is None.
            simplicial_gluing_map (list[int], optional): A map from the vertices of the boundary of the ball to the base.
                It indicates how to glue the ball on the base.
        """
        # Initial comment.
        if verbose:
            msg = "Triangulation of "
            msg += "mapping cone" if cell_data.dimension > 0 else "0-cell"
            sys.stdout.write(formatting_output(msg))
            sys.stdout.flush()

        # (1) Initialization when the cell has dimension 0.
        if cell_data.dimension == 0:
            self.st = SimplexTree()
            self.st.insert([0])
            self.cell_idx = 0
            self.facets = [[0]]
            self.tr_base = None
            self.dimension = cell_data.dimension
            self.cell_data = cell_data

        # (2) Initialization when the cell has positive dimension.
        else:
            # (2.1) Rename the vertices of the ball.
            # Define new index to add vertices. We suppose they have been introduced one by one, starting from 0.
            new_vertex_idx = tr_base.st.num_vertices()
            # Define the characteristic map.
            # First, insert the sphere (outer layer of the ball, whose vertices come first).
            simplicial_characteristic_map = {
                idx: simplicial_gluing_map[idx]
                for idx in range(len(tr_ball.tr_sphere.vertices))
            }
            # Then, insert the other vertices of the ball.
            nb_vertices_sphere = len(tr_ball.tr_sphere.vertices)
            nb_vertices_ball = len(tr_ball.vertices)
            for idx in range(nb_vertices_sphere, nb_vertices_ball):
                simplicial_characteristic_map[idx] = (
                    idx - nb_vertices_sphere + new_vertex_idx
                )
            # Define the inverse map.
            simplicial_characteristic_map_inv = {
                idx: list() for idx in simplicial_characteristic_map.values()
            }
            # Initialize on all vertices of the base complex (in case the simplicial map is not surjective).
            for v, _ in tr_base.st.get_skeleton(0):
                simplicial_characteristic_map_inv[v[0]] = list()
            # Fill with the map.
            for a, b in simplicial_characteristic_map.items():
                simplicial_characteristic_map_inv[b].append(a)
            # If a vertex has several or no preimages, it is associated to None.
            simplicial_characteristic_map_inv = {
                idx: idx_list[0] if len(idx_list) == 1 else None
                for idx, idx_list in simplicial_characteristic_map_inv.items()
            }
            # (2.2) Create the glued simplicial complex.
            # Copy the base.
            st = tr_base.st.copy()
            # Define new cell index.
            if hasattr(tr_base, "cell_idx"):
                cell_idx = tr_base.cell_idx + 1
            else:
                cell_idx = 1
            # Insert the ball (after identification of its boundary with the base).
            for facet in tr_ball.facets:
                facet_glued = [simplicial_characteristic_map[idx] for idx in facet]
                st.insert(simplex=facet_glued, filtration=cell_idx)

            # (2.3) Identify the facets.
            facets = get_facets_simplex_tree(st, pure=False)

            # (2.4) Define the attributes.
            self.cell_data = cell_data
            self.st = st
            self.cell_idx = cell_idx
            self.facets = facets
            self.tr_ball = tr_ball
            self.tr_base = tr_base
            self.simplicial_characteristic_map = simplicial_characteristic_map
            self.simplicial_characteristic_map_inv = simplicial_characteristic_map_inv
            self.injectivity_radius = np.pi

        # Print information.
        if verbose:
            glued_str = "glued" if self.cell_idx > 0 else "initialized"
            msg = (
                f"Dim/Verts/Facets/Splx = {self.st.dimension()}/{self.st.num_vertices()}/"
                f"{len(self.facets)}/{self.st.num_simplices()}. \033[35mCell #{self.cell_idx} {glued_str}.\033[0m\n"
            )
            sys.stdout.write(msg)
            sys.stdout.flush()

    # --- Utils --------------------------------------------------------------------------------------------------------

    def _lift_location_to_ball(
        self,
        loc: LocationCW,
    ) -> LocationBall:
        """
        Given a location on the complex, lift it to a location in the associated ball (i.e., after applying
        self.quotient_out_location, the initial location is retrieved). This encompasses lifting the simplex and the
        barycentric coordinates. We assume the following hypotheses:
            - the simplex contains at least one vertex v* in the inner part of the current cell,
            - the other vertices belong to lower cells.
        If the simplex is fully composed of vertices inside the current cell, then it admits a unique lift. Otherwise,
        several candidate may exist. Note that the initial assumption ensures that at least one lift exists.

        When some vertices belong to lower cells, several lifts may exist (this happens, when the simplicial gluing map
        is not injective). However, all the lifts belong to the star of v*, and in addition to the outer part of the
        ball. In this case, we arbitrarily select one of the lifts. Because of our implementation, it will be a facet of
        the ball.

        Next, given a lifted simplex, ambiguity may remain regarding the barycentric coordinates (this happens when the
        simplicial gluing map is not injective on the outer vertices of the lifted simplex). In this case, we select
        arbitrarily a lift of the barycentric coordinates. Namely, we choose the barycenter of the admissible lifts.
        Every other choice is possible---this does not affect the algorithm.

        Note that our implementation is precisely designed to tackle the ambiguity provoked by these non-unique lifts:
        the functions TriangulationBall._push_from_origin, _pull_to_origin and TriangulationCW.equiconnecting_map
        descends to the quotient. In general, the locus of preimages of a point, after quotient of the outer vertices of
        the simplex, is an affine subspace parallel to the outer face.

        Main steps:
            (1) Lift the simplex.
                (1.1) Identify facets that contain the location.
                (1.2) Select arbitrarily the first lift.
            (2) Lift the barycentric coordinates.
                (2.1) Create a from for barycentric coordinates wrt splx.
                (2.2) Deduce barycentric coordinates wrt the lift.
                (2.3) Save the barycentric coordinates wrt the lift as an array.
            (3) Complete the location.

        Parameters:
            loc (LocationCW): A dictionary containing the fields:
                - "simplex" (list[int]): The simplex in the CW complex.
                - "bary_coords" (np.ndarray): The barycentric coordinates of the point with respect to the simplex.

        Returns:
            LocationBall
        """
        # Sanity check: the simplex must contain at least one vertex in the inner part of the cell.
        splx = loc.simplex
        # Find vertices in the inner part of the cell.
        inner_verts = [
            self.simplicial_characteristic_map_inv[v]
            for v in splx
            if self._is_inner_vertex(v)
        ]
        if not inner_verts:
            raise ValueError(
                f"In TriangulationCW._lift_location_to_ball, {splx} lies on the boundary of the ball."
            )
        # (1) Lift the simplex.
        # Get maximal cofaces.
        codimension = self.tr_ball.st.dimension() - (len(inner_verts) - 1)
        if codimension > 0:
            cofacets = self.tr_ball.st.get_cofaces(inner_verts, codimension=codimension)
        else:
            cofacets = [(inner_verts, None)]
        # Identify the cofaces that contain the full simplex.
        splx_set = set(splx)
        for splx_lift, _ in cofacets:
            splx_quotient = set(
                [self.simplicial_characteristic_map[v] for v in splx_lift]
            )
            if splx_set.issubset(splx_quotient):
                break
        else:
            raise ValueError(
                f"In TriangulationCW._lift_location_to_ball, no lift found for simplex {splx}."
            )
        # Convert to lists.
        splx, splx_lift = list(splx), list(splx_lift)
        # (2.1) Create a dict for barycentric coordinates wrt splx.
        bary_coords_dict = {v: coord for v, coord in zip(loc.simplex, loc.bary_coords)}
        # (2.2) Deduce barycentric coordinates wrt the lift.
        # Some vertices may be repeated, in which case the coordinates are normalized. This corresponds to taking the
        # barycenter of the preimage of the point.
        for v in splx:
            idx = [w for w in splx_lift if self.simplicial_characteristic_map[w] == v]
            bary_coords_dict[v] /= len(idx)
        # Some vertices of the lift may not be in splx, hence do not appear in bary_coords_dict. They must be given
        # barycentric coordinate 0.
        for v in splx_lift:
            v_quotient = self.simplicial_characteristic_map[v]
            if v_quotient not in bary_coords_dict:
                bary_coords_dict[v_quotient] = 0.0
        # (2.3) Save the barycentric coordinates wrt the lift as an array.
        bary_coords_lift = np.array(
            [bary_coords_dict[self.simplicial_characteristic_map[v]] for v in splx_lift]
        )
        # Sanity check: barycentric coordinates must sum to 1.
        if not np.isclose(sum(bary_coords_lift), 1):
            raise ValueError(
                f"In TriangulationCW._lift_location_to_ball, barycentric coordinates do not sum to 1:"
                f" {loc.bary_coords} -> {bary_coords_lift}."
            )
        # Create location in ball.
        loc_ball: LocationBallComplex = LocationBallComplex(
            simplex=splx_lift,
            bary_coords=bary_coords_lift,
        )
        # (3) Complete the location.
        loc_ball: LocationBall = self.tr_ball.location_complex_to_full(loc_ball)
        return loc_ball

    def _is_inner_vertex(self, v: int) -> bool:
        """Find vertices in the inner part of the cell (those with label at least cone_idx)."""
        return self.simplicial_characteristic_map_inv[v] is not None

    def _quotient_out_location_ball(self, location_ball: LocationBall) -> LocationCW:
        """
        Take a dict "location_ball" (with keys "simplex" and "bary_coords") corresponding to the location of a point
        in the ball, and compute the corresponding location in the simplex after quotient, i.e., after gluing of the
        ball on the base. Namely, the inner vertices of the ball get renamed injectively, and the outer vertices get
        mapped to the base. If duplicate vertices are produced this way, merge them and sum their coordinates.

        Parameters:
            location_ball (LocationBall): A dict containing the location information in the triangulation of the ball.

        Returns:
            location_quotient (LocationCW): Adjusted location.
        """
        # Compute quotient barycentric coordinates.
        simplex_ball = self.tr_ball.facets[location_ball.facet_idx]
        vtx_to_quotient = (self.simplicial_characteristic_map[v] for v in simplex_ball)
        sums_dict = defaultdict(float)
        for v, c in zip(vtx_to_quotient, location_ball.bary_coords):
            sums_dict[v] += c
        # Keep only nonzero coordinates.
        sums_list = [(v, b) for v, b in sums_dict.items() if b > CW_TOL_LOCATION]
        # Define quotient simplex and coordinates.
        simplex_quotient, bary_coords_quotient = zip(*sums_list)
        # Numerical fix: normalize to 1.
        bary_coords_quotient = np.array(bary_coords_quotient)
        bary_coords_quotient /= np.sum(bary_coords_quotient)
        # Sanity check: simplex_quotient must be a simplex of the complex.
        if not self.st.find(simplex_quotient):
            raise ValueError(
                f"In TriangulationCW._quotient_out_location_ball, quotient simplex does not belong to the complex: "
                f"{simplex_quotient}."
            )
        # Create the output.
        location_quotient = LocationCW(
            simplex=simplex_quotient,
            bary_coords=bary_coords_quotient,
        )
        return location_quotient

    def _discard_inner_vertices_location(self, location: LocationCW) -> LocationCW:
        """Discard vertices belonging to the current cell."""
        simplex_disc = []
        bary_coords_disc = []
        for v, b in zip(location.simplex, location.bary_coords):
            if not self._is_inner_vertex(v):
                simplex_disc.append(v)
                bary_coords_disc.append(b)
        # Sanity checK: the induced barycentrics cannot be too small.
        if np.sum(bary_coords_disc) < CW_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationCW._discard_inner_vertices_location, obtained almost zero barycentrics: "
                f"{location.simplex}->{simplex_disc}, {location.bary_coords}->{bary_coords_disc}"
            )
        # Numerical fix: normalize to 1.
        bary_coords_disc = np.array(bary_coords_disc, dtype="float64")
        bary_coords_disc /= np.sum(bary_coords_disc)
        # Create the output.
        location_disc = LocationCW(
            simplex=simplex_disc,
            bary_coords=bary_coords_disc,
        )
        return location_disc

    def to_triangulation(self) -> Triangulation:
        """Convert to a Triangulation object."""
        return Triangulation(
            parent=self,
            st=self.st,
            facets=self.facets,
            domain=self.domain,
            point_location=lambda x: self.point_location(x).to_location(self),
            equiconnecting_map=lambda x, y, t: self.equiconnecting_map(
                x, y, t
            ).to_location(),
            equiconnecting_map_domain=lambda x, y, t: True,
        )

    # --- Point location -----------------------------------------------------------------------------------------------

    def domain(self, x: PointInManifold) -> bool:
        """Check if the point belongs to the domain of one of the cells."""
        if self.tr_base is None:
            return self.cell_data.domain(x)
        else:
            return self.cell_data.domain(x) or self.tr_base.domain(x)

    def point_location(self, x: PointInManifold) -> LocationCW:
        """
        Locate a point in the CW complex. More precisely, implement the homotopy equivalence between mapping cones:
            - that built from the continuous gluing map given by the CW structure (self.cell_data.gluing_map),
            - from the map found by simplicial approximation (self.simplicial_characteristic_map restricted to boundary)
        We point out that one cannot simply locate a point by checking whether it belongs to the domain of the new cell,
        computing its location in the corresponding ball if so, and sending it to the base otherwise. Indeed, such a map
        would not be continuous (unless the cell has dimension 1). Instead, when the point belongs to the new cell, one
        uses a homotopy between the (continuous and simplicial) attaching maps. In standard simplicial approximation
        (to CW complexes), this is the linear homotopy (between points in common simplices). However, in our
        implementation, and to obtain better results, the homotopy comes from equiconnecting data for the mapping cone.

        Main steps:
            (1) Special case: Compute location when the cell has dimension 0.
            (2) Check that the point is in domain. Otherwise, send it to the base.
            (3) Special case: Compute location when the cell has dimension 1.
            (4) Compute location when the cell has dimension greater than 1.
                (4.1) If the point lies in the inner part of the ball, normalize and localize.
                    (4.1.1) Normalize the point.
                    (4.1.2) Locate in the ball.
                    (4.1.3) Deduce location after quotient.
                (4.2) If the point lies in the outer part of the ball, use the linear homotopy.
                    (4.2.1) Normalize the point.
                    (4.2.2) Locate in the ball.
                    (4.2.3) Deduce location after quotient.
                    (4.2.4) Locate in the base. No need for renaming or updating in this case.
                    (4.2.5) Interpolate between the locations

        Parameters:
            x (PointInManifold): The point to locate.

        Returns:
            LocationCW
        """
        # Sanity check: point must belong to domain.
        if not self.domain(x):
            raise ValueError(
                f"In TriangulationCW.point_location, the point does not belong to the domain of the complex: {x}."
            )

        # (1) Special case: Compute location when the cell has dimension 0.
        # The point must agree with the 0-cell, otherwise return an error.
        if self.cell_data.dimension == 0:
            if self.cell_data.domain(x):
                loc = LocationCW(
                    simplex=[0],
                    bary_coords=np.array([1]),
                )
                return loc
            else:
                raise ValueError(
                    f"In TriangulationCW.point_location, the point does not belong to the 0-cell: {x}."
                )

        # (2) Check that the point is in domain. Otherwise, send it to the base.
        if not self.cell_data.domain(x):
            return self.tr_base.point_location(x)

        # (3) Special case: Compute location when the cell has dimension 1.
        # This is done directly, without resorting to a homotopy equivalence between mapping cones.
        if self.cell_data.dimension == 1:
            # Get image of the point in ball (here, interval).
            x_ball = self.cell_data.inverse_characteristic_map(x)
            # Locate in ball.
            loc_ball = self.tr_ball.point_location(x_ball)
            # Deduce location after quotient (the endpoints are glued).
            loc_quotient = self._quotient_out_location_ball(loc_ball)
            return loc_quotient

        # (4) Compute location when the cell has dimension greater than 1.
        # This implements the explicit homotopy equivalence between mapping cones built from homotopic maps, found for
        # instance in Hatcher's book (consequence of Proposition 0.18). The ball is split into an inner disk and an
        # outer annulus, depending on the parameter RADIUS_HOMOTOPY_CONES.
        x_ball = self.cell_data.inverse_characteristic_map(x)
        x_ball_norm = np.linalg.norm(x_ball)
        # (4.1) If the point lies in the inner part of the ball, normalize and localize.
        if x_ball_norm <= CW_RADIUS_HOMOTOPY_CONE:
            # (4.1.1) Normalize the point. Remark: Do not use in-place modification x_ball /= RADIUS_HOMOTOPY_CONES,
            # otherwise the point would be modified in the outer environment.
            x_ball = x_ball / CW_RADIUS_HOMOTOPY_CONE
            # (4.1.2) Locate in the ball.
            loc_ball = self.tr_ball.point_location(x_ball)
            # (4.1.3) Deduce location after quotient.
            loc_quotient = self._quotient_out_location_ball(loc_ball)
            return loc_quotient
        # (4.2) If the point lies in the outer part of the ball, use the equiconnected-based homotopy.
        # More precisely, we have a homotopy H(y,t) between the continuous map f (found in self.cell_data.gluing_map)
        # and the simplicial map g (restriction to the boundary of in self.simplicial_characteristic_map, already
        # implemented in self._quotient_out_location_ball). One has H(y,0)=g(y) and H(y,1)=f(y). Given x_ball in the outer
        # annulus, the parameter t is found as its (normalized) norm (in [0,1]), and y as its projection on the
        # boundary. In particular, if x_ball lies on the boundary, then f is applied, and if it lies on the inner
        # sphere, then g is applied.
        else:
            # (4.2.1) Normalize the point. Remark: Do not use in-place modification x_ball /= x_ball_norm,
            # otherwise the point would be modified in the outer environment.
            x_ball = x_ball / x_ball_norm
            # (4.2.2) Locate in the ball and quotient out. This corresponds to the simplicial map g.
            # Locate in the ball.
            loc_simplicial_map = self.tr_ball.point_location(x_ball)
            # Deduce location after quotient.
            loc_simplicial_map = self._quotient_out_location_ball(loc_simplicial_map)
            # Numerical fix: discard vertices of the current cell.
            loc_simplicial_map = self._discard_inner_vertices_location(
                loc_simplicial_map
            )
            # (4.2.3) Locate in the base. No need for renaming in this case. This corresponds to the continuous map f.
            x_boundary_cell = self.cell_data.gluing_map(x_ball)
            loc_continuous_map = self.tr_base.point_location(x_boundary_cell)
            # (4.2.4) Define interpolation parameter (belongs to [0,1]).
            t = (x_ball_norm - CW_RADIUS_HOMOTOPY_CONE) / (1 - CW_RADIUS_HOMOTOPY_CONE)
            # (4.2.5) Apply equiconnecting map.
            loc_homotopy = self.tr_base.equiconnecting_map(
                loc_simplicial_map,
                loc_continuous_map,
                t,
            )
            return loc_homotopy

    # --- Equiconnecting map -------------------------------------------------------------------------------------------

    def equiconnecting_map(
        self,
        loc1: Union[Location, LocationCW],
        loc2: Union[Location, LocationCW],
        t: float,
    ) -> LocationCW:
        """
        This function implements the equiconnecting map Pi(x,y,t) on the simplicial complex, where the points are given
        via their locations. We suppose that the norm of x is lower than that of y, i.e., x is closer to the origin. The
        construction involves two intermediary points x' and y' of equal norm delta:
                ||x|| <= ||x'|| = delta = ||y'|| <= ||y||.
        More precisely, delta is obtained as the convex combination:
                delta = (1-s)*||x|| + s*||y||,
        with s depending on ||x|| and ||y||

        The points are obtained as follows:
            x': follow the ray emanating from origin in direction x, until reaching a point of norm delta,
            y': "climb" toward the origin, until reaching a point of norm delta. More precisely, this is done in
                two steps (in outer annulus, linear path to its "inner point", then linear toward origin).
        Next, the points x' and y' are then connected via:
            - the segment [x',y'] (seen on the disk) if they lie in the reduced inner disk (inner disk minus offset),
            - the arc (of constant norm) Arc(x',y') is they do not lie in the inner disk,
            - an interpolation between both paths otherwise (i.e., if they lie on inner disk but close to its boundary).
        Note that the arc (thus the last two paths) is not well-defined when the points x' and y' are antipodal. This is
        precisely why we introduce the first path, well-defined if the points are sufficiently close to the origin.
        This somewhat reminds the geodesics on the sphere, seeing the inner disk as a hemisphere.
        In summary, the path goes in three steps:
            (1) x -> x': radial path out of origin,
            (2) x' -> y': circular path,
            (3) y' -> y: "climb" toward origin.
        To each of these steps, we associate a duration proportional to the length of the path. For the radial paths (1)
        and (3), this is respectively ||x'||-||x|| and ||y||-||y||'. For (2), this is the length of the arc or segment,
        that we compute piecewise, in the polyhedron. If a simplex becomes a sliver after quotient (i.e., certain outer
        vertices are glued together), then we compute the length of the piece adequately. In particular, in 2-cells, a
        triangle may become a segment, and the horizontal length becomes 0.

        The definition above yields an equiconnecting map Pi on the "quotiented simplicial cone", ie, where the vertices
        of outer simplices are quotiented out. But to make it consistent with the equiconnecting data already defined on
        the boundary, Pi', one has to interpolate between both equiconnecting maps. This problem is similar to [Dyer &
        Eilenberg, An adjunction theorem for locally equiconnected spaces]. This is done by pushing the path toward the
        boundary. More precisely, given x and y, their path will undergo a modification if
                ||y|| > 1 - length of circular path between x' and y' (denoted theta).
        That is, if the endpoint is sufficiently close to the boundary (relative to the circular distance). We then
        consider the "pushed path". It depends on whether 1-||y|| in [0,theta/2] or 1-||y|| in [theta/2,theta],
        both parametrized as a parameter s in [0,1].
            - if 1-||y|| in [theta/2,theta]: define the interpolated norm delta = (1-s)*||y||+s*1, and the point x' and
                y' of norm delta. Then:
                    (1) x -> x': radial path out of origin,
                    (2) x' -> y': circular path,
                    (3) y' -> y: (inverse) radial path out of origin.
            - if 1-||y|| in [0,theta/2]: define the interpolated duration = (1-s)*theta+s*||x||, and the point x' and
                y' of norm 1. Then:
                    (1) x -> x': radial path out of origin,
                    (2) x' -> y': circular path, interpolated with lower path, for the interpolated duration,
                    (3) y' -> y: (inverse) radial path out of origin.
        """
        # Special case: cell of dimension 0.
        if self.cell_data.dimension == 0:
            loc = LocationCW(simplex=[0], bary_coords=np.array([1]))
            return loc
        # Sanity check: cell indices must be at most the current cell.
        cell_idx1 = int(self.st.filtration(loc1.simplex))
        cell_idx2 = int(self.st.filtration(loc2.simplex))
        if cell_idx1 > self.cell_idx or cell_idx2 > self.cell_idx:
            raise ValueError(
                f"In TriangulationCW.equiconnecting_map, cell indices too high: {cell_idx1} & {cell_idx2} vs {self.cell_idx}."
            )
        # Edge case: if t is 0 or 1, return the corresponding point.
        if np.isclose(t, 0):
            return loc1
        if np.isclose(t, 1):
            return loc2

        # (1) Special case: Compute location when the cell has dimension 1.
        # In this case, the homotopy is not performed first in the interval (ball of dim 1), but directly on the circle.
        if self.cell_data.dimension == 1:
            loc = self._equiconnecting_map_1cell(loc1, loc2, t)
            return loc

        # (2) Send to base if current cell is not the correct cell.
        if cell_idx1 != self.cell_idx and cell_idx2 != self.cell_idx:
            return self.tr_base.equiconnecting_map(loc1, loc2, t)

        # (3) Compute location when one of the points lies on the boundary.
        if min(cell_idx1, cell_idx2) < self.cell_idx:
            # (3.1) Order the points such that the second point lies on the boundary.
            if not cell_idx2 < self.cell_idx:
                loc1, loc2 = loc2, loc1
                t = 1 - t
            # (3.2) Lift first point to ball.
            # Lift location to ball.
            loc_ball = self._lift_location_to_ball(loc1)
            # Get distance of the point to the boundary of the ball.
            pt_ball_spc = loc_ball.point_in_space
            norm = float(np.linalg.norm(pt_ball_spc))
            dist_to_boundary = 1 - norm
            # Sanity check: the first point cannot be too close to origin.
            if norm < BALL_TOL_LOCATION:
                raise ValueError(
                    f"In TriangulationCW.equiconnecting_map, point too close to origin: {norm}."
                )
            # (3.3) Define path (radial on [0,dist_to_boundary], and lower equiconnecting map on [dist_to_boundary,1]).
            # (3.3.1) Identify piece.
            durations = [dist_to_boundary, 1 - dist_to_boundary]
            piece_idx, t_piece = identify_piece(durations, t)
            # (3.3.2) First piece: radial normalization away from origin.
            if piece_idx == 0:
                # Radial normalization.
                target_norm = (1.0 - t_piece) * norm + t_piece * 1
                loc_ball_pushed = self.tr_ball.scale_location(loc_ball, target_norm)
                # Quotient out location.
                loc_cw = self._quotient_out_location_ball(loc_ball_pushed)
                return loc_cw
            # (3.3.3) Second piece: equiconnecting map of lower cell.
            elif piece_idx == 1:
                # Radial normalization.
                loc_boundary = self.tr_ball.scale_location(loc_ball, 1.0)
                # Quotient out location.
                loc_boundary = self._quotient_out_location_ball(loc_boundary)
                # Send to lower cell.
                return self.tr_base.equiconnecting_map(loc_boundary, loc2, t_piece)

        # (4) Compute location when both points lie in the interior of the ball.
        if cell_idx1 == self.cell_idx and cell_idx2 == self.cell_idx:
            # (4.1) Lift locations to ball.
            # Lift locations.
            loc1_lift = self._lift_location_to_ball(loc1)
            loc2_lift = self._lift_location_to_ball(loc2)
            # Compute norms.
            norm1 = float(np.linalg.norm(loc1_lift.point_in_space))
            norm2 = float(np.linalg.norm(loc2_lift.point_in_space))
            norm_min = min(norm1, norm2)
            norm_max = max(norm1, norm2)
            # Exchange points if necessary, so that loc1 is the closest to origin.
            if norm1 > norm2:
                loc1_lift, loc2_lift = loc2_lift, loc1_lift
                norm1, norm2 = norm2, norm1
                t = 1 - t
            # (4.2) Compute path on the ball.
            # (4.2.1) Compute quantities
            norm_intermediary = parameter_intermediary_norm(norm_min, norm_max)
            # (4.2.2) Compute path
            path_ray, path_arc, path_climb = self.tr_ball.path_ray_arc_climb(
                loc1_lift, loc2_lift, norm_intermediary
            )
            # (4.2.3) Compute length of circular path.
            circular_length, path_arc = self.length_circular_path(
                path_arc, norm=norm_intermediary
            )
            # Regime "interior": s_prime = 1, second = 1.
            # Regime "push": s_prime in [0,1], second = 1
            # Regime "overflow": s_prime = 0, second in [0,1]
            # (4.3) Push path if needed.
            # Numerical fix.
            circular_length = np.clip(circular_length, 0, np.pi)
            # (4.3.1) Define new intermediary norm.
            norm_intermediary_pushed = parameter_intermediary_norm_push(
                norm_intermediary, circular_length
            )
            arc_pushed_param, arc_pushed_duration = (
                parameter_intermediary_duration_push(
                    norm1, norm_intermediary, circular_length
                )
            )
            diff_norms = norm_intermediary_pushed - norm_intermediary
            durations = [
                diff_norms,  # first additional radial
                abs(norm1 - norm_intermediary),  # ray
                arc_pushed_duration,  # arc
                abs(norm2 - norm_intermediary),  # climb
                diff_norms,  # second additional radial
            ]
            piece_idx, t_piece = identify_piece(durations, t)
            # (4.4)
            # First piece: radial.
            if piece_idx in [0, 4]:
                # Push endpoint.
                t_piece = t_piece if piece_idx == 0 else 1 - t_piece
                loc = loc1_lift if piece_idx == 0 else loc2_lift
                norm = norm1 if piece_idx == 0 else norm2
                target_norm = norm + t_piece * diff_norms
                target_norm = np.clip(target_norm, 0.0, 1.0)
                loc = self.tr_ball.scale_location(loc, target_norm)
                return self._quotient_out_location_ball(loc)
            elif piece_idx in [1, 3]:
                # Sample on path.
                # t_piece = t_piece if piece_idx == 1 else 1 - t_piece
                path = path_ray if piece_idx == 1 else path_climb
                loc = self.tr_ball.sample_on_path_location(path, t_piece)
                # Push
                norm = float(np.linalg.norm(loc.point_in_space))
                target_norm = norm + diff_norms
                target_norm = np.clip(target_norm, 0.0, 1.0)
                loc = self.tr_ball.scale_location(loc, target_norm)
                return self._quotient_out_location_ball(loc)
            # Third piece: radial.
            elif piece_idx == 2:
                # Sample on path.
                loc = self.tr_ball.sample_on_path_location(path_arc, t_piece)
                # Push
                norm = float(np.linalg.norm(loc.point_in_space))
                target_norm = norm + diff_norms
                target_norm = np.clip(target_norm, 0.0, 1.0)
                loc = self.tr_ball.scale_location(loc, target_norm)
                loc = self._quotient_out_location_ball(loc)
                # If we are in the "interior" case, return as is.
                if target_norm < 1 - CW_TOL_LOCATION:
                    return loc
                # Otherwise, we need to interpolate with the lower path.
                else:
                    # Sanity check: the location must belong to a lower cell.
                    if not self.st.filtration(loc.simplex) < self.cell_idx:
                        raise ValueError(
                            "In TriangulationCW.equiconnecting_map, point has not been sent to lower-dimensional cell."
                        )
                    # Sample on lower path.
                    loc1_lower = self.tr_ball.scale_location(loc1_lift, 1.0)
                    loc1_lower = self._quotient_out_location_ball(loc1_lower)
                    loc2_lower = self.tr_ball.scale_location(loc2_lift, 1.0)
                    loc2_lower = self._quotient_out_location_ball(loc2_lower)
                    # Sanity check: the lower locations must belong to lower cells.
                    if not self.st.filtration(loc1_lower.simplex) < self.cell_idx:
                        raise ValueError(
                            "In TriangulationCW.equiconnecting_map, first lower point has not been sent to lower-dimensional cell."
                        )
                    if not self.st.filtration(loc2_lower.simplex) < self.cell_idx:
                        raise ValueError(
                            "In TriangulationCW.equiconnecting_map, second lower point has not been sent to lower-dimensional cell."
                        )
                    loc_lower = self.tr_base.equiconnecting_map(
                        loc1_lower, loc2_lower, t_piece
                    )
                    # Sanity check: the lower location must belong to a lower cell.
                    if not self.st.filtration(loc_lower.simplex) < self.cell_idx:
                        raise ValueError(
                            "In TriangulationCW.equiconnecting_map, lower point has not been sent to lower-dimensional cell."
                        )
                    # Interpolate between both paths.
                    loc_interp = self.tr_base.equiconnecting_map(
                        loc_lower, loc, arc_pushed_param
                    )
                    return loc_interp
            else:
                raise ValueError(
                    f"In TriangulationCW.equiconnecting_map, could not piece {piece_idx}."
                )

        # If the conditions were not parsed correctly.
        else:
            raise ValueError(
                "InTriangulationCW.equiconnecting_map, could not identify the case."
            )

    def _equiconnecting_map_1cell(
        self, first_loc: LocationCW, second_loc: LocationCW, t: float
    ) -> LocationCW:
        """
        Compute the equiconnecting map in the case of a 1-cell. This is a direct gluing, without resorting to a
        homotopy equivalence between mapping cones. The 1-cell is represented as a triangle, with vertices 0, 1, and 2,
        of angles 0, 2pi/3, and 4pi/3. The equiconnecting map is implemented as a geodesic interpolation in the circle.

        This implementation assumes that the 1-cell is represented by the subcomplex of the current complex on the
        vertices {0, 1, 2}. In particular, only one 1-cell can be glued. A simple adaptation would make it possible to
        glue several 1-cells.

        Main steps:
        (1) Compute angles.
        (2) Interpolate (geodesically, in circle) between the two points.
            (2.1) Compute their signed difference, in [-pi,pi).
            (2.2) Add a weight "t" (homotopy parameter) of the signed difference to the first angle.
        (3) Create location of the interpolated point (angle).
            (3.1) Identify edge in which the point lies.
            (3.2) Deduce barycentric coordinates of the interpolated point.

        Input:
            first_loc (LocationCW): Location of the first point.
            second_loc (LocationCW): Location of the second point.
            t (float): The interpolation parameter, in [0,1].

        Output:
            loc (LocationCW): Location of the interpolated point.
        """
        # Sanity check: the vertices must belong to {0, 1, 2}.
        verts = set(first_loc.simplex) | set(second_loc.simplex)
        if not verts.issubset({0, 1, 2}):
            raise ValueError(
                f"In TriangulationCW.equiconnecting_map in 1-cell, inconsistent vertices: {first_loc}, {second_loc}."
            )

        # (1) Compute angles.
        angle0 = self._loc_to_angle_1cell(first_loc)
        angle1 = self._loc_to_angle_1cell(second_loc)
        # Sanity check: the two points must not be antipodal.
        angles_diff = (angle1 - angle0) % _TWO_PI
        arc_dist = min(angles_diff, _TWO_PI - angles_diff)
        if abs(arc_dist - np.pi) < CW_TOL_LOCATION:
            raise ValueError(
                f"In TriangulationCW.equiconnecting_map in 1-cell, antipodal points on S^1: angles {angle0}, {angle1}."
            )
        # (2) Interpolate (geodesically, in circle) between the two points.
        # (2.1) Compute their signed difference, in [-pi,pi).
        angles_signed_diff = (angle1 - angle0 + np.pi) % _TWO_PI - np.pi
        # (2.2) Add a weight "t" (homotopy parameter) of the signed difference to the first angle.
        theta = (angle0 + t * angles_signed_diff) % _TWO_PI
        # (3) Create location of the interpolated point (angle).
        # (3.1) Identify edge in which the point lies.
        # That is, in which sector the angle theta belongs to, among [0,2pi/3], [2pi/3,4pi/3], and [4pi/3,2pi).
        # This is done by multiplying it by 3/(2pi), so it belongs to [0,3), and taking its integral part (floor).
        edge_idx = int(theta / _TWO_PI_OVER_3)  # 0, 1 or 2.
        if edge_idx == 0:
            edge = [0, 1]
        elif edge_idx == 1:
            edge = [1, 2]
        else:
            edge = [2, 0]
        # (3.2) Deduce barycentric coordinates of the interpolated point.
        # These are the distances to opposite vertices, normalized by the length of the simplex, which is 2pi/3.
        angle_left = edge_idx * _TWO_PI_OVER_3
        angle_right = (edge_idx + 1) * _TWO_PI_OVER_3
        b0 = (angle_right - theta) / _TWO_PI_OVER_3
        b1 = (theta - angle_left) / _TWO_PI_OVER_3
        # Sanity check: barycentric coordinates must sum to 1.
        if not (np.isclose(b0 + b1, 1) and b0 >= 0 and b1 >= 0):
            raise ValueError(
                f"In TriangulationCW.equiconnecting_map in 1-cell, barycentric coordinates do not sum to 1:"
                f" {[b0, b1]}."
            )
        # Clip to [0,1] for numerical stability.
        bary_coords = np.array([b0, b1])
        bary_coords = np.clip(bary_coords, 0.0, 1.0)
        bary_coords /= bary_coords.sum()
        # Return the result.
        loc = LocationCW(simplex=edge, bary_coords=bary_coords)
        return loc

    @staticmethod
    def _loc_to_angle_1cell(loc: LocationCW) -> float:
        """Convert a location on the triangle (1-cell) to an angle. Vertices 0, 1, 2 have angle 0, 2pi/3, 4pi/3."""
        splx = np.array(loc.simplex)
        # If the simplex is reduced to a point.
        if len(splx) == 1:
            return float(splx[0]) * _TWO_PI_OVER_3
        # Order the simplex and the barycentrics.
        order = np.argsort(splx)
        splx = tuple(splx[order])
        bary_coords = loc.bary_coords[order]
        # Get angles of the edge endpoints: (0,1), (1,2), or (0,2).
        if splx == (0, 1):
            angle0, angle1 = 0.0, _TWO_PI_OVER_3
        elif splx == (1, 2):
            angle0, angle1 = _TWO_PI_OVER_3, _FOUR_PI_OVER_3
        elif splx == (0, 2):
            angle0, angle1 = _TWO_PI, _FOUR_PI_OVER_3
        else:
            raise ValueError(
                f"In TriangulationCW._loc_to_angle_1cell, simplex {splx} unknown."
            )
        # Compute angle as weighted mean of the two endpoints.
        b0, b1 = bary_coords
        angle = b0 * angle0 + b1 * angle1
        return angle

    def length_circular_path(
        self, path_arc: list[LinearPathBall], norm: float
    ) -> tuple[float, list[LinearPathBall]]:
        """..."""
        # In the inner ball, the circular path is not modified by the quotient.
        if norm <= BALL_RADIUS_INNER_LAYER:
            circular_length = sum([piece.length_in_space for piece in path_arc])
            return circular_length, path_arc
        # Otherwise, compute length after quotient.
        else:
            circular_length = 0.0
            for piece in path_arc:
                # Sanity check: piece must belong to a single simplex.
                if piece.facet_idx is None:
                    raise ValueError(
                        "In TriangulationCW.length_circular_path, path piece does not belong to a single simplex."
                    )
                # Sanity check: endpoints must belong to the same facet.
                if piece.start_loc.facet_idx != piece.end_loc.facet_idx:
                    raise ValueError(
                        "In TriangulationCW.length_circular_path, path piece endpoints do not belong to the same facet."
                    )
                # Define quotient map on the simplex.
                facet_idx = piece.start_loc.facet_idx
                piece_simplex = self.tr_ball.facets[facet_idx]
                vertices = self.tr_ball.vertices[piece_simplex]
                quotient_map = {
                    idx: self.simplicial_characteristic_map[v]
                    for idx, v in enumerate(piece_simplex)
                }
                # Compute length of the piece (after quotient).
                piece_length, _, _, _ = quotient_distance(
                    vertices=vertices,
                    bary_coords1=piece.start_loc.bary_coords,
                    bary_coords2=piece.end_loc.bary_coords,
                    quotient_map=quotient_map,
                    spherical=True,
                    radius=norm,
                )
                circular_length += piece_length
                # Update length.
                piece.length_in_complex = None
                piece.length_in_space = piece_length
        return circular_length, path_arc

    def equiconnecting_map_domain(
        self,
        locations: list[Union[Location, LocationCW]],
        pairwise_distances: np.ndarray,
        lipschitz_constant: float,  # Lipschitz constant of the map to approximate (typically, a gluing map)
    ) -> tuple[bool, Optional[list[list[int]]]]:
        """..."""
        # (0) Special case: 0-cell.
        if self.st.dimension() == 0:
            return True, [[0]] * len(locations)

        # (1) Special case: 1-cell.
        if self.st.dimension() == 1:
            # Sanity check: the vertices must belong to {0,1,2}.
            max_vtx = max(max(loc.simplex) for loc in locations)
            if max_vtx > 2:
                raise ValueError(
                    f"In TriangulationCW.equiconnecting_map_domain, inconsistent vertices in 1-cell: {locations}."
                )
            # Compute admissible vertices for the gluing map of 1-cell.
            return self.equiconnecting_map_domain_1cell(
                locations,
                pairwise_distances,
                lipschitz_constant,
            )

        # (2) Send to base if current cell is not the correct cell.
        cell_idx = max(int(self.st.filtration(loc.simplex)) for loc in locations)
        if cell_idx < self.cell_idx:
            # If the lower cell is the circle (cell index 1), use the Lipschitz constant of its gluing.
            lipschitz_constant = (
                self.cell_data.lipschitz_constant_gluing_map
                if cell_idx == 2
                else lipschitz_constant
            )
            return self.tr_base.equiconnecting_map_domain(
                locations=locations,
                pairwise_distances=pairwise_distances,
                lipschitz_constant=lipschitz_constant,
            )

        # (3) if all simplices belong to open ball.
        carriers = [loc.simplex for loc in locations]
        splx_in_open_ball = [
            any(self._is_inner_vertex(v) for v in splx) for splx in carriers
        ]
        if all(splx_in_open_ball):
            # Lift locations to ball.
            locations_ball = [self._lift_location_to_ball(loc) for loc in locations]
            satisfy_ball, adm_vtx_ball = self.tr_ball.equiconnecting_map_domain_carrier(
                locations_ball,
                pairwise_distances,
                lipschitz_constant
                * self.cell_data.lipschitz_constant_inverse_characteristic_map,
            )
            if not satisfy_ball:
                return False, None
            # Get back to the complex.
            adm_vtx = [
                [self.simplicial_characteristic_map[v] for v in adm]
                for adm in adm_vtx_ball
            ]
            return True, adm_vtx

        # (4) If some are in the ball and others on the boundary, split the condition into two.
        locs_current = [loc for loc, cond in zip(locations, splx_in_open_ball) if cond]
        locs_base = [loc for loc, cond in zip(locations, splx_in_open_ball) if not cond]
        # (4.1) Verify condition in current cell.
        # (4.1.1) Lift to ball.
        locs_current_ball = [self._lift_location_to_ball(loc) for loc in locs_current]
        # (4.1.2) Verify condition.
        satisfy_current, vtx_ball = self.tr_ball.equiconnecting_map_domain_boundary(
            locations=locs_current_ball,
            pairwise_distances=pairwise_distances,
            lipschitz_constant=lipschitz_constant
            * self.cell_data.lipschitz_constant_inverse_characteristic_map,
        )
        # (4.1.3) Get back to complex.
        if satisfy_current:
            vtx_current = [
                list(set([self.simplicial_characteristic_map[v] for v in vtx]))
                for vtx in vtx_ball
            ]
        # (4.2) Verify condition in base
        satisfy_base, vtx_base = self.tr_base.equiconnecting_map_domain(
            locations=locs_base,
            pairwise_distances=pairwise_distances,
            # pairwise_distances=pairwise_distances * 0,  # test
            lipschitz_constant=lipschitz_constant,
        )
        # (4.3) Merge results.
        satisfy = satisfy_current and satisfy_base
        if not satisfy:
            return False, None
        # Recombine in initial order.
        iter_current, iter_base = iter(vtx_current), iter(vtx_base)
        admissible_vertices = [
            next(iter_current) if cond else next(iter_base)
            for cond in splx_in_open_ball
        ]
        return True, admissible_vertices

    def equiconnecting_map_domain_1cell(
        self,
        locations: list[Union[Location, LocationCW]],
        pairwise_distances: np.ndarray,
        lipschitz_constant: float,
    ) -> tuple[bool, Optional[list[list[int]]]]:
        """
        The condition
            if 2 * scaled_diam > _TWO_PI_OVER_3 + CW_TOL_LOCATION
        should be reworked.
        Vertices 0, 1, 2 have angle 0, 2pi/3, 4pi/3.
        """
        # Compute scaled diameter.
        dist_domain = np.max(np.sum(pairwise_distances, axis=1)) / len(locations)
        scaled_diam = lipschitz_constant * dist_domain
        # if 2 * scaled_diam > _TWO_PI_OVER_3 - CW_TOL_LOCATION:  # np.pi:
        if scaled_diam > _TWO_PI_OVER_3 - CW_TOL_LOCATION:  # np.pi:
            return False, None
        # Identify points on the circle.
        angles = [self._loc_to_angle_1cell(loc) for loc in locations]
        # Compute circular barycenter.
        mean_angle = circmean(angles)
        # Sanity check: the mean cannot be nan.
        if np.isnan(mean_angle):
            raise ValueError(
                f"In TriangulationCW.equiconnecting_map_domain_1cell, points have 0 mean: {locations}."
            )
        # Get admissible codomain vertices for domain simplex.
        if mean_angle <= _TWO_PI_OVER_3:
            adm_vtx_splx = [0, 1]
        elif mean_angle <= _FOUR_PI_OVER_3:
            adm_vtx_splx = [1, 2]
        else:
            adm_vtx_splx = [0, 2]
        # Get admissible codomain vertices for domain vertices.
        adm_vtx = [
            list(
                set(
                    [
                        v
                        for v, b in zip(loc.simplex, loc.bary_coords)
                        if b > CW_TOL_LOCATION
                    ]
                ).intersection(adm_vtx_splx)
            )
            for loc in locations
        ]
        if any(len(vtx) == 0 for vtx in adm_vtx):
            return False, None
        return True, adm_vtx
