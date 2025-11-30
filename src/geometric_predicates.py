"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/geometric_predicates.py

------------------------------------------------------------------------------------------------------------------------

This module gather functions compute geometric quantities associated to simplices. Many formulas are found in the book
[Fiedler, Matrices and Graphs in Geometry].

------------------------------------------------------------------------------------------------------------------------

To do:
    - Study the impact of the different tolerances.
    - Write a proper docstring for "_quotient_distance_triangle", "intersection_ray_line", and
        "intersection_line_hyperplane"

------------------------------------------------------------------------------------------------------------------------

Constants:
    TOL_EQUAL_NORMS
    TOL_LINE_HYPERPLANE
    TOL_MINIBALL
    TOL_PROJ_SIMPLEX
    TOL_IN_AFFINE_SUBSPACE
    SCS_EPS
    SCS_MAX_ITERS

Functions:
    identify_piece
    barycentric_to_euclidean_coordinates
    quotient_distance
    _quotient_distance_triangle
    intersection_ray_hyperplane
    intersection_ray_line
    intersection_line_hyperplane
    intersection_line_simplex
    euclidean_to_geodesic_distance
    get_minimal_distance
    get_mesh_ratio_sphere
    get_menger_matrix
    get_gramian
    get_simplex_volume
    get_simplex_circumsphere
    get_simplex_insphere
    get_simplex_minisphere
    get_simplex_aspect_ratio
    get_simplex_aspect_ratio_2
    project_onto_simplex
    project_onto_affine_subspace

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import math
from typing import Optional, SupportsFloat

# Third-party library imports.
import numpy as np
from scipy.spatial import cKDTree, SphericalVoronoi
from scipy.spatial.distance import pdist
import cvxpy as cp

""" Constants """

# Check equal norms (in find_point_on_segment, intersection_line_simplex).
# TOL_EQUAL_NORMS: float = 1e-14
TOL_EQUAL_NORMS: float = 1e-10
# Check zero or negative values (in intersection_line_hyperplane).
TOL_LINE_HYPERPLANE: float = 1e-14
# Check zero bary coords (in get_simplex_minisphere).
TOL_MINIBALL: float = 1e-14
# Check zero bary coords (in project_onto_simplex).
TOL_PROJ_SIMPLEX: float = 1e-14
# Check point belongs to affine subspace (in project_onto_affine_subspace).
TOL_IN_AFFINE_SUBSPACE: float = 1e-14
# Tolerance for SCS solver through cvxpy (in quotient_distance).
SCS_EPS: float = 1e-5
SCS_MAX_ITERS: int = 10000

""" Functions """


def identify_piece(
    durations: list[SupportsFloat], t: SupportsFloat
) -> tuple[int, float]:
    """
    Given a list [t1, ..., tn] representing length of consecutive intervals, that may not sum to 1, and a parameter
    t in [0,1], normalize the durations to span [0,1], identify to which piece t corresponds, and normalize in [0,1].

    Typically, this is used as follows:
        # Define path radial on [0, a] and other path on [a, b]).
        durations = [a, b-a]
        piece_idx, t_piece = identify_piece(durations, t)
        if piece_idx == 0:
            [do something]
    """
    durations, t = np.array(durations, dtype=float), float(t)
    # Normalize lengths of the intervals.
    durations_normalized = (
        np.array([1.0]) if len(durations) == 1 else durations / durations.sum()
    )
    # Define edges of the intervals.
    edges = np.concatenate(([0], np.cumsum(durations_normalized)))
    # Identify the piece.
    if t >= 1:
        piece_idx = len(edges) - 2
    else:
        piece_idx = np.searchsorted(edges[1:], t, side="right")
    # Find the new parameter in the interval.
    t_min, t_max = edges[piece_idx], edges[piece_idx + 1]
    t_piece = (t - t_min) / (t_max - t_min) if t_min < t_max else 0
    return int(piece_idx), float(t_piece)


def barycentric_to_euclidean_coordinates(
    vertices: np.ndarray, bary_coords: np.ndarray
) -> np.ndarray:
    """
    Converts barycentric coordinates (in the simplex defined by "vertices") to Euclidean coordinates (in ambient space).
    We make sure to normalise the barycentric coordinates so that they sum to 1.

    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a vertex in R^n.
        bary_coords (np.ndarray): A 1D array of shape (k+1) representing the barycentric coordinates.

    Returns:
        np.ndarray: A 1D array of shape (n) representing the Euclidean coordinates.
    """
    # Sanity check: barycentric coordinates must sum to 1.
    TOL = 1e-3
    if abs(bary_coords.sum() - 1.0) > TOL:
        raise ValueError(
            f"In barycentric_to_euclidean_coordinates, {bary_coords} do not sum to 1 but {bary_coords.sum()}."
        )
    return np.dot(bary_coords, vertices)


def quotient_distance(
    vertices: np.ndarray,
    quotient_map: dict[int, int],
    bary_coords1: np.ndarray,
    bary_coords2: np.ndarray,
    spherical: bool = False,
    radius: Optional[float] = None,
    scs_eps: float = SCS_EPS,
    scs_max_iters: int = SCS_MAX_ITERS,
) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """
    Compute the quotient distance between two points in a simplex after identifying specified vertices, via second-order
    cone programming (SOCP) solved by SCS.

    The quotient_map: {0,...,N-1} → {class ids} partitions the vertices into equivalence classes G1,...,Gm. After
    identification, only the total mass per class matters. The quotient barycentric coordinates u of a point y are the
    sums of the coordinates over the classes. The fiber of a point in the original Euclidean space is the Minkowski sum
            M(u) = sum_{j=1}^m uj Cj,
    where Cj is the convex hull of the vertices in class j. For two quotient points u and v, the quotient metric is the
    min distance between the polytopes M(u) and M(v):
            d_Q(u, v) = min{ ||x - y|| | x in M(u), y in M(v) }.

    Optimization formulation: write u and v in barycentrics coordinates (b1, ..., bm) and (b1', ..., bm') in the
    quotient, and parameterize x in M(u) and y in M(v) with per-class weights:
            x = sum_{i leq m} bi  ( sum_{v in Cj} bi^v v )
            y = sum_{i leq m} bi' ( sum_{v in Cj} bi^v' v )
    then solve the SOCP over (bi^v) and (bi^v'):
            minimize   r
            subject to ||x - y|| ≤ r
                       bi^v geq 0,  sum bi^v = 1
                       bi^v' geq 0, sum bi^v' = 1
    This problem is convex and yields the global optimum.

    Parameters:
        vertices (np.ndarray): Coordinates of the original simplex vertices.
        quotient_map (dict[int, int]): Maps each vertex index to a class id. Vertices with the same id are identified.
            Class ids may be any labels.
        bary_coords1, bary_coords2 (np.ndarray): Barycentric coordinates of the points in the original simplex.
        spherical (bool): If True, convert the Euclidean dist d_Q to a geodesic dist on a sphere of given radius.
        radius (float or None): Sphere radius used when spherical is True. Required in that case.
        scs_eps (float): Tolerance for SCS (smaller requests tighter residuals). Default 1e-10.
        scs_max_iters (int): Maximum iterations for SCS. Default 20000.

    Returns:
        dist_min (float):  Quotient distance d_Q. If spherical is True, this is the geodesic distance.
        x_min, y_min (np.ndarray): Witness points in initial Euclidean space achieving the minimum.
        info (dict): Solver diagnostics (status, objective, solver name, eps).
    """
    # Compute initial distance for sanity check later.
    x_initial = barycentric_to_euclidean_coordinates(vertices, bary_coords1)
    y_initial = barycentric_to_euclidean_coordinates(vertices, bary_coords2)
    dist_initial = float(np.linalg.norm(x_initial - y_initial))
    # Special case: if no vertices are identified.
    is_injective = len(set(quotient_map.values())) == len(quotient_map)
    if is_injective:
        return dist_initial, x_initial, y_initial, dict()
    # (1) Sanity checks.
    if not (len(bary_coords1) == len(bary_coords2) == len(quotient_map)):
        raise ValueError(
            f"In quotient_distance, incorrect shapes: {bary_coords1}, {bary_coords2}, {quotient_map}."
        )
    if not (np.all(bary_coords1 > -scs_eps) and np.all(bary_coords2 > -scs_eps)):
        raise ValueError(
            f"In quotient_distance, negative coordinates: {bary_coords1}, {bary_coords2}."
        )
    if not (
        abs(bary_coords1.sum() - 1.0) < scs_eps
        and abs(bary_coords2.sum() - 1.0) < scs_eps
    ):
        raise ValueError(
            f"In quotient_distance, barycentrics do not sum to 1: {bary_coords1}, {bary_coords2}."
        )
    # (2) Quotient the barycentric coordinates.
    # Define groups.
    groups = {im: [] for _, im in quotient_map.items()}
    for idx, im in quotient_map.items():
        groups[im].append(idx)
    groups = list(groups.values())
    # Define quotient barycentrics.
    b1 = np.array([bary_coords1[group].sum() for group in groups])
    b2 = np.array([bary_coords2[group].sum() for group in groups])
    # (3) Compute the quotient distance.
    # (3.1) Special case: if the simplex has dimension 2.
    if len(vertices) == 3:
        dist_min, x_min, y_min, info = _quotient_distance_triangle(
            vertices, groups, b1, b2
        )
    # (3.2) Otherwise, solve optimization problem.
    else:
        # (3.2.1) Collect constraints.
        x_expr = 0
        y_expr = 0
        constraints = []
        for j, group in enumerate(groups):
            group = np.asarray(group, dtype=int)
            group_vtx = vertices[group, :]  # (k_j, d)
            k = group_vtx.shape[0]
            t = cp.Variable(k, nonneg=True)  # weights in C_j for x
            s = cp.Variable(k, nonneg=True)  # weights in C_j for y
            constraints += [cp.sum(t) == 1, cp.sum(s) == 1]
            x_expr = x_expr + b1[j] * (t @ group_vtx)
            y_expr = y_expr + b2[j] * (s @ group_vtx)
        # (3.2.2) Minimize: r  s.t. ||x - y||_2 <= r.
        r = cp.Variable(nonneg=True)
        prob = cp.Problem(
            cp.Minimize(r), constraints + [cp.norm(x_expr - y_expr, 2) <= r]
        )
        prob.solve(solver=cp.SCS, eps=scs_eps, max_iters=scs_max_iters, verbose=False)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"SCS failed with status: {prob.status}")
        info = {
            "status": prob.status,
            "obj": float(prob.value),
            "solver": "SCS",
            "eps": scs_eps,
        }
        # (3.2.3) Get quotient distance.
        x_min = np.array(x_expr.value, dtype=float).ravel()
        y_min = np.array(y_expr.value, dtype=float).ravel()
        dist_min = float(np.linalg.norm(x_min - y_min))
    # Sanity check: compare with initial distance.
    if len(groups) == len(vertices):
        # If no vertices are identified, the distance should be equal.
        if abs(dist_initial - dist_min) > scs_eps:
            raise ValueError(
                f"In quotient_distance, the quotient distance is different: {dist_initial} -> {dist_min}."
            )
    else:
        # After identification of certain vertices, the distance must decrease.
        if dist_initial < dist_min - scs_eps:
            raise ValueError(
                f"In quotient_distance, the quotient distance did not decrease: {dist_initial} -> {dist_min}."
            )
    # (4) Convert to spherical distance if required.
    if spherical:
        dist_min = euclidean_to_geodesic_distance(dist_min, radius=radius)
    return dist_min, x_min, y_min, info


def _quotient_distance_triangle(vertices, groups, u, v):
    """
    Exact quotient distance for a triangle in R^2 with vertex identification. Works without any optimizer.

    Parameters:
        groups: list of classes (each a list of vertex indices). Must form a partition of {0,1,2}
        u, v: quotient barycentric coordinates wrt. these groups.
    """
    V = np.asarray(vertices, float)  # (3,2)
    assert V.shape == (3, 2), "Triangle in the plane required."
    groups = [sorted(g) for g in groups]
    groups = sorted(groups, key=lambda g: (len(g), g))  # deterministic

    # Case: all identified -> distance 0
    if len(groups) == 1:
        return 0.0, V[0], V[0], dict()

    # Case: no identification -> original Euclidean distance between points
    if all(len(g) == 1 for g in groups):
        # Map u,v (which are over classes) back to original barycentrics
        lam_u = np.zeros(3)
        lam_v = np.zeros(3)
        for j, g in enumerate(groups):
            lam_u[g[0]] = u[j]
            lam_v[g[0]] = v[j]
        x = lam_u @ V
        y = lam_v @ V
        d = float(np.linalg.norm(x - y))
        return d, x, y, dict()

    # Case: exactly one edge identified: groups = [{i,j}, {k}]
    # Find the size-2 class and the singleton
    edge_cls = next(g for g in groups if len(g) == 2)
    sing_cls = next(g for g in groups if len(g) == 1)
    i, j = edge_cls
    k = sing_cls[0]

    # Arrange u = (u1,u2) and v = (v1,v2) in the order [edge, singleton]
    idx_edge = groups.index(edge_cls)
    idx_sing = groups.index(sing_cls)
    u1, u2 = float(u[idx_edge]), float(u[idx_sing])
    v1, v2 = float(v[idx_edge]), float(v[idx_sing])
    # (sanity) they should already sum to 1 each
    # Geometry
    a = V[i]
    b = V[j]
    c = V[k]
    e = b - a
    e2 = float(e @ e)
    if e2 == 0.0:
        # Degenerate edge: identified vertices coincide -> reduces to no-identification distance along {a=c=b}
        x = u1 * a + u2 * c
        y = v1 * a + v2 * c
        d = float(np.linalg.norm(x - y))
        return d, x, y, {"case": "degenerate_edge"}

    kvec = (u1 - v1) * (a - c)
    ke = float(kvec @ e)
    # unconstrained minimizer in z = u1*t - v1*s
    z0 = -ke / e2
    # feasible interval for z
    zmin, zmax = -v1, u1
    z = min(max(z0, zmin), zmax)

    # Distance^2
    d2 = float((kvec @ kvec) + 2 * ke * z + e2 * (z**2))
    d = d2**0.5

    # Recover witnesses (optional but handy)
    EPS = 0.0
    if v1 > 0:
        s = np.clip((-z) / (v1 + EPS), 0.0, 1.0)
    else:
        s = 0.0
    if u1 > 0:
        t = np.clip((z + v1 * s) / (u1 + EPS), 0.0, 1.0)
    else:
        t = 0.0

    x_star = u1 * (a + t * e) + u2 * c
    y_star = v1 * (a + s * e) + v2 * c
    # info = {"case": "edge_identified", "z": z, "z_unconstrained": z0}
    info = dict()
    return float(d), x_star, y_star, info


def intersection_ray_hyperplane(
    x: np.ndarray, equation: np.ndarray, check_unit_norm: bool = True
) -> float:
    """
    Computes the intersection between the half-line spanned by the unit vector x, {t*x: t >= 0}, and the hyperplane
    defined by "equation" (where the first components form the normal vector "n", and the last component is the
    offset "d"). The solution is given by
            t = -d / <n,x>.
    Note that if "equation" represents a face of a polyhedron, then the distance "t" is known as the apothem of the
    polyhedron in the direction "x".

    An error is raised if:
        - The denominator <n,x> is zero (i.e., the half-line is parallel to the hyperplane).
        - The solution "t" is negative (i.e., x is not on the correct side of the origin).
        - The input x does not have unit norm.

    Parameters:
        x (np.ndarray): A point on the half-line, assumed to have unit norm.
        equation (np.ndarray): The hyperplane equation, where the first components represent the normal vector and the
            last component is the offset.
        check_unit_norm (bool): Whether to check that x has unit norm. Defaults to True.

    Returns:
        apothem (float): The intersection parameter "t".
    """
    # Sanity check: x must have unit norm.
    if check_unit_norm:
        norm = np.linalg.norm(x)
        if np.abs(norm - 1) > TOL_EQUAL_NORMS:
            raise ValueError(
                f"In intersection_line_hyperplane, x does not have unit norm: {norm}, {x}."
            )
    # Compute the denominator <n,x>.
    normal_vector = equation[:-1]
    offset = equation[-1]
    dot = np.dot(normal_vector, x)
    # Sanity check: the half-line must not be parallel to the hyperplane.
    if np.abs(dot) < TOL_LINE_HYPERPLANE:
        raise ValueError(f"In intersection_line_hyperplane, zero dot product: {dot}.")
    # Solve the equation.
    apothem = -offset / dot
    # Sanity check: the solution must be positive.
    if apothem < TOL_LINE_HYPERPLANE:
        raise ValueError(
            f"In intersection_line_hyperplane, negative apothem: {apothem}."
        )
    return apothem


def intersection_ray_line(z: np.ndarray, equation: np.ndarray) -> float:
    """
    Given z and a precomputed line 'equation' from line_equation(x,y),
    return t such that t*z lies on the line through x,y (with t >= 0).
    Returns None if no intersection on the ray {t z | t >= 0}.

    The equation through line x,y is given as...

    """
    # Project z onto the line.
    direction, offset = equation[0, :], equation[1, :]
    z_proj = z - direction * np.dot(direction, z)
    # Solve for t.
    z_proj_dot = np.dot(z_proj, z_proj)
    t = np.dot(z_proj, offset) / z_proj_dot
    # Sanity check: z_proj must lie on the line.
    resid = np.linalg.norm(t * z_proj - offset)
    if resid > TOL_LINE_HYPERPLANE:
        raise ValueError(
            f"In intersection_ray_line, z_proj does not lie on the line: resid = {resid}."
        )
    return t


def intersection_line_hyperplane(
    x: np.ndarray, y: np.ndarray, equation: np.ndarray
) -> np.ndarray:
    """
    ...
    """
    # Compute the denominator <n,x>.
    normal_vector = equation[:-1]
    offset = equation[-1]
    direction = y - x
    denom = np.dot(normal_vector, direction)
    numer = np.dot(normal_vector, x) + offset  # note: plane is n·z + d = 0
    lam = -numer / denom
    point = x + lam * direction
    return point


def intersection_line_simplex(
    x: np.ndarray,
    y: np.ndarray,
    vertices: np.ndarray,
) -> tuple[float, float]:
    """
    Computes the intersection between the affine line passing through x,y and the simplex spanned by "vertices".
    More precisely, we parametrize the line as l(t) = x + t (y - x), and return the parameters t_in <= t_out such that
    the intersection between the line and the simplex is
        { x + t (y - x) | t_in <= t <= t_out }.

    Note that the barycentric coordinates b along l(t) are affine functions of t. Indeed, they can be found as
        M b = [x; 1] + t [y-x; 0], i.e., b = M^{-1} ([x; 1] + t [y-x; 0])
    where M is the augmented system
           [ v0  v1  ...  vn ]
           [ 1   1   ...   1 ]
    which is an invertible (n+1) x (n+1) matrix. In particular,
        b(t) = u + t*v, where u = M^{-1} [x; 1] and v = M^{-1} [y-x; 0].
    The intersection is then obtained by solving the linear inequalities b_i(t) >= 0, which reads
        t >= -u_i / v_i if v_i > 0 and t <= -u_i / v_i if v_i < 0.
    The intersection is the interval [t_in, t_out] obtained by intersecting all half-lines.

    Parameters:
        x (np.ndarray): A point in R^d.
        y (np.ndarray): A point in R^d.
        vertices (np.ndarray): A 2D array of shape (d+1, d) where each row represents a vertex of the simplex in R^d.

    Returns:
        t_in (float): The entry parameter of the intersection.
        t_out (float): The exit parameter of the intersection.
    """
    # Sanity check: vertices must define a full-dimensional simplex.
    if vertices.shape[0] != vertices.shape[1] + 1:
        raise ValueError(
            f"In intersection_line_simplex, vertices do not define a full-dimensional simplex: {vertices.shape}."
        )
    # Find barycentric coordinates of x and direction y-x.
    augmented_system = np.vstack([vertices.T, np.ones((1, vertices.shape[1] + 1))])
    try:
        u = np.linalg.solve(augmented_system, np.r_[x, 1.0])
        v = np.linalg.solve(augmented_system, np.r_[y - x, 0.0])
    except np.linalg.LinAlgError as e:
        raise ValueError(
            "In intersection_line_simplex, vertices are not affinely independent (singular simplex matrix)."
        ) from e
    # If direction is zero, we only check whether x is inside the simplex.
    if np.linalg.norm(y - x) <= TOL_EQUAL_NORMS:
        if np.all(u >= -TOL_EQUAL_NORMS):
            return 0.0, 0.0
        else:
            raise ValueError(
                "In intersection_line_simplex, degenerate line (x==y) and the point does not lie in the simplex."
            )
    # Collect bounds on t, from the linear inequalities u_i + t*v_i >= 0.
    t_low = -np.inf
    t_high = np.inf
    for ui, vi in zip(u, v):
        if abs(vi) <= TOL_EQUAL_NORMS:
            # This coordinate doesn't change with t.
            if ui < -TOL_EQUAL_NORMS:
                # Always negative -> infeasible
                raise ValueError(
                    f"In intersection_line_simplex, the line does not intersect the simplex: {vi}, {ui}."
                )
            # Otherwise provides no bound.
            continue
        t_cross = -ui / vi
        if vi > 0:
            # Need t >= t_cross
            if t_cross > t_low:
                t_low = t_cross
        else:
            # vi < 0: Need t <= t_cross
            if t_cross < t_high:
                t_high = t_cross
    if not (t_low <= t_high + TOL_EQUAL_NORMS):
        raise ValueError(
            f"In intersection_line_simplex, the line does not intersect the simplex: {t_low}, {t_high}."
        )
    # Clean up tiny numerical noise.
    if abs(t_high - t_low) <= TOL_EQUAL_NORMS * max(1.0, abs(t_low), abs(t_high)):
        t_low = t_high = 0.5 * (t_low + t_high)
    return t_low, t_high


def euclidean_to_geodesic_distance(
    d: SupportsFloat, radius: SupportsFloat = 1
) -> float:
    """
    Converts a Euclidean distance (length of chord) to a geodesic distance (length of arc) on a sphere of radius R.
    This is done through the formula
            geodesic_distance = 2 * R * arcsin(euclidean_distance / (2 * R)).
    Similarly, one has the reverse relation
            euclidean_distance = 2 * R * sin(geodesic_distance / (2 * R)).
    Note that if two points x, y lie on a sphere, one also obtains their geodesic distance through their dot product:
            geodesic_distance = arccos(<x,y>).

    Parameters:
        d (float): The Euclidean distance (between 0 and 2).
        radius (optional, float): The radius of the sphere. Defaults to 1.

    Returns:
        float: The geodesic distance on the sphere.
    """
    d, radius = float(d), float(radius)
    if radius > 0:
        geodesic_dist = 2 * radius * np.arcsin(d / (2 * radius))
    else:
        geodesic_dist = 0
    return geodesic_dist


def get_minimal_distance(input_data, spherical: bool = False) -> float:
    """
    Computes the minimal Euclidean distance between any two points using a KDTree. The input may either be a np.array
    of points (vertices), with shape (N, d), or a pre-computed cKDTree instance.
    If spherical is True, returns the spherical distance (geodesic distance on the sphere).

    Parameters:
        input_data: np.ndarray or cKDTree
            Either a 2D array of shape (N, d) of point coordinates, or a cKDTree built on such points.
        spherical: bool (default False)
            If True, the minimal distance is converted to the corresponding geodesic distance on the unit sphere.

    Returns:
        float: The minimal distance among all distinct pairs of points, either as a Euclidean or a geodesic distance.
    """
    # Check if the input is already a cKDTree.
    if isinstance(input_data, cKDTree):
        tree = input_data
        vertices = tree.data
    # Otherwise, create one.
    else:
        vertices = input_data
        tree = cKDTree(vertices)
    # Query distances.
    distances, _ = tree.query(vertices, k=2)
    min_distance = np.min(distances[:, 1])
    if spherical:
        # Convert the chord (Euclidean) distance to geodesic distance on the unit sphere.
        min_distance = euclidean_to_geodesic_distance(min_distance)
    return min_distance


def get_mesh_ratio_sphere(input_data) -> float:
    """
    Compute the mesh ratio for a set of points on the unit sphere. it is defined as:
        mesh_ratio = min_pairwise_distance / (2 * covering_radius)
    where:
        min_pairwise_distance is the minimum geodesic distance between any two points.
        covering_radius is the maximum distance from any point on the sphere to its nearest point in the set.
    It takes values in [0,1], with 1 indicating perfectly evenly-spaced points.

    The input may either be a np.array of points (vertices), with shape (N, d), or a pre-computed cKDTree instance.
    """
    # Check if the input is already a cKDTree.
    if isinstance(input_data, cKDTree):
        tree = input_data
        vertices = tree.data
    # Otherwise, create one.
    else:
        vertices = input_data
        tree = cKDTree(vertices)
    # For a sphere of dimension 0, the mesh ratio is 1.
    if vertices.shape[1] == 1:
        return 1
    # Otherwise, compute a Voronoi diagram.
    else:
        # Compute the minimal pairwise distance.
        distances, _ = tree.query(vertices, k=2)
        min_pairwise_distance = np.min(distances[:, 1])
        min_pairwise_distance = euclidean_to_geodesic_distance(min_pairwise_distance)
        # Compute the spherical Voronoi diagram for the points on the unit sphere.
        sv = SphericalVoronoi(vertices, radius=1.0, center=np.zeros(vertices.shape[1]))
        # Voronoi vertices are candidate farthest points.
        voronoi_vertices = sv.vertices
        distances, _ = tree.query(voronoi_vertices, k=1)
        covering_radius = np.max(distances)
        covering_radius = euclidean_to_geodesic_distance(covering_radius)
        mesh_ratio = min_pairwise_distance / (2 * covering_radius)
        return mesh_ratio


def get_menger_matrix(vertices: np.ndarray, extended: bool = False) -> np.ndarray:
    """
    Computes the Menger matrix (squared Euclidean distance matrix) for a set of points. The *standard Menger matrix*
    for k+1 points in R^n is a (k+1 x k+1) matrix with the squared Euclidean distances between each pair of points:
             M = [[d^2_(00), d^2_(01), ..., d^2_(0k)],
                  [d^2_(10), d^2_(11), ..., d^2_(1k)],
                  ...
                  [d^2_(k0), d^2_(k1), ..., d^2_(kk)]]
    where d^2_(ij) is the squared Euclidean distance between points i and j.
    The *extended Menger matrix* is the (k+2 x k+2) matrix obtained by adding a column and a row (0, 1, ..., 1):
          M_0 = [[0,        1,       1,  ...,        1],
                 [1, d^2_(00), d^2_(01), ..., d^2_(0k)],
                 [1, d^2_(10), d^2_(11), ..., d^2_(1k)],
                  ...
                 [1, d^2_(k0), d^2_(k1), ..., d^2_(kk)]]
    Please see [Fiedler, Matrices and Graphs in Geometry, Section 1.4] for definitions.

    To build it, we first compute the norm of each point, and apply the identity
        ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * x.y
    to compute the full distance matrix in a vectorized way.

    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a point in R^n.
        extended (bool): Whether to compute the extended matrix.

    Returns:
        np.ndarray: A (k+1 x k+1) matrix if extended is False, and (k+2 x k+2) otherwise.
    """
    # Compute the norms.
    norms = np.sum(vertices**2, axis=1)
    # Compute the (standard) Menger matrix.
    menger_matrix = (
        norms[:, np.newaxis] + norms[np.newaxis, :] - 2 * np.dot(vertices, vertices.T)
    )
    # Ensure no negative values.
    menger_matrix = np.maximum(menger_matrix, 0)
    # Return the matrix.
    if not extended:
        return menger_matrix
    # Create an extended matrix of shape (k+1, k+1) and fill with ones.
    k = vertices.shape[0]
    extended_menger_matrix = np.ones((k + 1, k + 1))
    # Set the top-left element to 0.
    extended_menger_matrix[0, 0] = 0.0
    # Fill in the bottom-right block with the squared distances.
    extended_menger_matrix[1:, 1:] = menger_matrix
    return extended_menger_matrix


def get_gramian(vertices: np.ndarray, extended: bool = False) -> np.ndarray:
    """
    Computes the Gramian associated to the simplex of vertices given in "vertices". In general, the *Gram matrix*
    associated to a set of k+1 vectors in R^n is a (k+1 x k+1) matrix with the dot product between each pair of vectors:
             Q = [[<v0,v0>, <v0,v1>, ..., <v0,vk>],
                  [<v1,v0>, <v1,v1>, ..., <v1,vk>],
                  ...
                  [<vk,v0>, <vk,v1>, ..., <vk,vk>]]
    In the context of a k-simplex, the *Gramian* of a set of vertices is the Gram matrix associated to the outer
    normals to the (k-1)-dimensional faces of the simplex. Instead of computing normals, one can use the relationship
    between Menger matrix and Gramian of a simplex, as in [Fiedler, Matrices and Graphs in Geometry, Theorem 1.4.1]:
    there exists a (k+2)-vector (q00, ..., q0(k+1)) such that
            Q_0 = -2 M_0^{-1}
    where M_0 is th extended Menger matrix, and Q_0 the extended Gramian, of size (k+2 x k+2), defined as
            Q_0 = [[q00,     q01, ..., q0(k+1)],
                   [q01,     .---------------.],
                   [...      |       Q       |],
                   [q0(k+1), .---------------.]]
    Thus, to obtain it, we use np.linalg.inv on the extended Menger matrix.

    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a point in R^n.
        extended (bool): Whether to compute the extended matrix.

    Returns:
        np.ndarray: A (k+1 x k+1) matrix if extended is False, and (k+2 x k+2) otherwise.
    """
    # extended_menger_matrix = get_menger_matrix(vertices, extended=True)
    # # For numerical stability, solve instead of inv.
    # # extended_gramian = -2 * np.linalg.inv(extended_menger_matrix)
    # identity = np.eye(extended_menger_matrix.shape[0])
    # extended_gramian = -2.0 * np.linalg.solve(extended_menger_matrix, identity)
    # return extended_gramian if extended else extended_gramian[1:, 1:]
    extended_menger_matrix = get_menger_matrix(vertices, extended=True)
    # Compute conditioning, for numerical stability.
    s = np.linalg.svd(extended_menger_matrix, compute_uv=False)
    cond = s[0] / s[-1] if s[-1] > 0 else np.inf
    # Use pinv if ill-conditioned.
    extended_gramian = -2.0 * (
        np.linalg.pinv(extended_menger_matrix)
        if cond > 1e12
        else np.linalg.inv(extended_menger_matrix)
    )
    return extended_gramian if extended else extended_gramian[1:, 1:]


def get_simplex_volume(vertices: np.ndarray) -> float:
    """
    Computes the volume of the k-simplex defined by "vertices" in R^n (any dimensions satisfying k <= n) using the
    Cayley-Menger determinant, as in [Fiedler, Matrices and Graphs in Geometry, Remark 1.4.4],
    or https://en.wikipedia.org/wiki/Cayley%E2%80%93Menger_determinant:
            vol^2 = det(M_0) * (-1)^(k+1) / ( 2^k (k!)^2 )
    where M_0 is the (k+2 x k+2) extended Gram matrix.

    When the simplex is full-dimensional (k-simplex in R^k), we compute the volume straightforwardly via the alternative
    definition of volume (see https://en.wikipedia.org/wiki/Simplex#Volume):
            vol = det(N) / (k!)
    where N is the (k x k) *difference matrix* (affine coordinates of the simplex vertices wrt the first vertex):
            N = [v1 - v0, ..., vk - v0].

    Note that a similar formula (not involving the Menger matrix) exists for a not-full-dimensional simplex (see the
    wikipedia page), although the Cayley-Menger determinant seems slightly faster.

    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a point in R^n.

    Returns:
        float: The volume of the simplex.
    """
    dimension_simplex = vertices.shape[0] - 1
    ambient_dim = vertices.shape[1]
    # If the simplex is full-dimensional, compute the volume via difference matrix.
    if dimension_simplex == ambient_dim:
        difference_matrix = vertices[1:] - vertices[0]
        numerator = abs(np.linalg.det(difference_matrix))
        denominator = math.factorial(dimension_simplex)
        volume = numerator / denominator
    # If not, compute the volume via Cayley-Menger determinant.
    else:
        extended_menger_matrix = get_menger_matrix(vertices, extended=True)
        numerator = abs(np.linalg.det(extended_menger_matrix))
        denominator = 2**dimension_simplex * math.factorial(dimension_simplex) ** 2
        volume = math.sqrt(numerator / denominator)

    return volume


def get_simplex_circumsphere(
    vertices: np.ndarray, spherical: bool = False
) -> tuple[np.ndarray, float]:
    """
    Computes the center and radius of the sphere circumscribed to the k-simplex defined by "vertices" in R^n (any
    dimensions satisfying k <= n). According to [Fiedler, Matrices and Graphs in Geometry, Theorem 2.1.1], its radius
    is obtained via
            4r^2 = q00
    and its center, in barycentric coordinates, is the (k+1)-vector
            (-2 * q01, -2 * q02, ..., -2 * q0(k+1))
    where (q00, ..., q0(k+1)) is the first row of the extended Gramian.

    On the other hand, if the simplex is spherical (i.e., seen as a subset of the unit sphere, and built from geodesic
    convex hulls), its spherical circumsphere (with center on the sphere) is the intersection of its Euclidean
    circumsphere (in the ambient space) with the unit sphere. Explicitly, its spherical center is
            center_spherical = center_euclidean / d,
    where d is the norm of center_euclidean, and its spherical radius is
            radius_chord^2 = 1 - ( ( 1 + d^2 - radius_euclidean^2 ) / (2 d) )^2,
    or, converted to geodesic distance on the sphere,
            radius_arc = arccos( ( 1 + d^2 - radius_euclidean^2 ) / (2 d) ).

    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a vertex in R^n.
        spherical (bool): Whether to compute the spherical circumsphere (center on unit sphere and geodesic radius).

    Returns:
        center (np.ndarray): The center of the circumsphere.
        radius (float): The radius of the circumsphere.
    """
    extended_gramian = get_gramian(vertices, extended=True)
    bary_coords = extended_gramian[0, 1:] / (-2)
    # bary_coords = np.clip(bary_coords, 0, 1)  # Numerical fix
    bary_coords /= np.sum(bary_coords)  # Numerical fix
    center = barycentric_to_euclidean_coordinates(vertices, bary_coords)
    radius = np.sqrt(max(float(extended_gramian[0, 0]), 0.0)) / 2
    # Spherical case.
    if spherical:
        d = float(np.linalg.norm(center))
        center = center / d
        radius = np.arccos(np.clip((1 + d**2 - radius**2) / (2 * d), -1, 1))
    return center, radius


def get_simplex_insphere(
    vertices: np.ndarray, spherical: bool = False
) -> tuple[np.ndarray, float]:
    """
    Computes the center and radius of the sphere inscribed in the k-simplex defined by "vertices" in R^n (any
    dimensions satisfying k <= n). According to [Fiedler, Matrices and Graphs in Geometry, Theorem 2.1.1], its radius
    is obtained via
            r = 1 / ( sqrt(q11) + sqrt(q22) + ... + sqrt(q(k+1)(k+1)) )
    and its center, in barycentric coordinates, is the (k+1)-vector
            (sqrt(q11), sqrt(q22), ..., sqrt(q(k+1)(k+1)) )
    where (q11, ..., q(k+1)(k+1)) is the diagonal of the (non-extended) Gramian.

    Note that another formula for the barycentric coordinates of the inradius exist, involving the area of the faces
    of the simplex [Fiedler, Matrices and Graphs in Geometry, below Theorem 2.1.3].

    On the other hand, if the simplex is spherical (i.e., seen as a subset of the unit sphere, and built from geodesic
    convex hulls), its spherical inball (with center on the sphere) is the radial projection onto the unit sphere of the
    Euclidean insphere (in the ambient space) of its cone (i.e., with the origin added). This result is found in
    [Fiedler, Matrices and Graphs in Geometry, Section 5.4]. Explicitly, its spherical center is
            center_spherical = center_euclidean / d,
    where d is the norm of center_euclidean, and its spherical radius, expressed in geodesic distance, is
            radius_spherical = arcsin( radius_euclidean / d)
    Note that this formula holds only when radius_euclidean / d is not greater than 1, which is always the case for
    points on the unit sphere.

    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a vertex in R^n.
        spherical (bool): Whether to compute the spherical insphere (center on unit sphere and geodesic radius).

    Returns:
        center (np.ndarray): The center of the insphere.
        radius (float): The radius of the insphere.
    """
    if spherical:
        origin = np.zeros(vertices.shape[1])
        vertices = np.vstack((vertices, origin))
    gramian = get_gramian(vertices, extended=False)
    # gramian_diagonal_sqrt = np.sqrt(np.clip(np.diag(gramian), 0, 1))
    gramian_diagonal_sqrt = np.sqrt(np.clip(np.diag(gramian), 0, None))
    radius = 1 / gramian_diagonal_sqrt.sum()
    bary_coords = gramian_diagonal_sqrt / gramian_diagonal_sqrt.sum()
    center = barycentric_to_euclidean_coordinates(vertices, bary_coords)
    # Spherical case.
    if spherical:
        d = float(np.linalg.norm(center))
        center = center / d
        radius = np.arcsin(np.clip(radius / d, 0, 1))
    return center, radius


def get_simplex_minisphere(
    vertices: np.ndarray, spherical: bool = False
) -> tuple[np.ndarray, float]:
    """
    Computes the center and radius of the minisphere (minimal enclosing sphere) of the k-simplex defined by
    "vertices" in R^n (any dimensions satisfying k <= n). To do so, we use the fact that the minisphere is either the
    circumsphere of the simplex, or of one of its faces. More precisely, this face is such that its circumsphere
    contains the whole simplex. This way, the computations boil down to that of circumspheres, as detailed in the
    docstring of get_simplex_circumsphere. This also holds for spherical minispheres.

    Our implementation consists in first computing the circumcenter of the whole simplex, then computing its barycentric
    coordinates. If they are all positive (i.e., circumcenter lies inside the simplex), then the minisphere has been
    found. Otherwise, the positive barycentric coordinates indicates on which face of the simplex the minicenter is
    to be found, and we compute the circumsphere again.

    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a vertex in R^n.
        spherical (bool): Whether to compute the spherical minisphere (center on unit sphere and geodesic radius).

    Returns:
        center (np.ndarray): The center of the minisphere.
        radius (float): The radius of the minisphere.
    """
    # Local copy of verts.
    vertices = vertices.copy()
    # (1) Iterate until the circumcenter lies inside the current simplex (all barycentrics >= -TOL_MINIBALL).
    while True:
        # Get circumsphere barycentrics from the extended Gramian.
        extended_gramian = get_gramian(vertices, extended=True)
        bary_coords = extended_gramian[0, 1:] / (-2)
        bary_coords /= np.sum(bary_coords)  # Numerical fix
        # Positivity check.
        positive_coords = bary_coords > -TOL_MINIBALL
        if np.all(positive_coords):
            break
        # Pathological case: if all coordinates are negative.
        if not np.any(positive_coords):
            raise ValueError(
                f"In get_simplex_minisphere, all barycentric coordinates are negative: {bary_coords}."
            )
        # Otherwise, shrink to the face spanned by the vertices with positive barycentrics and repeat.
        else:
            vertices = vertices[np.where(positive_coords)]
    # (2) Get circumcenter and radius.
    radius = np.sqrt(max(float(extended_gramian[0, 0]), 0.0)) / 2
    center = barycentric_to_euclidean_coordinates(vertices, bary_coords)
    if spherical:
        d = float(np.linalg.norm(center))
        center /= d
        radius = np.arccos(np.clip((1 + d**2 - radius**2) / (2 * d), -1, 1))
    return center, radius


def get_simplex_aspect_ratio(vertices: np.ndarray, spherical: bool = False) -> float:
    """
    Computes the aspect ratio of the k-simplex defined by "vertices" in R^n (any dimensions satisfying k <= n). It is
    defined as
            aspect_ratio = (k * r) / R
    where R is the circumradius, r the inradius, and k the dimension of the simplex. In the Euclidean case, the aspect
    ratio is always lower or equal to 1, with equality if and only if the simplex is regular.

    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a vertex in R^n.
        spherical (bool): Whether to compute the spherical circumradius and inradius.

    Returns:
        float: The aspect ratio of the simplex.
    """
    # Sanity check: if the simplex is singular, return 0.
    TOL = 1e-10
    if get_simplex_volume(vertices) < TOL:
        return 0.0
    # Special case: 0-dimensional simplices.
    dimension_simplex = vertices.shape[0] - 1
    if dimension_simplex == 0:
        return 1.0
    # Otherwise, compute the associated quantities.
    _, circumradius = get_simplex_circumsphere(vertices, spherical=spherical)
    _, inradius = get_simplex_insphere(vertices, spherical=spherical)
    if circumradius <= 0:
        raise ValueError(
            f"In get_simplex_aspect_ratio, circumradius is zero: {circumradius}."
        )
    # Sanity check: inradius must be lower than circumradius.
    if inradius > circumradius:
        raise ValueError(
            f"In get_simplex_aspect_ratio, circumradius is lower than inradius: {circumradius}, {inradius}."
        )
    aspect_ratio = (dimension_simplex * inradius) / circumradius
    return aspect_ratio


def get_simplex_aspect_ratio_2(vertices: np.ndarray, spherical: bool = False) -> float:
    """
    Parameters:
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a vertex in R^n.
        spherical (bool): Whether to compute the spherical circumradius and inradius.

    Returns:
        float: The aspect ratio of the simplex.
    """
    # Special case: 0-dimensional simplices.
    dimension_simplex = vertices.shape[0] - 1
    if dimension_simplex == 0:
        return 1.0
    # Otherwise, compute the associated quantities.
    _, circumradius = get_simplex_circumsphere(vertices, spherical=spherical)
    diam = np.max(pdist(vertices, metric="euclidean"))
    if spherical:
        diam = 2 * np.arcsin(np.clip(diam / 2, 0, 1))
    _, inradius = get_simplex_insphere(vertices, spherical=spherical)
    # Sanity check: if the simplex is singular, return 0.
    TOL = 1e-10
    if inradius < TOL:
        return 0.0
    aspect_ratio = (dimension_simplex * inradius) / diam
    return aspect_ratio


def project_onto_simplex(
    x: np.ndarray, vertices: np.ndarray, spherical: bool = False
) -> tuple[Optional[np.ndarray], float]:
    """
    Computes the (metric) projection of a point x in R^n onto the k-simplex defined by "vertices" in R^n (any dimensions
    satisfying k <= n). To do so, we use the fact that the metric projection (that is, the point of the simplex that
    minimizes the distance to x, which is unique by convexity) is actually the orthogonal projection on the
    affine subspace spanned by a face of the simplex (it can be of any dimension).

    Our implementation consists in first projecting the point x onto the affine subspace spanned by the simplex itself,
    then computing its barycentric coordinates. If they are all positive, then the projection has been found. Otherwise,
    the positive barycentric coordinates indicates on which face of the simplex the projection is to be found, and we
    repeat the process. This way, we avoid to consider all the faces of the simplex. Note that this implementation is
    somewhat similar to the function "get_simplex_minisphere".

    If the argument "spherical" is True, the simplex is considered as a spherical simplex. In this case, the projection
    is obtained by adding the origin of the simplex in the convex hull, computing the projection as in the Euclidean
    case, and projecting the projection on the unit sphere. Note that this method only works when the geodesic
    distance is lower than pi/2. Otherwise, the point projects onto the apex of the cone, and we return the distance
    pi/2 (which is a lower bound on the actual geodesic distance).

    Main steps:
        (1) Start with the full simplex.
            (1.1) Project onto affine subspace spanned by "vertices" and compute its barycentric coordinates.
            (1.2) Identify the positive barycentric coordinates.
        (2) If the orthogonal projection does not lie inside the simplex, identify the optimal face and project again.
            (2.1) Consider the face made of positive coordinates.
            (2.2) Project again onto affine subspace.
            (2.3) Identify the positive barycentric coordinates.
        (3) Compute the distance to projection.

    Parameters:
        x (np.ndarray): A 1D array of shape (n) representing a point in R^n.
        vertices (np.ndarray): A 2D array of shape (k+1, n) where each row represents a vertex in R^n.
        spherical (bool): Whether to compute the spherical minisphere (center on unit sphere and geodesic radius).

    Returns:
        x_proj (np.ndarray): The projection of x on the simplex.
        dist (float): distance from x to the simplex (that is, the distance from x to x_proj).
    """
    # (1) Start with the full simplex.
    # (1.1) Project onto affine subspace spanned by "vertices" and compute its barycentric coordinates.
    if spherical:
        # Add the origin to the simplex.
        vertices = np.vstack((vertices, np.zeros(len(x))))
    x_proj, bary_coords = project_onto_affine_subspace(x, vertices)
    # (1.2) Identify the positive barycentric coordinates.
    positive_coords = bary_coords > -TOL_PROJ_SIMPLEX
    if spherical:
        # Do not consider the radial direction.
        positive_coords[-1] = True

    # (2) If the orthogonal projection does not lie inside the simplex, identify the optimal face and project again.
    while not all(positive_coords):
        # (2.1) Consider the face made of positive coordinates.
        vertices = vertices[np.where(positive_coords)]
        # (2.2) Project again onto affine subspace.
        x_proj, bary_coords = project_onto_affine_subspace(x_proj, vertices)
        # (2.3) Identify the positive barycentric coordinates.
        positive_coords = bary_coords > -TOL_PROJ_SIMPLEX
        if spherical:
            # Do not consider the radial direction.
            positive_coords[-1] = True

    # (3) Compute the distance to projection.
    if not spherical:
        # Distance in Euclidean case.
        dist = np.linalg.norm(x - x_proj)
    else:
        x_proj_norm = np.linalg.norm(x_proj)
        if x_proj_norm < TOL_PROJ_SIMPLEX:
            # If the point is projected on the origin (apex of the cone), return a minimal value pi/2.
            x_proj = None
            dist = np.pi / 2
        else:
            # Otherwise, project onto the unit sphere.
            x_proj /= x_proj_norm
            # Distance in spherical case: convert to geodesic distance.
            dist = float(np.linalg.norm(x - x_proj))
            dist = euclidean_to_geodesic_distance(dist)
    return x_proj, dist


def project_onto_affine_subspace(
    x: np.ndarray, vertices: np.ndarray, check_in_subspace: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """
    Projects a point x of R^n onto the affine subspace spanned the k-simplex defined by "vertices" in R^n (any
    dimensions satisfying k <= n). To do so, we consider the basis
            (v1 - v0, v2 - v0, ..., vk - v0)
    of the affine space, encoded in difference_matrix, and minimize
            ||difference_matrix * affine_coords  - ( x - v0)||.
    Equivalently, the minimizer is a k-vector (b1, ..., bk) that minimizes
            ||(1 - (b1 + ... + bk)) * v0 + b1 * v1 + ... + bk * vk - x ||
    Thus we identify the barycentric coordinates of the projection.

    If check_in_subspace is true, checks whether the point x lies into the affine subspace (the residuals of the
    minimization must be small), and raises an error if not.

    In addition, when the simplex is full-dimensional (i.e., k = n+1), we use a slightly different formulation, using
    the function np.linalg.solve instead of np.linalg.lstsq. This is typically faster. More precisely, we use that the
    barycentric coordinates are defined by:
          x = b0 * v0 + v1 * v1 + ... + bk * vk
         and  b0 + b1 + ... + bk = 1.
    To solve for b, we form the augmented system
           [ v0  v1  ...  vk ]
           [ 1   1   ...   1 ]
    which is an (n+1) x (k+1) matrix. We also form the right‐hand side
           [ x ]
           [ 1 ].
    The system is then solved with numpy.

    Parameters:
        x (np.ndarray): The point in R^n to be projected.
        vertices (list or np.ndarray): A list or array of m affinely independent points (each of shape (n,))
        check_in_subspace (bool): Whether to check is the point belongs to the affine subspace.

    Returns:
        x_proj (np.ndarray): The projection of x onto the affine subspace.
        bary_coords (np.ndarray): The barycentric coordinates of the projection wrt the simplex.
    """
    v0 = vertices[0]
    # (1) 0-dimensional case.
    if vertices.shape[0] == 1:
        # If there is only one vertex, the affine subspace is just that point.
        if check_in_subspace and np.linalg.norm(x - v0) > TOL_IN_AFFINE_SUBSPACE:
            raise RuntimeError(
                f"In project_onto_affine_subspace, point does not belong to affine subspace (distance =  "
                f"{np.linalg.norm(x - v0)})."
            )
        x_proj = v0
        bary_coords = np.array([1])
    # (2) Full-dimensional case.
    elif vertices.shape[0] == vertices.shape[1] + 1:
        augmented_system = np.vstack([vertices.T, np.ones((1, vertices.shape[0]))])
        rhs = np.append(x, 1)
        bary_coords = np.linalg.solve(augmented_system, rhs)
        x_proj = x
    # (3) Intermediate case.
    else:
        # Solve the least squares problem.
        difference_matrix = (vertices[1:] - v0).T
        affine_coords, residuals, _, _ = np.linalg.lstsq(
            difference_matrix, x - v0, rcond=None
        )
        # Deduce the projection.
        x_proj = v0 + difference_matrix.dot(affine_coords)
        # Build the barycentric coordinates.
        bary_coords = np.concatenate(([1 - np.sum(affine_coords)], affine_coords))
        if check_in_subspace and any(residuals >= TOL_IN_AFFINE_SUBSPACE):
            raise RuntimeError(
                f"In project_onto_affine_subspace, point does not belong to affine subspace (residuals =  "
                f"{residuals})."
            )
    # Sanity check: barycentric coordinates must sum to 1.
    if not np.isclose(bary_coords.sum(), 1.0):
        raise RuntimeError(
            f"In project_onto_affine_subspace, barycentric coordinates do not sum to 1: {bary_coords}."
        )
    return x_proj, bary_coords
