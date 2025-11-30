"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/cells.py

------------------------------------------------------------------------------------------------------------------------

This module gathers the domain, gluing and inverse characteristic maps of several CW complexes, to be used in CellData.

------------------------------------------------------------------------------------------------------------------------

To do:
    - Use "_line_representative" systematically. For instance, in Stiefel's In "basis_to_frame".
    - Write a proper docstring for "indices_axes_to_basis" and "gluing_map_stiefel".

------------------------------------------------------------------------------------------------------------------------

General-purpose functions:
    sample_stiefel
    product_balls_to_ball
    ball_to_product_balls
    hemisphere_to_disk
    disk_to_hemisphere

Real projective space:
    domain_real_projective_space
    gluing_map_real_projective_space
    inverse_characteristic_map_real_projective_space

Complex projective space:
    domain_complex_projective_space
    gluing_map_complex_projective_space
    inverse_characteristic_map_complex_projective_space

Grassmannian:
    TOL_OREF
    generate_schubert_symbols
    compute_oref
    get_schubert_symbol
    rotation_in_plane
    composition_of_rotations
    characteristic_map_grassmannian_from_parameters
    inverse_characteristic_map_grassmannian_from_parameters
    domain_grassmannian
    gluing_map_grassmannian
    inverse_characteristic_map_grassmannian

Orthogonal group:
    TOL_REFLECT
    TOL_SIGN
    generate_admissible_sequences
    reflection_along_hyperplane
    rho_factor
    decompose_into_reflections
    _line_representative
    domain_orthogonal_group
    gluing_map_orthogonal_group
    inverse_characteristic_map_orthogonal_group

Stiefel manifold:
    TOL_STIEFEL
    generate_invariants_stiefel
    dimension_cell_stiefel
    basis_to_frame
    indices_axes_to_basis
    domain_stiefel
    gluing_map_stiefel
    inverse_characteristic_map_stiefel

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
from itertools import combinations

# Third-party library imports.
import numpy as np

# Local module imports.
from approximation import CellData

# # Profiling
# from line_profiler import profile
# LINE_PROFILE = 1

""" General-purpose functions """


def sample_stiefel(d: int, n: int) -> np.ndarray:
    """Generate random frames, for debugging."""
    random_tuple = np.random.standard_normal(size=(n, d))
    q, r = np.linalg.qr(random_tuple, mode="reduced")
    signs = np.sign(np.diag(r))
    q *= signs  # Correct column signs so that R has positive diagonal
    return q.T


def product_balls_to_ball(
    vect_list: list[np.ndarray], tol: float = 1e-12
) -> np.ndarray:
    """Homeomorphism  B_{d1} x ... x B_{dk}  ->  B_{d1+...+dk}  where Bd is the unit ball of R^d."""
    # If the all points lie at the origin, return the origin.
    if all(np.linalg.norm(v) < tol for v in vect_list):
        return np.zeros(sum(len(v) for v in vect_list))
    # Otherwise, concatenate the vectors and apply a block-normalization.
    else:
        vect = np.concatenate(vect_list)
        scaling = max(np.linalg.norm(v) for v in vect_list) / np.linalg.norm(vect)
        return scaling * vect


def ball_to_product_balls(
    vect: np.ndarray, dimensions: list[int], tol: float = 1e-6
) -> list[np.ndarray]:
    """Homeomorphism  B_{d1+...+dk}  ->  B_{d1} x ... x B_{dk}  where Bd is the unit ball of R^d."""
    # Sanity check: correct dimensions.
    if not len(vect) == sum(dimensions):
        raise ValueError(f"In ball_to_product_balls, {len(vect)} and {dimensions}.")
    # Sanity check: inside the ball.
    norm = np.linalg.norm(vect)
    if norm > 1 + tol:
        raise ValueError(
            f"In ball_to_product_balls, not in unit ball: norm {norm} vs {1 + tol}."
        )
    # If the point lie at the origin, return the origin.
    if norm < tol:
        return [np.zeros(d) for d in dimensions]
    # Otherwise, split the vector and apply a block-normalization.
    else:
        vect_list = np.split(vect, np.cumsum(dimensions)[:-1])
        scaling = np.linalg.norm(vect) / max(np.linalg.norm(v) for v in vect_list)
        return [scaling * v for v in vect_list]


def hemisphere_to_disk(x: np.ndarray) -> np.ndarray:
    """Stereographically project x ∈ S^{n-1} ⊂ R^n with x[-1] >= 0 onto the unit ball in R^{n-1}."""
    return x[:-1] / (1 + x[-1])


def disk_to_hemisphere(y: np.ndarray) -> np.ndarray:
    """Inverse to "hemisphere_to_disk": takes y in the unit ball of R^{n-1} and returns x ∈ S^{n-1} with x_n>=0."""
    norm_y = y.dot(y)
    denom = 1 + norm_y
    x = np.empty(y.shape[0] + 1)
    x[:-1] = 2 * y / denom
    x[-1] = (1 - norm_y) / denom
    return x


""" Real projective space """


def domain_real_projective_space(cell: CellData, proj: np.ndarray) -> bool:
    return np.shape(proj) == (cell.dimension + 1, cell.dimension + 1)


def gluing_map_real_projective_space(vect: np.ndarray) -> np.ndarray:
    """Convert the vector onto a rank-1 projection matrix."""
    # Numerical fix: point is assumed to be on the boundary of the ball.
    vect = vect / np.linalg.norm(vect)
    # Convert to projection matrix.
    proj = np.outer(vect, vect)
    return proj


def inverse_characteristic_map_real_projective_space(proj: np.ndarray) -> np.ndarray:
    """Convert the projection matrix to a vector."""
    u, _, _ = np.linalg.svd(proj, full_matrices=False)
    vect = u[:, 0]
    # Correct the sign.
    if vect[-1] < 0:
        vect *= np.sign(vect[-1])
    # Discard the last component.
    vect = vect[:-1]
    return vect


""" Complex projective space """

TOL_CP = 1e-10


def domain_complex_projective_space(cell, proj: np.ndarray) -> bool:
    # Check shape.
    cell_complex_dimension = cell.dimension // 2
    if proj.shape != (cell_complex_dimension + 1, cell_complex_dimension + 1):
        return False
    # Sanity checks: the matrix should be Hermitian.
    proj = proj.astype(complex, copy=False)
    if not np.allclose(proj, proj.conj().T, atol=TOL_CP, rtol=0.0):
        raise ValueError(
            f"In domain_complex_projective_space, the matrix is self-adjoint: {proj}."
        )
    if not np.allclose(proj @ proj, proj, atol=TOL_CP, rtol=0.0):
        raise ValueError(
            f"In domain_complex_projective_space, the matrix is idempotent: {proj}."
        )
    trace = np.trace(proj)
    if not (abs(trace.imag) <= TOL_CP and abs(trace.real - 1.0) <= TOL_CP):
        raise ValueError(
            f"In domain_complex_projective_space, the matrix does not have trace 1: {proj} -> {trace}."
        )
    return True


def gluing_map_complex_projective_space(z_real: np.ndarray) -> np.ndarray:
    # Create a complex vector from real.
    z_real = np.asarray(z_real, float).ravel()
    if z_real.size % 2 != 0:
        raise ValueError(
            f"In gluing_map_complex_projective_space, expected even length real vector encoding a complex "
            "vector, got {z_real}"
        )
    z = z_real[::2] + 1j * z_real[1::2]
    # Numerical fix: normalize the vector.
    z = z / np.linalg.norm(z)
    # Create a projection matrix.
    proj = np.outer(z, np.conjugate(z))
    # Numerically fix: enforce Hermitian matrix.
    proj = 0.5 * (proj + proj.conj().T)  # Hermitian matrix
    eigen_vals, eigen_vecs = np.linalg.eigh(proj)
    z = eigen_vecs[:, int(np.argmax(eigen_vals))]  # top eigenvector
    z /= np.linalg.norm(z)
    proj = np.outer(z, np.conjugate(z))  # exact rank-1 projection
    return proj


def inverse_characteristic_map_complex_projective_space(proj: np.ndarray) -> np.ndarray:
    """Extract ball coordinates y in R^{2m} from a projection P in CP^m by picking a canonical lift z."""
    proj = np.asarray(proj, complex)
    # P = 0.5 * (P + P.conj().T)  # enforce Hermitian
    m = proj.shape[0] - 1
    # Get top eigenvector.
    eigen_vals, eigen_vecs = np.linalg.eigh(proj)
    z = eigen_vecs[:, int(np.argmax(eigen_vals))]
    z /= np.linalg.norm(z)
    # Fix global phase: make z[-1] real and nonnegative.
    if abs(z[-1]) > TOL_CP:
        z *= np.exp(-1j * np.angle(z[-1]))  # make z[-1] real >= 0 (up to sign)
        if z[-1].real < 0:
            z = -z
    # Boundary case: if z[-1] is approximately zero, use largest nonzero coordinate to fix the phase.
    else:
        j = int(np.argmax(np.abs(z)))
        if abs(z[j]) > TOL_CP:
            z *= np.exp(-1j * np.angle(z[j]))
            if z[j].real < 0:
                z = -z
    # Create a real vector.
    w = z[:-1]  # discard last coordinate
    y = np.empty(2 * m, dtype=float)
    y[::2] = w.real
    y[1::2] = w.imag
    return y


""" Grassmannian """

# Zero out small entries (in compute_oref and characteristic_map_grassmannian_from_parameters).
TOL_OREF = 1e-6  # previously 1e-14


def generate_schubert_symbols(d, n):
    return sorted(combinations(range(0, n), d), key=sum)


def compute_oref(mat: np.ndarray) -> np.ndarray:
    """
    Compute the Orthogonal Row Echelon Form of a matrix "mat".

    Main steps:
        (1) Put in Row Echelon Form.
            (1.1) Flip first, to apply conventional Gaussian elimination.
            (1.2) Main loop: Gaussian elimination.
                (1.2.1) Find pivot in column "col", starting from "row".
                (1.2.2) Swap pivot row into position.
                (1.2.3) Normalize pivot row.
                (1.2.4) Eliminate all other entries in this column.
            (1.3) Zero out tiny numerical leftovers.
            (1.4) Flip back.
        (2) Normalize the matrix.
            (2.1) Make rows orthonormal.
            (2.2) Make pivots positive.
    """
    # (1) Put in Row Echelon Form.
    # (1.1) Flip first, to apply conventional Gaussian elimination.
    mat = np.flip(mat)
    # (1.2) Main loop: Gaussian elimination.
    mat = mat.astype(float).copy()
    m, n = mat.shape
    row = 0
    for col in range(n):
        # (1.2.1) Find pivot in column "col", starting from "row".
        pivot = np.argmax(np.abs(mat[row:m, col])) + row
        if abs(mat[pivot, col]) < TOL_OREF:  # no pivot in this column
            continue
        # (1.2.2) Swap pivot row into position.
        if pivot != row:
            mat[[row, pivot], :] = mat[[pivot, row], :]
        # (1.2.3) Normalize pivot row.
        mat[row, :] /= mat[row, col]
        # (1.2.4) Eliminate all other entries in this column.
        for r in range(m):
            if r != row:
                mat[r, :] -= mat[r, col] * mat[row, :]
        row += 1
        if row == m:
            break
    # (1.3) Zero out tiny numerical leftovers.
    mat[np.abs(mat) < TOL_OREF] = 0.0
    # (1.4) Flip back.
    mat = np.flip(mat)

    # (2) Normalize the matrix.
    # (2.1) Make rows orthonormal.
    q, _ = np.linalg.qr(mat.T)
    mat = q.T
    # (2.2) Make pivots positive.
    for v in mat:
        idx_last_nonzero = np.nonzero(v)[0][-1]
        if v[idx_last_nonzero] < 0:
            v *= -1
    return mat


def get_schubert_symbol(oref: np.ndarray) -> tuple[int, ...]:
    """The input "oref" must be in OREF."""
    # Sanity check: rows must be orthonormal.
    if not np.allclose(oref @ oref.T, np.eye(oref.shape[0])):
        raise ValueError(
            f"In get_schubert_symbol, rows not orthonormal: : {oref @ oref.T}."
        )
    # Compute Schubert symbol.
    return tuple(int(np.max(np.nonzero(t))) for t in oref)


def rotation_in_plane(u: np.ndarray, v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Represents T(u,v)x where T(u,v) is the rotation in the plane spanned by u and v that sends u to v."""
    return x - np.dot(u + v, x) / (1 + np.dot(u, v)) * (u + v) + 2 * np.dot(u, x) * v


def composition_of_rotations(
    oref: np.ndarray, schubert_symbol: tuple[int, ...], x: np.ndarray, inverse=False
) -> np.ndarray:
    """
    Represents Tx where T = T(bn, vn) T(bn−1, vn−1) ... T(b1, v1), where the v's are the input "rref", and the b's are
    the canonical vectors of R^n associated to its Schubert symbol.
    If inverse is True, computes instead T^{-1}x where T^{-1} = T(v1, b1) ... T(vn, bn).
    """
    # If the basis is empty, the operator is the identity.
    if not oref.size:
        return x
    # Sanity check: rows must be orthonormal.
    if not np.allclose(oref @ oref.T, np.eye(oref.shape[0])):
        raise ValueError("In composition_of_rotations, rows not orthonormal.")
    # Compute the composition recursively.
    ambient_dim = len(x)
    if not inverse:
        for i, symb in enumerate(schubert_symbol):
            b = np.zeros(ambient_dim)
            b[symb] = 1
            x = rotation_in_plane(b, oref[i], x)
    else:
        for i, symb in reversed(list(enumerate(schubert_symbol))):
            b = np.zeros(ambient_dim)
            b[symb] = 1
            x = rotation_in_plane(oref[i], b, x)
    return x


def characteristic_map_grassmannian_from_parameters(
    vect: np.ndarray,
    schubert_symbol: tuple[int, ...],
    ambient_dim: int,
    boundary: bool = False,
) -> np.ndarray:
    """
    Implements the characteristic map
            B_k  ->  B_1 x ... x B_d  ->  D_1 x ... x D_d  ->  e'(sigma)
    where
        the basis represents a d-dimensional subspace of R^n,
        e'(sigma) is the set of subspaces of symbol sigma, represented though their RREF,
        D_i is the set of unit vectors in H_i with all sigma_j coordinates equal to zero, for j<i,
        H_i is the set of vectors of R^n with only first sigma_i coordinates non-zero and positive sigma_ith coordinate,
        B_i is the unit ball of the Euclidean space of dimension sigma_i - i,
        k = sum(sigma) - d(d-1)/2 is the dimension of the cell e'(sigma).
    In addition, we consider its continuous extension to the boundary,
            bd(B_k)  ->  bd(e'(sigma))
    where the boundary of e'(sigma) is seen as the union of the lower-dimensional cells of the complex. In this case,
    the output may not be in OREF, so we apply the reduction afterward. If the input belongs to the boundary of B_k,
    then its image must have a lower Schubert symbol. When the parameter boundary is True, we check for this fact.
    """
    # (1) B_k  ->  B_1 x ... x B_d
    dimensions = [d - i for i, d in enumerate(schubert_symbol)]
    vect_list = ball_to_product_balls(vect=vect, dimensions=dimensions)
    # (2) B_1 x ... x B_d  ->  D_1 x ... x D_d
    for i, v in enumerate(vect_list):
        # Project disk on hemisphere.
        v = disk_to_hemisphere(v)
        # Add zero coordinates, at place sigma_jth for j<i.
        for j in schubert_symbol[:i]:
            v = np.insert(v, j, 0)
        # Pad to ambient dimension.
        v = np.pad(v, (0, ambient_dim - len(v)))
        # Update list.
        vect_list[i] = v
    vect_list = np.array(vect_list)
    # (3) D_1 x ... x D_d  ->  e'(sigma)
    oref = np.empty((0, ambient_dim))
    for i, v in enumerate(vect_list):
        x = composition_of_rotations(oref, schubert_symbol[:i], v, inverse=False)
        oref = np.vstack([oref, x])
    # (4) Apply reduction if the input belongs to the boundary.
    if boundary:
        # Zero out small values.
        oref[np.abs(oref) < TOL_OREF] = 0.0
        # Compute OREF.
        oref = compute_oref(oref)
        # Sanity check: lower symbol.
        if not sum(get_schubert_symbol(oref)) < sum(schubert_symbol):
            raise ValueError(
                f"Error in characteristic_map_grassmannian_from_parameters: {get_schubert_symbol(oref)} >= {schubert_symbol}. "
                f"OREF is {oref}, and tol is {TOL_OREF}."
            )
    # If not, the matrix must already be in OREF.
    else:
        # Sanity check: rows must be orthonormal.
        if not np.allclose(oref @ oref.T, np.eye(oref.shape[0])):
            raise ValueError(
                "In characteristic_map_grassmannian_from_parameters, rows not orthonormal."
            )
    return oref


def inverse_characteristic_map_grassmannian_from_parameters(
    oref: np.ndarray, schubert_symbol: tuple[int, ...]
):
    """
    Implements the inverse characteristic map
            e'(sigma)  ->  D_1 x ... x D_d  ->  B_1 x ... x B_d  ->  B_k
    where
        the basis represents a d-dimensional subspace of R^n,
        e'(sigma) is the set of subspaces of symbol sigma, represented though their RREF,
        D_i is the set of unit vectors in H_i with all sigma_j coordinates equal to zero, for j<i,
        H_i is the set of vectors of R^n with only first sigma_i coordinates non-zero and positive sigma_ith coordinate,
        B_i is the unit ball of the Euclidean space of dimension sigma_i - i,
        k = sum(sigma) - d(d-1)/2 is the dimension of the cell e'(sigma).
    """
    # Sanity check: rows must be orthonormal.
    if not np.allclose(oref @ oref.T, np.eye(oref.shape[0])):
        raise ValueError(
            f"In inverse_characteristic_map_grassmannian_from_parameters, rows not orthonormal: {oref @ oref.T}."
        )
    # (1) e'(sigma)  ->  D_1 x ... x D_d
    vect_list = []
    while oref.size:  # while not empty
        # Compute the new vector.
        v = composition_of_rotations(
            oref[:-1], schubert_symbol[: (len(oref) - 1)], oref[-1], inverse=True
        )
        vect_list.append(v)
        # Delete the last row of the basis.
        oref = oref[:-1]
    # Re-order the vectors in accordance with initial ordering.
    vect_list.reverse()
    # Sanity check: vectors must have unit norm.
    if not np.allclose([np.linalg.norm(v) for v in vect_list], 1):
        raise ValueError(
            f"In inverse_characteristic_map_grassmannian_from_parameters, vectors not unitary: {vect_list}."
        )
    # (2) D_1 x ... x D_d  ->  B_1 x ... x B_d
    # Delete some entries.
    for i, v in enumerate(vect_list):
        # Keep only coordinates before the sigma_ith one (included).
        v = v[: (schubert_symbol[i] + 1)]
        # Discard the sigma_jth coordinates for j<i.
        v = np.delete(v, schubert_symbol[:i])
        # Project hemisphere on disk.
        v = hemisphere_to_disk(v)
        # Update list.
        vect_list[i] = v
    # (3) B_1 x ... x B_d  -> B_k
    vect = product_balls_to_ball(vect_list)
    # Sanity check: output vector must have correct dimension.
    if (
        len(vect)
        != sum(schubert_symbol) - len(schubert_symbol) * (len(schubert_symbol) - 1) / 2
    ):
        raise ValueError(
            f"Error in inverse_characteristic_map_grassmannian_from_parameters, inconsistent length: {len(vect)} and {schubert_symbol}."
        )
    return vect


def domain_grassmannian(
    cell: "CellData", plane: tuple[np.ndarray, tuple[int, ...]]
) -> bool:
    return plane[1] == cell.invariant[1]


def gluing_map_grassmannian(
    cell: "CellData", vect: np.ndarray
) -> tuple[np.ndarray, tuple[int, ...]]:
    # Numerical fix: point is assumed to be on the boundary of the ball.
    vect = vect / np.linalg.norm(vect)
    # Compute orthogonal reduced echelon form.
    oref = characteristic_map_grassmannian_from_parameters(
        vect=vect,
        schubert_symbol=cell.invariant[1],
        ambient_dim=cell.invariant[0],
        boundary=True,
    )
    # Deduce Schubert symbol.
    symb = get_schubert_symbol(oref)
    return oref, symb


def inverse_characteristic_map_grassmannian(
    plane: tuple[np.ndarray, tuple[int, ...]],
) -> np.ndarray:
    return inverse_characteristic_map_grassmannian_from_parameters(
        oref=plane[0], schubert_symbol=plane[1]
    )


""" Orthogonal group """

# Zero out small entries (in decompose_into_reflections).
TOL_REFLECT = 1e-10
# Identify last nonzero coordinate (in _line_representative).
TOL_SIGN = 1e-12


def generate_admissible_sequences(n: int) -> list[tuple[int, ...]]:
    """
    Return all admissible sequences I=(i1,...,im) with n>i1>...>im>0, plus the empty tuple ().
    Sorted by increasing cell dimension (sum(I)), with len(I) as tie-breaker.
    """
    if n < 1:
        raise ValueError("n must be ≥ 1")
    dims = list(range(1, n))  # possible i values are 1,...,n-1
    seqs: list[tuple[int, ...]] = [()]
    for r in range(1, len(dims) + 1):
        for comb in combinations(dims, r):
            seqs.append(tuple(sorted(comb, reverse=True)))  # strictly decreasing
    seqs.sort(key=lambda I: (sum(I), len(I)))
    return seqs


def reflection_along_hyperplane(normal: np.ndarray) -> np.ndarray:
    """
    Householder reflection across the hyperplane orthogonal to "normal", i.e., the matrix
            r(v) = I - 2 v v^T / (v^T v).
    """
    denom = float(normal @ normal)
    if denom == 0.0:
        return np.eye(len(normal))
    return np.eye(len(normal)) - 2.0 * np.outer(normal, normal) / denom


def rho_factor(normal: np.ndarray) -> np.ndarray:
    """
    The map rho in Hatcher's description of a CW structure for SO(n). Given a vector, it is defined as
        rho(normal) = r(normal) r(e1)
    where r is reflection_along_hyperplane and e1 is the first basis vector.
    """
    e1 = np.zeros(normal.shape[0])
    e1[0] = 1.0
    return reflection_along_hyperplane(normal) @ reflection_along_hyperplane(e1)


def decompose_into_reflections(orth: np.ndarray) -> tuple[list[np.ndarray], list[int]]:
    """
    Decomposes an orthogonal matrix into a sequence of reflections. The function iteratively reduces the size of the
    orthogonal matrix by applying reflections until it is fully decomposed. See [Hatcher, Algebraic Topology, proof of
    Proposition 3D.1]. The reconstruction reads:
            orth = rho(axes[0]) @ rho(axes[1]) @ ... @ rho(axes[m-1])

    Parameters:
        orth (np.ndarray): The orthogonal matrix to decompose.

    Returns:
        axes (dict): A dictionary where keys are indices and values are the reflection axes.
        tup (list): A list of indices representing the order of reflections.
    """
    # Initialize.
    orth = orth.copy()
    n = orth.shape[0]
    axes: list[np.ndarray] = []
    tup: list[int] = []
    # Parse the dimensions in decreasing order, from n to 2.
    for k in range(n, 1, -1):
        # Consider only the entries up to "k".
        block = orth[:k, :k]
        # Last canonical basis vector of R^k.
        ek = np.zeros(k)
        ek[k - 1] = 1.0
        # Current image of ek.
        x = block @ ek
        v = ek - x
        v_norm = np.linalg.norm(v)
        # If ek is already fixed, we're already in the SO(k-1) subgroup..
        if v_norm <= TOL_REFLECT:
            continue
        # Otherwise, the action on ei is not trivial, and we subtract the found reflection to orth.
        v /= v_norm
        # Upper hemisphere representative.
        if v[-1] < 0:
            v = -v
        # Peel on the left.
        r_inv = rho_factor(v)  # k×k
        orth[:k, :k] = r_inv.T @ block
        # Create axes and invariant.
        v_full = np.zeros(n)
        v_full[:k] = v
        axes.append(v_full)
        tup.append(k - 1)
    return axes, tup


def _line_representative(v: np.ndarray, eps: float = TOL_SIGN) -> np.ndarray:
    """Pick a canonical representative of the line [v] in RP^k, by making the last nonzero coordinate positive."""
    idx = np.where(np.abs(v) > eps)[0]
    # if idx.size == 0:
    #     return v
    j = int(idx[-1])
    return -v if v[j] < 0 else v


def domain_orthogonal_group(
    cell: "CellData",
    transformation: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[int, ...]],
) -> bool:
    """A point lies in a cell iff its extracted admissible sequence matches the cell invariant."""
    return transformation[2] == cell.invariant[1]


def gluing_map_orthogonal_group(
    cell: "CellData",
    vect: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], tuple[int, ...]]:
    """
    Implements the gluing map for the orthogonal group. From a point in R^k and a cell, a set of axes is computed,
    and the orthogonal matrix constructed. Note that, since the input point lies on the boundary of the ball,
    the matrix must lie in a lower-dimensional cell than the current one. In particular, its invariant (axes and
    tuple) must be recomputed.

    Main steps:
        (1) Get the axes of reflection.
            (1.1) Map back the point in ball to product of balls.
            (1.2) Lift the vectors to hemispheres above disk (via stereographic projection).
            (1.3) Pad to ambient dimension.
        (2) Build the orthogonal matrix.
            (2.1) Compute the reflections.
            (2.2) Take the product.
        (3) Compute the invariants of the orthogonal matrix.
    """
    n, tup = cell.invariant
    # Numerical fix: point is assumed to be on the boundary of the ball.
    vect = vect / np.linalg.norm(vect)
    # (1) Get the axes of reflection.
    # (1.1) Map back the point in ball to product of balls.
    disks = ball_to_product_balls(vect, tup)
    # (1.2) Lift the vectors to hemisphere above disk (via stereographic projection).
    axes = [disk_to_hemisphere(u) for u in disks]
    axes = [_line_representative(a) for a in axes]
    # (1.3) Pad to ambient dimension.
    axes = [np.pad(a, (0, n - len(a))) for a in axes]
    # (2) Build the orthogonal matrix.
    # (2.1) Compute the reflections.
    e1 = np.zeros(n)
    e1[0] = 1.0
    reflections = [
        reflection_along_hyperplane(v) @ reflection_along_hyperplane(e1) for v in axes
    ]
    # (2.2) Take the product.
    orth = (
        np.eye(n)
        if len(reflections) == 0
        else (
            reflections[0]
            if len(reflections) == 1
            else np.linalg.multi_dot(reflections)
        )
    )
    # (3) Compute the invariants of the orthogonal matrix.
    axes_out, tup_out_list = decompose_into_reflections(orth)
    tup_out = tuple(tup_out_list)
    # Sanity check: the invariant must decrease.
    if not sum(tup_out) < sum(tup):
        raise ValueError(
            f"Boundary gluing did not lower invariant: {tup} -> {tup_out}."
        )
    return orth, tuple(axes_out), tup_out


def inverse_characteristic_map_orthogonal_group(
    transformation: tuple[np.ndarray, tuple[np.ndarray, ...], tuple[int, ...]],
) -> np.ndarray:
    """
    Implements the inverse characteristic map for the orthogonal group. It takes a transformation (a tuple containing
    an orthogonal matrix, a sequence of reflection axes, and a tuple of indices) and maps it back to a point in the
    ball B^k where k is the dimension of the cell.
    """
    axes, tup = transformation[1], transformation[2]
    # Restrict the vectors to the first subspace on which they act.
    axes_reduced: list[np.ndarray] = []
    for v_full, i in zip(axes, tup):
        v = np.asarray(v_full[: i + 1], dtype=float)
        # Swap sign if last entry is negative.
        if v[-1] < 0:
            v = -v
        axes_reduced.append(hemisphere_to_disk(v))
    # Apply homeomorphism from product of balls to ball.
    return product_balls_to_ball(axes_reduced)


""" Stiefel manifold """

TOL_STIEFEL = 1e-10


def generate_invariants_stiefel(
    n: int, k: int
) -> list[tuple[int, int, tuple[int, ...]]]:
    """
    Generate all invariants (n, k, I) indexing normal cells in the CW structure on the real Stiefel manifold V_k(R^n).
    Here I is a (possibly empty) tuple of integers
            I = (i1, ..., ir)
    with
            n >= i1 > ... > ir > n-k.
    The empty tuple () corresponds to the unique 0-cell.
    """
    if not (1 <= k <= n):
        raise ValueError(
            f"In generate_stiefel_invariants, need 1 <= k <= n, got k={k}, n={n}."
        )
    invariants: list[tuple[int, int, tuple[int, ...]]] = []
    # 0-cell: empty index set.
    invariants.append((n, k, ()))
    # Allowed indices for normal cells: {n-k+1, ..., n}
    allowed = list(range(n - k + 1, n + 1))
    # Nonempty subsets, written in *decreasing* order as in Mosher–Tangora
    for r in range(1, k + 1):
        for combo in combinations(allowed, r):
            ind = tuple(sorted(combo, reverse=True))
            invariants.append((n, k, ind))
    return invariants


def dimension_cell_stiefel(indices: tuple[int, ...]) -> int:
    """
    Dimension of a normal cell of V_{n,k} indexed by a tuple of integers
            indices = (i1, ..., ir)
    with n >= i1 > ... > ir > n-k. The dimension is
            dim = sum_j (i_j - 1).
    """
    return sum(i - 1 for i in indices)


def basis_to_frame(
    basis: np.ndarray,
) -> tuple[np.ndarray, tuple[int, ...], tuple[np.ndarray, ...]]:
    """
    Given a k×n matrix "basis" (rows = k vectors in R^n), return:
        frame:      k×n matrix with orthonormal rows (a point of V_{n,k}, in "row" convention)
        indices:    (i1, ..., ir), the normal-cell indices (strictly decreasing, all > n-k)
        axes:       tuple of unit vectors u in R^n (projective axes) used as normal vectors for the transformation.
                    Each u is supported in the first i coordinates (zeros after i).
    """
    # Sanity check: correct shape.
    if basis.ndim != 2:
        raise ValueError(f"In basis_to_frame, basis must be a 2D array, got {basis}.")
    k, n = basis.shape
    if not (0 < k <= n):
        raise ValueError(f"In basis_to_frame, need 0 < k <= n, got k={k}, n={n}.")
    # Sanity check: orthonormal rows.
    if not np.allclose(basis @ basis.T, np.eye(k), atol=TOL_STIEFEL, rtol=0.0):
        raise ValueError(f"In basis_to_frame, basis is not orthonormal: {basis}.")
    # We work in V = frame^T. It is n×k with orthonormal columns.
    V = basis.T.copy()
    indices: list[int] = []
    axes: list[np.ndarray] = []
    # Recursively reduce ambient dimension m from n down to n-k.
    m = n
    for kk in range(k, 0, -1):
        # Last column in current stage.
        v = V[:m, kk - 1]
        e = np.zeros(m)
        e[-1] = 1.0
        # Normal vector u = (e - v)/||e - v|| so that H_u(v) = e, for Householder transformation.
        u = e - v
        nu = np.linalg.norm(u)
        # If already in the lower subcomplex V_{m-1,kk-1}.
        # if np.allclose(v, e, atol=TOL_STIEFEL, rtol=0.0):
        if nu < TOL_STIEFEL:
            V = V[: m - 1, : kk - 1]
            m -= 1
            continue
        u = u / nu
        # Deterministic projective representative: ensure last coordinate is nonnegative.
        if u[-1] < 0:
            u = -u
        # Record index and embed axis into R^n (zeros after m).
        u_full = np.zeros(n)
        u_full[:m] = u
        indices.append(m)
        axes.append(u_full)
        # Apply reflection on the first m coordinates to the first kk columns:
        # The Householder transformation is H = I - 2 u u^T, so H * x = x - 2 u (u^T x).
        x = V[:m, :kk]
        V[:m, :kk] = x - 2.0 * np.outer(u, u @ x)
        # Drop the last column (now approximatly e_m) and the last coordinate.
        V = V[: m - 1, : kk - 1]
        m -= 1
    return basis, tuple(indices), tuple(axes)


def indices_axes_to_basis(
    indices: tuple[int, ...],
    axes: tuple[np.ndarray, ...],
    n: int,
    k: int,
) -> np.ndarray:
    """
    Inverse of "basis_to_frame".

    Parameters:
        indices: Strictly decreasing indices (i1 > i2 > ... > ir) with n >= i_j > n-k. Each index m means: at the stage
            with ambient dimension m, a nontrivial Householder reflection was used.
        axes: Same length as "indices". Each axis is a nonzero vector in R^n representing the Householder normal u.
        n:  Ambient dimension.
        k: Frame length.

    Returns:
        basis: A k×n array with orthonormal rows.
    """
    indices = tuple(int(i) for i in indices)
    axes = tuple(np.asarray(a, dtype=float) for a in axes)
    # Sanity checks.
    if len(indices) != len(axes):
        raise ValueError(
            f"In indices_axes_to_basis, indices and axes must have the same length, got {len(indices)} and {len(axes)}."
        )
    if not (0 < k <= n):
        raise ValueError(
            f"In indices_axes_to_basis, need 0 < k <= n, got k={k}, n={n}."
        )
    if any(indices[j] <= indices[j + 1] for j in range(len(indices) - 1)):
        raise ValueError(
            "In indices_axes_to_basis, indices must be strictly decreasing."
        )
    for a in axes:
        if a.ndim != 1 or a.shape[0] != n:
            raise ValueError(
                f"In indices_axes_to_basis, each axis must have shape ({n},). Got {a.shape}."
            )
    lo = n - k + 1
    if any((i < lo or i > n) for i in indices):
        raise ValueError(
            f"In indices_axes_to_basis, each index must satisfy {lo} <= i <= {n} for V_{{n,k}} with k={k}."
        )
    # Start in ambient dimension m0 = n-k with 0 columns.
    idx_to_axis = {i: a for i, a in zip(indices, axes)}
    m0 = n - k
    V = np.zeros((m0, 0), dtype=float)
    # Build up to (n, k).
    for m in range(m0 + 1, n + 1):
        # Number of columns after appending e_m.
        kk = m - m0
        # Embed previous (m-1)×(kk-1) into m×(kk-1) by adding a zero last coordinate.
        if kk == 1:
            V_ext = np.zeros((m, 0), dtype=float)
        else:
            V_ext = np.vstack([V, np.zeros((1, kk - 1), dtype=float)])
        # Append e_m.
        e = np.zeros((m, 1), dtype=float)
        e[-1, 0] = 1.0
        X = np.hstack([V_ext, e])  # m×kk
        # Optional reflection at this stage.
        if m in idx_to_axis:
            u_full = idx_to_axis[m]
            u = u_full[:m].copy()
            nu = np.linalg.norm(u)
            if nu == 0:
                raise ValueError(
                    f"In indices_axes_to_basis, axis for index {m} is zero on first {m} coordinates."
                )
            u /= nu
            # Householder transformation: X <- X - 2 u (u^T X).
            X = X - 2.0 * np.outer(u, u @ X)
        V = X  # m×kk
    # V is n×k with orthonormal columns. Return k×n with orthonormal rows.
    basis = V.T
    # Sanity check.
    if not np.allclose(basis @ basis.T, np.eye(k), atol=TOL_STIEFEL, rtol=0.0):
        raise ValueError(
            f"In indices_axes_to_basis, output rows are not orthonormal: {basis}."
        )
    return basis


def domain_stiefel(
    cell: "CellData",
    frame: tuple[np.ndarray, tuple[int, ...], tuple[np.ndarray, ...]],
) -> bool:
    """
    Domain predicate for the CW structure on V_k(R^n).

    A point is represented as a triple (basis, indices, axes) where
        - basis is a k x n matrix with orthonormal rows (the frame),
        - indices is the tuple I = (i1, ..., ir) indexing the normal cell,
        - axes is a tuple of length len(indices) of unit vectors in R^n that
          are the reflection axes used in the characteristic map.
    The cell invariant is "indices".

    We check:
        - shape of basis,
        - equality of the index tuple with cell.invariant[2],
    """
    n, k, invariant_cell = cell.invariant
    basis, invariant, axes = frame
    if basis.shape != (k, n):
        raise ValueError(f"In domain_stiefel, incorrect shape: {basis.shape}.")
    if invariant != invariant_cell:
        return False
    return True


def gluing_map_stiefel(
    cell: "CellData", vect: np.ndarray
) -> tuple[np.ndarray, tuple[int, ...], tuple[np.ndarray, ...]]:
    n, d, cell_indices = cell.invariant
    # Numerical fix: point is assumed to be on the boundary of the ball.
    vect = vect / np.linalg.norm(vect)
    # (1) Take image in Stiefel manifold.
    # Convert to product of balls.
    vect_balls = ball_to_product_balls(vect, [i - 1 for i in cell_indices])
    # Identify axes.
    vect_axes = [disk_to_hemisphere(y) for y in vect_balls]
    # Identify basis (point in Stiefel manifold).
    vect_axes_padded = [np.pad(y, (0, n - len(y)), "constant") for y in vect_axes]
    basis = indices_axes_to_basis(indices=cell_indices, axes=vect_axes_padded, n=n, k=d)
    # (2) Compute the decomposition.
    _, vect_indices, vect_axes = basis_to_frame(basis)
    # Check that the invariant decreased.
    if not dimension_cell_stiefel(vect_indices) < dimension_cell_stiefel(cell_indices):
        raise ValueError(
            f"In gluing_map_stiefel, invariant did not decrease: {cell_indices} -> {vect_indices}."
        )
    return basis, vect_indices, vect_axes


def inverse_characteristic_map_stiefel(
    frame: tuple[np.ndarray, tuple[int, ...], tuple[np.ndarray, ...]],
) -> np.ndarray:
    basis, indices, axes = frame
    points_in_balls = [hemisphere_to_disk(y[:ind]) for ind, y in zip(indices, axes)]
    # Sanity check: axes must be unit and with positive last coordinate.
    for ind, ax in zip(indices, axes):
        ax_reduced = ax[:ind]
        norm = np.linalg.norm(ax_reduced)
        if abs(norm - 1) > TOL_STIEFEL:
            raise ValueError(
                f"In inverse_characteristic_map_stiefel, non-unit axis: {ax_reduced}, {norm}."
            )
        if ax_reduced[-1] < 0:
            raise ValueError(
                f"In inverse_characteristic_map_stiefel, negative last coordinate: {ax_reduced}."
            )
    # Get point in cell.
    point = product_balls_to_ball(points_in_balls)
    return point
