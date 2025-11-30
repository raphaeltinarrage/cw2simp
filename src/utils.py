"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/utils.py

------------------------------------------------------------------------------------------------------------------------

This module gather miscellaneous functions to either
    (1) help formatting the written outputs of the other modules,
    (2) save simplicial complexes as a text file,
    (3) sample random points,
    (4) implement specific maps between spheres, and
    (5) plot 2D or 3D data.

------------------------------------------------------------------------------------------------------------------------

To do:
    - Merge the functions
        "plot_sample_circle" + "plot_sample_disk" + "plot_triangulated_disk"
        "plot_sample_sphere" + "plot_triangulated_sphere" + "plot_multiple_triangulated_spheres"
        "plot_sample_ball" + "plot_triangulated_ball"

------------------------------------------------------------------------------------------------------------------------

Constants:
    OUTPUT_MAX_LEN

(1) Formatting outputs:
    formatting_output
    formatting_time
    formatting_time_elapsed
    formatting_time_counter

(2) Simplicial complexes:
    save_complex
    open_complex

(3) Sample points:
    random_sample_sphere
    random_sample_ball

(4) Maps between spheres:
    SuspensionMap
    QuotientMapS2

(5) Plotting 2D and 3D:
    plot_sample_circle
    plot_sample_disk
    plot_sample_sphere
    slerp
    plot_triangulated_disk
    plot_triangulated_sphere
    plot_triangulated_ball
    plot_multiple_triangulated_spheres

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports
import time
import math
from typing import Optional, Union
import ast

# Third-party library imports
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import orth
from scipy.interpolate import Rbf
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

# Local imports
from geometric_predicates import get_simplex_aspect_ratio

""" Constants """


# Number of characters to print in console (in formatting_output).
OUTPUT_MAX_LEN = 30


""" (1) Formatting outputs """
# Note: In sys.stdout.write, \r allows to move the cursor at the beginning of the line and \r\033[K will clear the line.


def formatting_output(text: str) -> str:
    # See colors at https://pkg.go.dev/github.com/whitedevops/colors
    padding_space = " " * (OUTPUT_MAX_LEN - len(text))
    text_formatted = "\033[34m" + "| " + text + padding_space + " | " + "\033[0m"
    return text_formatted


def formatting_time(times_in_secs: float) -> str:
    # Round to the nearest millisecond, then split into mm:ss.mmm
    total_ms = int(round(times_in_secs * 1000))
    minutes, rem_ms = divmod(total_ms, 60_000)
    seconds, milliseconds = divmod(rem_ms, 1000)
    return f"{minutes}:{seconds:02d}.{milliseconds:03d}"


def formatting_time_elapsed(start_time: float) -> str:
    elapsed_time_secs = time.time() - start_time
    elapsed_time_print = formatting_time(elapsed_time_secs)
    return elapsed_time_print


def formatting_time_counter(
    start_time: float, nb_total: int, nb_current: int
) -> tuple[str, str]:
    # Format elapsed time.
    elapsed_time_secs = time.time() - start_time
    elapsed_time_print = formatting_time(elapsed_time_secs)
    # Format expected time.
    expected_time_secs = (nb_total - nb_current) / (nb_current + 1) * elapsed_time_secs
    expected_time_print = formatting_time(expected_time_secs)
    return elapsed_time_print, expected_time_print


""" (2) Simplicial complexes """


def save_complex(faces: list[list[int]], name: str) -> None:
    time_str = time.strftime("%Y-%m-%d-%H-%M-%S")
    path = "data/" + name + "_" + time_str + ".txt"
    with open(path, "w") as f:
        f.write(str(faces))


def open_complex(path: str) -> list[list[int]]:
    with open(path, "r", encoding="utf-8") as f:
        data = f.read()
    faces = ast.literal_eval(data)
    return [[int(x) for x in row] for row in faces]


""" (3) Sample points """


def random_sample_sphere(nb_points: int, dim_ambient: int) -> np.ndarray:
    """
    Generate random points uniformly distributed on the surface of the unit sphere.

    Parameters:
        nb_points (int): The number of random points to generate.
        dim_ambient (int): The dimension the ambient space.

    Returns:
        np.ndarray: An array of shape (nb_points, dim_ambient) where each row is a point on the unit sphere.
    """
    points = np.random.normal(loc=0.0, scale=1.0, size=(nb_points, dim_ambient))
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    points = points / norms
    return points


def random_sample_ball(nb_points: int, dim_ambient: int) -> np.ndarray:
    """
    Generate random points uniformly distributed **inside** the unit ball (norm ≤ 1).

    Parameters:
    nb_points (int): Number of random points to generate.
    dim_ambient (int): Dimension of the ambient space.

    Returns:
        np.ndarray, shape (nb_points, dim_ambient): Each row is a point drawn uniformly from the unit ball.
    """
    # 1) Sample random directions (on the unit sphere).
    points = np.random.normal(size=(nb_points, dim_ambient))
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    points /= norms
    # 2) Sample radii with distribution proportional to r^(dim_ambient−1).
    radii = np.random.rand(nb_points, 1) ** (1.0 / dim_ambient)
    return points * radii


""" (4) Maps between spheres """


class SuspensionMap:
    """
    Simple model for an arbitrary degree map from S^n to S^n. The argument "n" is not needed in the function.
    For n=1, it is the complex exponentiation. For higher n, it is the suspension of the previous map.
    Once initialized, the map can be called via SuspensionMap.map.
    """

    def __init__(self, degree: int):
        self.degree = degree

    def map(self, v: np.ndarray) -> np.ndarray:
        v_complex = v[0] + v[1] * 1j
        norm = np.linalg.norm(v_complex)
        v_complex = ((v_complex / norm) ** self.degree) * norm
        v = [np.real(v_complex), np.imag(v_complex)] + [v[i] for i in range(2, len(v))]
        return np.array(v)


class QuotientMapS2:
    """
    Implement the quotient map on S^2, a degree d map. Once initialized, the map can be called via QuotientMapS2.map.
    """

    def __init__(self, degree: int, alpha: float = 0.9, verbose: bool = False):
        """
        Precompute sample points on S^2, their tangent bases,
        and the constant rho based on the minimal geodesic distance.
        """
        self.alpha = alpha
        self.verbose = verbose

        # Sample points on the sphere using a Fibonacci scheme.
        points = []
        phi = math.pi * (math.sqrt(5.0) - 1.0)  # golden angle in radians
        for i in range(degree):
            y = 1 - (i / float(degree - 1)) * 2  # y goes from 1 to -1
            radius = math.sqrt(1 - y * y)  # radius at y
            theta = phi * i  # golden angle increment
            x = math.cos(theta) * radius
            z = math.sin(theta) * radius
            points.append((x, y, z))
        self.points = np.array(points)

        # Build a KD-tree for fast nearest–neighbor queries.
        self.tree = cKDTree(self.points)

        # Compute the minimal distance among sample points (ignoring self-distance)
        dists, _ = self.tree.query(self.points, k=2)
        min_euc = dists[:, 1].min()  # second column: nearest non–self neighbor
        min_geo = 2 * np.arcsin(min_euc / 2)
        self.rho = (min_geo / 2) * alpha
        if self.verbose:
            print("Constant rho:", self.rho)

        # Precompute oriented tangent bases at each sample point.
        self.Bases = []
        for p in self.points:
            # Stack the point with standard basis vectors.
            a = np.vstack([p, [1, 0, 0], [0, 1, 0], [0, 0, 1]])
            q = orth(a.T)  # Orthogonalize the columns
            basis = q[:, 1:]  # drop the first column (aligned with p up to sign)
            # Ensure the frame (p, base[:,0], base[:,1]) is positively oriented.
            if np.linalg.det(np.column_stack((p, basis[:, 0], basis[:, 1]))) < 0:
                basis = basis[:, [1, 0]]
            if np.linalg.det(np.column_stack((p, basis[:, 0], basis[:, 1]))) < 0:
                raise Exception("Determinant should be positive")
            self.Bases.append(basis)
        self.Bases = np.array(self.Bases)  # shape: (n_points, 3, 2)

    @staticmethod
    def disk_to_sphere(point: np.ndarray) -> np.ndarray:
        """
        Map a 2D point (from the disk) onto S^2 using a simple piecewise
        linear homeomorphism.
        """
        norm = float(np.linalg.norm(point))
        if norm == 0:
            return np.array([0, 0, -1])
        # A unified scale: 2*min(norm, 1 - norm) gives 2*norm for norm < 0.5,
        # and 2*(1 - norm) for norm in [0.5, 1].
        scale = 2 * min([norm, 1 - norm])
        xy = (point / norm) * scale
        z = np.sqrt(1 - scale**2)
        # For points inside the inner half–disk we flip the sign of z.
        output = (
            np.array([xy[0], xy[1], -z]) if norm < 0.5 else np.array([xy[0], xy[1], z])
        )
        return output

    def map(self, v: np.ndarray) -> np.ndarray:
        """
        Given a vector v in R^3, find the closest sample point on S^2,
        project v onto its tangent space, scale the projection, and finally
        map the resulting 2D vector to S^2.
        """
        # Find the nearest sample point using the KD-tree.
        d, idx = self.tree.query(v, k=1)
        # Convert the Euclidean distance to a geodesic distance.
        geo_dist = 2 * np.arcsin(d / 2)
        factor = min(geo_dist, self.rho) / self.rho

        # Project v onto the tangent space at the closest sample point.
        diff = v - self.points[idx]
        # Use the precomputed 2D basis (stored as columns).
        proj = self.Bases[idx].T.dot(diff)
        proj_norm = np.linalg.norm(proj)
        if proj_norm:
            proj = proj / proj_norm
        proj *= factor

        # Map the 2D projected vector to a point on the sphere.
        return np.array(self.disk_to_sphere(proj))


""" (5) Plotting 2D and 3D """


def plot_sample_circle(
    points_domain: np.ndarray,
    points_codomain: np.ndarray,
    locations: Optional[Union[list, list[list]]] = None,
    color_values: Optional[list[float | np.floating]] = None,
    title: str = "",
    cmap: str = "viridis",
    offset_plot: float = 0.9,
    plot: bool = True,
):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.95))

    if locations is not None:
        # Define color_values.
        location_tuples = [tuple(loc) for loc in locations]
        unique_locations = sorted(set(location_tuples))
        loc_to_color = {loc: i for i, loc in enumerate(unique_locations)}
        color_values = [loc_to_color[loc] for loc in location_tuples]

        # Plot edges.
        cmap = plt.get_cmap(cmap)
        norm = plt.Normalize(vmin=0, vmax=len(unique_locations) - 1)
        for loc in loc_to_color:
            if len(loc) == 2:
                line_color = cmap(norm(loc_to_color[loc]))
                ax.plot(
                    [
                        offset_plot * points_codomain[loc[0]][0],
                        offset_plot * points_codomain[loc[1]][0],
                    ],
                    [
                        offset_plot * points_codomain[loc[0]][1],
                        offset_plot * points_codomain[loc[1]][1],
                    ],
                    color=line_color,
                )

    if color_values is not None:
        # Plot samples
        sc = ax.scatter(
            points_domain[:, 0],
            points_domain[:, 1],
            c=color_values,
            s=10,
            cmap=cmap,
        )
        # Plot codomain triangulation
        ax.scatter(
            offset_plot * points_codomain[:, 0],
            offset_plot * points_codomain[:, 1],
            color="black",
        )
    else:
        raise ValueError(f"In plot_sample_circle, color_values is {color_values}.")

    # Set title
    title += f" - {len(points_domain)} vertices"
    ax.set_title(title, fontsize=15, pad=2)
    # Adjust layout
    plt.colorbar(sc)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))
    ax.set_axis_off()
    ax.set_aspect("equal")
    if plot:
        plt.show()
    return fig, ax


def plot_sample_disk(
    points_sample: np.ndarray,
    locations: Optional[Union[list, list[list]]] = None,
    color_values: Optional[list[float | np.floating]] = None,
    interpolate: bool = False,
    plot_edges: bool = False,
    points_domain: Optional[np.ndarray] = None,
    simplices: Optional[list[list[int]] | np.ndarray] = None,
    title: str = "",
    cmap: str = "turbo",
    plot: bool = True,
):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.95))

    # If locations is given, compute color_values from it.
    if locations is not None:
        # Define color_values
        location_tuples = [tuple(loc) for loc in locations]
        unique_locations = set(location_tuples)
        loc_to_color = {loc: i for i, loc in enumerate(unique_locations)}
        color_values = [loc_to_color[loc] for loc in location_tuples]

    if color_values is not None:
        if interpolate is False:
            # Simple scatter plot
            sc = ax.scatter(
                points_sample[:, 0],
                points_sample[:, 1],
                c=color_values,
                cmap=cmap,
                s=3,
            )

        else:
            # Interpolate
            rbf_interpolator = Rbf(
                points_sample[:, 0],
                points_sample[:, 1],
                color_values,
                function="linear",
            )
            # Define the number of cells along each direction (for the cell edges).
            nb_grid = 500
            # Create arrays for r and theta cell edges (nb_grid+1 edges for nb_grid cells).
            r_edges = np.linspace(0, 1, nb_grid + 1)
            theta_edges = np.linspace(0, 2 * np.pi, nb_grid + 1)
            # Create a meshgrid of the polar cell edges.
            theta_edges_grid, r_edges_grid = np.meshgrid(theta_edges, r_edges)
            # Convert polar cell edges to Cartesian coordinates.
            x_edges = r_edges_grid * np.cos(theta_edges_grid)
            y_edges = r_edges_grid * np.sin(theta_edges_grid)
            # Compute the cell centers (midpoints) for r and theta.
            r_centers = (r_edges[:-1] + r_edges[1:]) / 2
            theta_centers = (theta_edges[:-1] + theta_edges[1:]) / 2
            theta_centers_grid, r_centers_grid = np.meshgrid(theta_centers, r_centers)
            # Convert cell centers from polar to Cartesian coordinates.
            x_centers = r_centers_grid * np.cos(theta_centers_grid)
            y_centers = r_centers_grid * np.sin(theta_centers_grid)
            # Interpolate values at the cell centers.
            interpolated_values = rbf_interpolator(x_centers, y_centers)
            # Create a normalization object for the interpolated values.
            norm = plt.Normalize(
                vmin=interpolated_values.min(), vmax=interpolated_values.max()
            )
            # Plot using pcolormesh with the explicit cell edge arrays.
            _ = ax.pcolormesh(
                x_edges,
                y_edges,
                interpolated_values,
                cmap=cmap,
                shading="flat",
                # Alternatively, "auto" often works as well.
            )
            # Create a colorbar.
            mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            mappable.set_array(interpolated_values)
            fig.colorbar(
                mappable,
                ax=ax,
                shrink=0.5,
                aspect=10,
                ticks=[interpolated_values.min(), interpolated_values.max()],
            )

    # Plot the edges if given
    if plot_edges:
        # Plot vertices.
        ax.scatter(points_domain[:, 0], points_domain[:, 1], color="black")
        # Extract edges from simplices
        edges = set()
        for simplex in simplices:
            i, j, k = simplex
            for pair in [(i, j), (j, k), (k, i)]:
                edges.add(tuple(sorted(pair)))
        edges = list(edges)
        # Plot all edges
        for i, j in edges:
            ax.plot(
                [points_domain[i, 0], points_domain[j, 0]],
                [points_domain[i, 1], points_domain[j, 1]],
                color="black",
                linewidth=1,
            )

    # Set title
    ax.set_title(title, fontsize=15, pad=2)
    # Adjust layout
    plt.colorbar(sc)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))
    ax.set_axis_off()
    ax.set_aspect("equal")
    if plot:
        plt.show()
    return fig, ax


def plot_sample_sphere(
    points_sample: np.ndarray,
    locations: Optional[Union[list, list[list]]] = None,
    color_values: Optional[list[float | np.floating]] = None,
    interpolate: bool = False,
    plot_edges: bool = False,
    points_domain: Optional[np.ndarray] = None,
    simplices: Optional[list[list[int]] | np.ndarray] = None,
    title: str = "",
    cmap: str = "turbo",
    plot: bool = True,
):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.95), projection="3d", computed_zorder=False)

    # If locations is given, compute color_values from it.
    if locations is not None:
        # Define color_values
        location_tuples = [tuple(loc) for loc in locations]
        unique_locations = set(location_tuples)
        loc_to_color = {loc: i for i, loc in enumerate(unique_locations)}
        color_values = [loc_to_color[loc] for loc in location_tuples]

    if color_values is not None:
        if interpolate is False:
            # Simple scatter plot
            sc = ax.scatter(
                points_sample[:, 0],
                points_sample[:, 1],
                points_sample[:, 2],
                c=color_values,
                cmap=cmap,
                s=20,
            )
            # Add colorbar
            plt.colorbar(sc, shrink=0.5, aspect=10)

        else:
            # Interpolate
            rbf_interpolator = Rbf(
                points_sample[:, 0],
                points_sample[:, 1],
                points_sample[:, 2],
                color_values,
                function="linear",
            )
            # Create a spherical grid for plotting.
            nb_grid = 150
            theta = np.linspace(0, np.pi, nb_grid)
            phi = np.linspace(0, 2 * np.pi, nb_grid)
            theta_grid, phi_grid = np.meshgrid(theta, phi)
            # Convert spherical coordinates (theta, phi) to Cartesian coordinates on the unit sphere.
            x_grid = np.sin(theta_grid) * np.cos(phi_grid)
            y_grid = np.sin(theta_grid) * np.sin(phi_grid)
            z_grid = np.cos(theta_grid)
            # Interpolate values on the grid.
            interpolated_values = rbf_interpolator(x_grid, y_grid, z_grid)
            # Create a normalization object that maps raw data to the [0, 1] range internally.
            norm = plt.Normalize(
                vmin=interpolated_values.min(), vmax=interpolated_values.max()
            )
            _ = ax.plot_surface(
                x_grid,
                y_grid,
                z_grid,
                facecolors=plt.get_cmap(cmap)(norm(interpolated_values)),
                rstride=1,
                cstride=1,
                antialiased=True,
                shade=False,
            )
            # Create a colorbar.
            mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            mappable.set_array(interpolated_values)
            fig.colorbar(
                mappable,
                ax=ax,
                shrink=0.5,
                aspect=10,
                ticks=[interpolated_values.min(), interpolated_values.max()],
            )

        # Plot the edges if given
        if plot_edges:
            # Extract edges from simplices
            edges = set()
            for simplex in simplices:
                i, j, k = simplex
                for pair in [(i, j), (j, k), (k, i)]:
                    edges.add(tuple(sorted(pair)))
            edges = list(edges)
            # Only select edges in front hemisphere
            edges = [
                edge
                for edge in edges
                if points_domain[edge[0]][1] < 0 and points_domain[edge[1]][1] < 0
            ]
            # Plot all curved edges
            for i, j in edges:
                arc = slerp(points_domain[i], points_domain[j], num=50)
                ax.plot(
                    arc[:, 0],
                    arc[:, 1],
                    arc[:, 2],
                    color="black",
                    linewidth=1.2,
                    zorder=5,
                )

        # Set title
        title += f" - {len(points_domain)} vertices"
        ax.set_title(title, fontsize=15, pad=2)
        # Adjust layout
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1))
        if plot:
            plt.show()
        return fig, ax

    else:
        raise ValueError(f"In plot_sample_sphere, color_values is {color_values}.")


def plot_sample_ball(
    points_sample: np.ndarray,
    locations: Optional[list] = None,
    color_values: Optional[list] = None,
    interpolate: bool = False,
    plot_edges: bool = False,
    points_domain: Optional[np.ndarray] = None,  # noqa
    simplices: Optional[list[list[int]] | np.ndarray] = None,  # noqa
    title: str = "",
    cmap: str = "turbo",
    plot: bool = True,
):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.95), projection="3d", computed_zorder=False)

    # If locations is given, compute color_values from it.
    if locations is not None:
        # Define color_values
        location_tuples = [tuple(loc) for loc in locations]
        unique_locations = set(location_tuples)
        loc_to_color = {loc: i for i, loc in enumerate(unique_locations)}
        color_values = [loc_to_color[loc] for loc in location_tuples]

    if color_values is not None:
        if interpolate is False:
            # Simple scatter plot
            sc = ax.scatter(
                points_sample[:, 0],
                points_sample[:, 1],
                points_sample[:, 2],
                c=color_values,
                cmap=cmap,
                s=20,
            )
            # Add colorbar
            plt.colorbar(sc, shrink=0.5, aspect=10)

        else:
            raise ValueError("Not implemented.")

        # Plot the edges if given
        if plot_edges:
            raise ValueError("Not implemented.")

    else:
        raise ValueError(f"In plot_sample_ball, color_values is {color_values}.")

    # Title
    ax.set_title(title, fontsize=15, pad=2)
    # Layout & view box
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    if plot:
        plt.show()
    return fig, ax


def slerp(p0: np.ndarray, p1: np.ndarray, num: int = 100) -> np.ndarray:
    """Spherical linear interpolation (SLERP) between two unit vectors."""
    dot = np.clip(np.dot(p0, p1), -1.0, 1.0)
    omega = np.arccos(dot)
    if np.isclose(omega, 0):
        return np.repeat([p0], num, axis=0)
    sin_omega = np.sin(omega)
    t = np.linspace(0, 1, num)
    arc = (
        np.sin((1 - t) * omega)[:, None] * p0 + np.sin(t * omega)[:, None] * p1
    ) / sin_omega
    return arc


def add_colored_path(ax, pts, nb_bands=1, cols=("black", "red"), lw=3, zorder=10):
    """Draw a polyline with alternating colors in 2D or 3D. The arg pts must be a (N,2) or (N,3) np.array."""
    dim = pts.shape[1]
    # If only one color, directly plot the path.
    if nb_bands <= 1:
        if dim == 2:
            ax.plot(pts[:, 0], pts[:, 1], c=cols[0], lw=lw, zorder=zorder)
        elif dim == 3:
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], c=cols[0], lw=lw, zorder=zorder)
    # Otherwise, alternate colors along the path.
    else:
        segs = np.stack([pts[:-1], pts[1:]], axis=1)  # segments
        labels = np.digitize(range(len(segs)), np.linspace(0, len(segs), nb_bands + 1))
        seg_cols = [
            cols[0] if labels[i] % 2 == 0 else cols[1] for i in range(len(segs))
        ]
        if dim == 2:
            lc = LineCollection(segs, colors=seg_cols, linewidths=lw, zorder=zorder)
            ax.add_collection(lc)
        elif dim == 3:
            lc = Line3DCollection(segs, colors=seg_cols, linewidths=lw, zorder=zorder)
            ax.add_collection3d(lc)


def plot_triangulated_disk(
    tr: "TriangulationBall",
    color_values: Optional[list[float | np.floating]] = None,
    title: str = "",
    plot_vertices: bool = False,
    alpha: float = 0.9,
    cmap: str = "magma",
    plot: bool = True,
):
    """Plots a single 2D simplicial complex with aspect-ratio-based coloring."""
    # Define figure and axis
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.95))
    points = tr.vertices
    simplices = tr.facets
    # Plot vertices
    if plot_vertices:
        ax.scatter(points[:, 0], points[:, 1], c="black", s=10)
    # Normalize color values between 0 and 1. If they are not given, compute aspect ratios of triangles.
    colormap = plt.colormaps[cmap]
    if color_values is None:
        color_values = np.array(
            [get_simplex_aspect_ratio(points[simplex]) for simplex in simplices]
        )
        v_min, v_max = 0, 1
    else:
        v_min, v_max = 0, max(color_values)
    norm_aspect_ratios = (color_values - v_min) / (v_max - v_min)
    face_colors = colormap(norm_aspect_ratios)
    # Plot 2D polygons
    faces = [points[simplex] for simplex in simplices]
    poly_collection = PolyCollection(
        faces,
        facecolors=face_colors,
        alpha=alpha,
        edgecolors="gray",
        linewidths=0.4,
    )
    ax.add_collection(poly_collection)
    # Set title
    title += (
        f" - {len(points)} vertices - mean aspect: {round(np.mean(color_values), 2)}"
    )
    ax.set_title(title, fontsize=15, pad=2)
    # Adjust layout
    ax.set(xlim=(-1, 1), ylim=(-1, 1))
    ax.set_axis_off()
    ax.set_aspect("equal")
    if plot:
        plt.show()
    return fig, ax


def plot_triangulated_sphere(
    input_data: Union["SphericalDelaunay", tuple[np.ndarray, np.ndarray]],
    color_values: Optional[list[float | np.floating]] = None,
    title: str = "",
    plot_vertices: bool = False,
    alpha: float = 0.9,
    cmap: str = "magma",
    plot: bool = True,
    lw_edges: float = 0.2,
):
    """
    Plots a single 3D simplicial complex with aspect-ratio-based coloring.
    input_data can be either a SphericalDelaunay or a tuple (points,simplices) object.
    """
    # Extract data.
    if isinstance(input_data, tuple):
        points, simplices = input_data
    else:
        points, simplices = input_data.hull.points, input_data.hull.simplices
    # Define figure and axis
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.95), projection="3d", computed_zorder=False)
    # Plot vertices
    if plot_vertices:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c="black", s=10)
    # Normalize color values between 0 and 1. If they are not given, compute aspect ratios of triangles.
    colormap = plt.colormaps[cmap]
    if color_values is None:
        color_values = np.array(
            [
                get_simplex_aspect_ratio(points[simplex], spherical=True)
                for simplex in simplices
            ]
        )
        v_min, v_max = 0, 1
    else:
        v_min, v_max = 0, max(color_values)
    norm_aspect_ratios = (color_values - v_min) / (v_max - v_min)
    face_colors = colormap(norm_aspect_ratios)
    # Plot 3D polygons
    faces = [points[simplex] for simplex in simplices]
    poly_collection = Poly3DCollection(
        faces,
        facecolors=face_colors,
        alpha=alpha,
        edgecolors="gray",
        linewidths=lw_edges,
    )
    ax.add_collection3d(poly_collection)
    # Set title
    title += (
        f" - {len(points)} vertices - mean aspect: {round(np.mean(color_values), 2)}"
    )
    ax.set_title(title, fontsize=15, pad=2)
    # Adjust layout
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    if plot:
        plt.show()
    return fig, ax


def plot_triangulated_ball(
    input_data: Union["TriangulationBall", tuple[np.ndarray, np.ndarray]],
    color_values: Optional[list[float | np.floating]] = None,
    title: Union[str, bool] = "",
    plot_vertices: bool = False,
    alpha: float = 0.9,
    cmap: str = "magma",
    plot: bool = True,
    lw_edges: float = 0.01,
    ax: Optional = None,
):
    """Plots a 3D ball triangulation by coloring its boundary triangular facets."""
    # Extract data.
    if isinstance(input_data, tuple):
        points, facets = input_data
    else:
        points, facets = input_data.vertices, input_data.facets
    points = np.asarray(points, dtype=float)
    facets = np.asarray(facets, dtype=int)
    # Figure & axes (fill the canvas with a tiny top margin for the title)
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_axes((0.0, 0.0, 1.0, 0.95), projection="3d", computed_zorder=False)
    else:
        fig = ax.figure
    # Optional vertex scatter
    if plot_vertices:
        ax.scatter(
            points[:, 0], points[:, 1], points[:, 2], c="black", s=10, depthshade=False
        )
    # Colors: either provided per facet, or compute aspect ratios
    colormap = plt.colormaps[cmap]
    if color_values is None:
        color_values = np.array(
            [get_simplex_aspect_ratio(points[idx]) for idx in facets]
        )
        v_min, v_max = 0, 1
    else:
        color_values = np.asarray(color_values, dtype=float)
        v_min, v_max = 0, float(np.max(color_values)) if color_values.size else 1.0
    norm_vals = (color_values - v_min) / (v_max - v_min + 1e-12)
    facets_colors = colormap(norm_vals)
    # Build triangles and draw
    faces_indices = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
    triangles = [points[facet[face]] for facet in facets for face in faces_indices]
    triangles_colors = np.repeat(facets_colors, 4, axis=0)
    poly = Poly3DCollection(
        triangles,
        facecolors=triangles_colors,
        alpha=alpha,
        edgecolors="gray",
        linewidths=lw_edges,
    )
    poly.set_zsort("min")
    # poly.set_edgecolor((0, 0, 0, 0.35))
    poly.set_rasterized(True)
    ax.add_collection3d(poly)
    # Title
    if title != False:
        title += f" - {len(points)} vertices - mean aspect: {round(float(np.mean(color_values)), 2)}"
        ax.set_title(title, fontsize=15, pad=2)
    # Layout & view box
    l = 0.6
    ax.set(xlim=(-l, l), ylim=(-l, l), zlim=(-l, l))
    # ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    if plot:
        plt.show()
    return fig, ax


def plot_multiple_triangulated_spheres(
    sds: list["SphericalDelaunay"],
    titles: list[str],
    offset_plot: float = 0.9,
    cmap: str = "magma",
):
    """Plots five 3D simplicial complexes in a 2-row grid."""
    fig, axes = plt.subplots(
        2, 3, figsize=(18, 9), subplot_kw={"projection": "3d"}
    )  # Slightly wider than tall

    # Flatten the axes array for easy iteration
    axes = axes.flatten()

    # Compute aspect ratios for all datasets (for consistent colormap scaling)
    all_aspect_ratios = []
    for sd in sds:
        points = sd.hull.points
        simplices = sd.hull.simplices
        all_aspect_ratios.extend(
            [
                get_simplex_aspect_ratio(points[simplex], spherical=True)
                for simplex in simplices
            ]
        )

    # Normalize aspect ratios globally
    v_min, v_max = 0, 1
    colormap = plt.colormaps[cmap]

    # Plot the simplicial complexes
    for i, ax in enumerate(axes):
        if i < len(sds):  # Only plot if there are enough simplicial complexes
            sd = sds[i]
            points = sd.hull.points
            simplices = sd.hull.simplices
            aspect_ratios = np.array(
                [
                    get_simplex_aspect_ratio(points[simplex], spherical=True)
                    for simplex in simplices
                ]
            )

            # Normalize aspect ratios for color mapping
            norm_aspect_ratios = (aspect_ratios - v_min) / (v_max - v_min)
            face_colors = colormap(norm_aspect_ratios)

            # Create 3D polygons
            faces = [points[simplex] for simplex in simplices]
            poly_collection = Poly3DCollection(
                faces,
                facecolors=face_colors,
                alpha=offset_plot,
                edgecolors="gray",
                linewidths=0.4,
            )

            ax.add_collection3d(poly_collection)

            # Set limits
            ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))

            # No axis
            ax.set_axis_off()
            ax.set_box_aspect((1, 1, 1))

            # Set smaller title
            ax.set_title(
                titles[i] + f" - mean aspect: {round(np.mean(aspect_ratios), 2)}",
                fontsize=10,
                pad=2,
            )  # Smaller, closer title

        else:
            ax.set_visible(False)  # Hide extra subplot (if any)

    # Adjust layout to maximize plot size & minimize gaps
    plt.subplots_adjust(
        left=0.01, right=0.99, top=0.96, bottom=0.04, wspace=0.05, hspace=0.1
    )  # Minimal gaps
    plt.show()
