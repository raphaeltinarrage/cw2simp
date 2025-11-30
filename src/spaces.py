"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/spaces.py

------------------------------------------------------------------------------------------------------------------------

Predefined triangulations of a selection classical spaces. So far, only the real projective space is implemented (based
on Künhel's triangulation).

------------------------------------------------------------------------------------------------------------------------

To do:
    - Write a proper docstring for "TriangulationProjectiveSpace".
    - Implement triangulation of the spheres S^d; replace the currently used "TriangulationSphere().to_triangulation()".
    - Implement triangulation of the tori (S^1)^d.

------------------------------------------------------------------------------------------------------------------------

Functions:
    sphere_to_proj
    proj_to_sphere

Classes:
    TriangulationProjectiveSpace
        __init__
        domain
        point_location
        _location_sphere_to_proj
        _location_proj_to_sphere
        _location_to_point
        equiconnecting_map

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
from typing import Union

# Third-party library imports.
from gudhi import SimplexTree
import numpy as np

# Local imports.
from triangulations import (
    TriangulationSphere,
    Location,
    PointInSpace,
    LocationSphere,
)
from geometric_predicates import barycentric_to_euclidean_coordinates
from spherical_delaunay import SphericalDelaunay
from homology import get_facets_simplex_tree, gap_homology_groups


def sphere_to_proj(x):
    return np.outer(x, x) / np.linalg.norm(x) ** 2


def proj_to_sphere(proj):
    u, _, _ = np.linalg.svd(proj, full_matrices=False)
    vect = u[:, 0]
    # Correct the sign.
    if vect[-1] < 0:
        vect *= np.sign(vect[-1])
    return vect


class TriangulationProjectiveSpace:
    """Create a triangulation of the real projective space of given dimension, We use Künhel's triangulation."""

    __slots__ = (
        "dimension",
        "st",
        "tr_sphere",
        "vertices_sphere_to_proj",
        "facets_proj_to_sphere",
        "facets",
    )

    dimension: int
    st: SimplexTree
    tr_sphere: TriangulationSphere
    vertices_sphere_to_proj: dict[int, int]
    facets_proj_to_sphere: dict[tuple, list[int]]
    facets: np.ndarray

    def __init__(self, dimension: int, verbose: bool = False):
        if dimension < 1:
            raise ValueError("Dimension must be at least 1.")

        # Define a sphere triangulation.
        sd = SphericalDelaunay(
            input_data="standard_simplex", dim_sphere=dimension, verbose=verbose
        )
        # Convert to simplex tree.
        st_sphere = SimplexTree()
        for splx in sd.hull.simplices:
            st_sphere.insert(splx)
        #
        simplices = [tuple(splx) for splx, _ in st_sphere.get_filtration()]
        simplex_to_label = {splx: i for i, splx in enumerate(simplices)}
        # Define equivalence relation.
        vertices = set(range(dimension + 2))
        vertices_sphere_to_proj = dict()
        for splx in simplices:
            complement = tuple(sorted(vertices - set(splx)))
            if simplex_to_label[splx] < simplex_to_label[complement]:
                rep = splx
            else:
                rep = complement
            vertices_sphere_to_proj[simplex_to_label[splx]] = simplex_to_label[rep]
        #
        simplices_coordinates = []
        for splx in simplices:
            splx = np.array(splx)
            vtx = np.mean(sd.hull.points[splx], axis=0)
            vtx /= np.linalg.norm(vtx)
            simplices_coordinates.append(vtx)
        simplices_coordinates = np.array(simplices_coordinates)
        # Create a new sphere triangulation.
        sd_sub = SphericalDelaunay(input_data=simplices_coordinates)
        tr_sub = TriangulationSphere(input_data=sd_sub, verbose=verbose)
        # Define quotient complex.
        st_quotient = SimplexTree()
        facets_proj_to_sphere = dict()
        for idx, facet in enumerate(sd_sub.hull.simplices):
            facet_quotient = [vertices_sphere_to_proj[v] for v in facet]
            st_quotient.insert(facet_quotient)
            # Fill the dict.
            facet_quotient = tuple(sorted(facet_quotient))
            if facet_quotient not in facets_proj_to_sphere:
                facets_proj_to_sphere[facet_quotient] = [idx]
            else:
                facets_proj_to_sphere[facet_quotient].append(idx)
        # Sanity check: facets_proj_to_sphere must be one-to-two,
        if not all(len(it) == 2 for it in facets_proj_to_sphere.values()):
            raise ValueError("In TriangulationProjectiveSpace, inconsistent mapping.")

        # Sanity check: homology groups.
        if verbose:
            gap_homology_groups(get_facets_simplex_tree(st_quotient), verbose=True)

        # Add attributes.
        self.st = st_quotient
        self.tr_sphere = tr_sub
        self.vertices_sphere_to_proj = vertices_sphere_to_proj
        self.facets_proj_to_sphere = facets_proj_to_sphere
        self.facets = np.array(
            [list(facet) for facet in facets_proj_to_sphere], dtype=int
        )

    def domain(self, proj: np.ndarray):
        if not np.shape(proj) == (self.dimension + 1, self.dimension + 1):
            raise ValueError(
                f"In TriangulationProjectiveSpace.domain, point not in the domain: {proj}."
            )
        return True

    def point_location(self, proj: np.ndarray):
        # Implement the gluing map for the projective space
        x = proj_to_sphere(proj)
        loc_sphere = self.tr_sphere.point_location(x)
        splx_sphere = self.tr_sphere.facets[loc_sphere.facet_idx]
        splx_quotient = [self.vertices_sphere_to_proj[v] for v in splx_sphere]
        loc = Location(
            simplex=splx_quotient,
            bary_coords=loc_sphere.bary_coords,
        )
        return loc

    def _location_sphere_to_proj(
        self, loc: Union[Location, LocationSphere]
    ) -> Location:
        """We use the fact that the simplicial projection map is locally injective."""
        if isinstance(loc, LocationSphere):
            loc = loc.to_location(self.tr_sphere)
        simplex_proj = [self.vertices_sphere_to_proj[v] for v in loc.simplex]
        loc_proj = Location(simplex=simplex_proj, bary_coords=loc.bary_coords)
        return loc_proj

    def _location_proj_to_sphere(
        self, loc: Location, return_both=False
    ) -> Union[Location, tuple[Location, Location]]:
        # Find a facet containing the simplex.
        simplex = loc.simplex
        bary_coords = loc.bary_coords
        bary_coords_dict = {v: b for v, b in zip(simplex, bary_coords)}
        codimension = self.st.dimension() - (len(simplex) - 1)
        if codimension == 0:
            facet = tuple(sorted(simplex))
        else:
            facet, _ = self.st.get_cofaces(simplex, codimension)[0]
            facet = tuple(sorted(facet))
        # Find a corresponding sphere facet.
        if not return_both:
            # Choose a facet index (out of two).
            facet_sphere_idx = self.facets_proj_to_sphere[facet][0]
            facet_sphere = self.tr_sphere.facets[facet_sphere_idx]
            # Adapt barycentrics.
            bary_coords_facet = np.array(
                [
                    bary_coords_dict.get(self.vertices_sphere_to_proj[v], 0.0)
                    for v in facet_sphere
                ]
            )
            # Create location.
            loc_sphere = Location(simplex=facet_sphere, bary_coords=bary_coords_facet)
            return loc_sphere
        else:
            locs = []
            for i in range(2):
                # Select the ith facet preimage.
                facet_sphere_idx = self.facets_proj_to_sphere[facet][i]
                facet_sphere = self.tr_sphere.facets[facet_sphere_idx]
                # Adapt barycentrics.
                bary_coords_facet = np.array(
                    [
                        bary_coords_dict.get(self.vertices_sphere_to_proj[v], 0.0)
                        for v in facet_sphere
                    ]
                )
                # Create location.
                loc_sphere = Location(
                    simplex=facet_sphere, bary_coords=bary_coords_facet
                )
                locs.append(loc_sphere)
            return locs

    def _location_to_point(self, loc: Location) -> PointInSpace:
        # Identify location on the sphere.
        loc_sphere = self._location_proj_to_sphere(loc)
        # Identify point on the sphere.
        verts_sphere = self.tr_sphere.vertices[loc_sphere.simplex]
        pt_sphere = barycentric_to_euclidean_coordinates(
            verts_sphere, loc_sphere.bary_coords
        )
        pt_sphere /= np.linalg.norm(pt_sphere)
        # Deduce point on the projective space.
        pt_proj = sphere_to_proj(pt_sphere)
        return pt_proj

    def equiconnecting_map(self, loc1: Location, loc2: Location, t: float) -> Location:

        def sphere_loc_to_point(loc: Location) -> PointInSpace:
            pt = barycentric_to_euclidean_coordinates(
                self.tr_sphere.vertices[loc.simplex], loc.bary_coords
            )
            pt /= np.linalg.norm(pt)
            return pt

        # Get points on the sphere.
        locs1_sphere = self._location_proj_to_sphere(loc1, return_both=True)
        locs2_sphere = self._location_proj_to_sphere(loc2, return_both=True)
        # Identify the closest lifts
        pt1_1 = sphere_loc_to_point(locs1_sphere[0])
        pt1_2 = sphere_loc_to_point(locs1_sphere[1])
        pt2_1 = sphere_loc_to_point(locs2_sphere[0])
        pt2_2 = sphere_loc_to_point(locs2_sphere[1])
        distances = []
        for pt1 in (pt1_1, pt1_2):
            for pt2 in (pt2_1, pt2_2):
                distances.append(np.linalg.norm(pt1 - pt2))
        distances = np.array(distances).reshape((2, 2))
        idx1, idx2 = np.unravel_index(distances.argmin(), distances.shape)
        loc1_sphere = locs1_sphere[idx1]
        loc2_sphere = locs2_sphere[idx2]
        # Equiconnect on the sphere.
        loc_sphere = self.tr_sphere.equiconnecting_map(loc1_sphere, loc2_sphere, t)
        # Project on the projective space.
        loc = self._location_sphere_to_proj(loc_sphere)
        return loc
