# cw2simp

Prototype implementation for the preprint 
*Simplicial approximation to CW complexes with spherical Delaunay triangulations*.

---

## Repository layout

- `src/` core code
- `scripts/` runnable scripts to triangulate spaces. Currently, includes real and complex projective spaces, Grassmannians, Stiefel manifolds, and orthogonal groups.
- `demos/` Jupyter notebooks
- `tests/` Test suite
- `data/`, `figures/` Example outputs and generated plots

---

## Install

This project is set up as a Python package with Poetry (`pyproject.toml` + `poetry.lock`). 

```bash
git clone https://github.com/raphaeltinarrage/cw2simp.git
cd cw2simp

# Option A: Poetry
poetry install

# Option B: editable install (uses pyproject)
pip install -e .
```

---

## Main ideas

### CW structures

We start from a space given as a CW complex: cells with explicit **gluing maps**. 
The pipeline replaces each cell by a **triangulated ball** and turns gluing maps into simplicial maps, 
producing a finite simplicial complex that is homotopy equivalent to the original CW complex.

[![CW structure](figures/readme_cw_continuous.png)](figures/readme_cw_continuous.png)

[![Triangulation of the CW structure](figures/readme_cw_simplicial.png)](figures/readme_cw_simplicial.png)

### Delaunay refinements

Classical simplicial approximation relies on repeated **barycentric subdivision**, which quickly explodes the number of simplices. 
Instead, we work with spherical Delaunay complexes and **refine** them using Steiner points (e.g., circumcenters, centroids), 
aiming for good geometric quality while controlling vertex growth.

[![Refinements of Delaunay complexes](figures/readme_refinements.png)](figures/readme_refinements.png)

### Simplicial mapping cones

Attaching a cell can be modeled by a mapping cone. 
Standard simplicial cones are typically built on top of barycentric subdivisions; 
here we instead use a cone construction based on **staircase triangulations**, yielding smaller complexes.

[![Simplicial mapping cones](figures/readme_cones.png)](figures/readme_cones.png)

### Simplicial approximation

Rather than enforcing the classical star condition (which often forces heavy subdivision), 
we cast simplicial approximation as a **list homomorphism problem**. 
First, a geometric step computes, for each simplex, a list of admissible target simplices, via **equiconnecting maps** or **local motion planners**.
Then a combinatorial solver selects vertex images consistent on all faces.

[![Simplicial approximation as a CSP](figures/readme_approximation.png)](figures/readme_approximation.png)

