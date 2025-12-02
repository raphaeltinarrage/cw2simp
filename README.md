# cw2simp

Prototype implementation for the preprint 
*Simplicial approximation to CW complexes with spherical Delaunay triangulations*.

---

## Repository layout

- `src/` Core code
- `scripts/` Runnable scripts to triangulate spaces
- `tests/` Test suite
- `data/` Computed simplicial complexes, as text files
- `figures/` Generated plots
- `demos/` Jupyter notebooks
  - [`demos/demo_triangulations.ipynb`](demos/demo_triangulations.ipynb) Triangulation of manifolds (includes real and complex projective spaces, Grassmannians, Stiefel manifolds, and orthogonal groups)
  - [`demos/demo_haldane.ipynb`](demos/demo_haldane.ipynb) Computation of characteristic classes of complex bundles
  - [`demos/demo_hopfion.ipynb`](demos/demo_hopfion.ipynb) Detection of a non-trivial map $S^3\to S^2$ in physical data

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

<a href="figures/readme_cw_continuous.png">
  <img src="figures/readme_cw_continuous.png" alt="CW structure" width="600" />
</a>

<a href="figures/readme_cw_simplicial.png">
  <img src="figures/readme_cw_simplicial.png" alt="Triangulation of the CW structure" width="600" />
</a>

### Delaunay refinements

Classical simplicial approximation relies on repeated **barycentric subdivision**, which quickly explodes the number of simplices. 
Instead, we work with spherical Delaunay complexes and **refine** them using Steiner points (e.g., circumcenters, centroids), 
aiming for good geometric quality while controlling vertex growth.

<a href="figures/readme_refinements.png">
  <img src="figures/readme_refinements.png" alt="Refinements of Delaunay complexes" width="600" />
</a>

### Simplicial mapping cones

Attaching a cell can be modeled by a mapping cone. 
Standard simplicial cones are typically built on top of barycentric subdivisions; 
here we instead use a cone construction based on **staircase triangulations**, yielding smaller complexes.

<a href="figures/readme_cones.png">
  <img src="figures/readme_cones.png" alt="Simplicial mapping cones" width="600" />
</a>

### Simplicial approximation

Rather than enforcing the classical star condition (which often forces heavy subdivision), 
we cast simplicial approximation as a **list homomorphism problem**. 
First, a geometric step computes, for each simplex, a list of admissible target simplices, via **equiconnecting maps** or **local motion planners**.
Then a combinatorial solver selects vertex images consistent on all faces.

<a href="figures/readme_approximation.png">
  <img src="figures/readme_approximation.png" alt="Simplicial approximation as a CSP" width="600" />
</a>
