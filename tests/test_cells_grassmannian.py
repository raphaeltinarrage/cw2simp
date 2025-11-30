"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/tests/test_cells.py

------------------------------------------------------------------------------------------------------------------------

This script illustrates some of the functions in the module "cells", more specifically for the Grassmannian.

------------------------------------------------------------------------------------------------------------------------

Bookmarks:
    Grassmannian

------------------------------------------------------------------------------------------------------------------------
"""

import numpy as np

from cells import (
    sample_stiefel,
    compute_oref,
    get_schubert_symbol,
    inverse_characteristic_map_grassmannian_from_parameters,
    characteristic_map_grassmannian_from_parameters,
    generate_schubert_symbols,
)


# %% --- Grassmannian ---
"""
Characteristic map and its inverse
mat:
 [[-0.27741035  0.34288416  0.23001231 -0.60411633  0.61778417  0.07716518]
 [-0.40187249 -0.32648225  0.44708319 -0.20163859 -0.43185386  0.55214906]
 [ 0.02768551 -0.82939142 -0.10055777  0.04199756  0.54470925  0.05253161]
 [-0.05792841 -0.04198698  0.78654558  0.34662333  0.10522725 -0.49498176]]
oref:
 [[-0.35336159 -0.23922225  0.90438283  0.          0.          0.        ]
 [ 0.17344513 -0.87399764 -0.16341623  0.42348559  0.          0.        ]
 [-0.07925056 -0.19205411 -0.08176595 -0.39545878  0.8909328   0.        ]
 [-0.28522257 -0.23628223 -0.17394256 -0.43794804 -0.28666135  0.7473885 ]]
schubert_symbol:
 (2, 3, 4, 5)
vect:
 [-0.14563326 -0.09859225  0.07891358 -0.49321367 -0.02268819 -0.18712664
 -0.1265529  -0.27025656]
inverse:
 [[-0.35336159 -0.23922225  0.90438283  0.          0.          0.        ]
 [ 0.17344513 -0.87399764 -0.16341623  0.42348559  0.          0.        ]
 [-0.07925056 -0.19205411 -0.08176595 -0.39545878  0.8909328   0.        ]
 [-0.28522257 -0.23628223 -0.17394256 -0.43794804 -0.28666135  0.7473885 ]]
correct inverse? True

Gluing map on the boundary
mat:
 [[ 1.00000000e+00  1.00000000e-07  0.00000000e+00  0.00000000e+00]
 [ 7.36904250e-01  1.99644735e-01 -4.29833044e-01  4.82034916e-01]
 [ 1.41637653e-01 -9.50236892e-01 -2.70042106e-01 -6.37642942e-02]]
oref:
 [[ 1.00000000e+00  1.00000000e-07  0.00000000e+00  0.00000000e+00]
 [-9.42719638e-08  9.42719638e-01  3.33586097e-01  0.00000000e+00]
 [-2.33339201e-08  2.33339201e-01 -6.59420309e-01  7.14645138e-01]]
schubert_symbol:
 (1, 2, 3)
norm of vect:
 0.9999999000000048

Schubert symbols
Symbols: [(0,), (1,), (2,), (3,)]
Symbols: [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
Symbols: [(0, 1), (0, 2), (0, 3), (1, 2), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
"""
print("\n--- Grassmannian ---")


# Check that composing inverse_characteristic_map_grassmannian_from_parameters with
# characteristic_map_grassmannian_from_parameters yields the same vector.
print("\nCharacteristic map and its inverse")
d, n = 4, 6
mat = sample_stiefel(d, n)
print("mat:\n", mat)
oref = compute_oref(mat)
print("oref:\n", oref)
schubert_symbol = get_schubert_symbol(oref)
print("schubert_symbol:\n", schubert_symbol)
vect = inverse_characteristic_map_grassmannian_from_parameters(
    oref=oref, schubert_symbol=schubert_symbol
)
print("vect:\n", vect)
inverse = characteristic_map_grassmannian_from_parameters(
    vect=vect, schubert_symbol=schubert_symbol, ambient_dim=n, boundary=False
)
print("inverse:\n", inverse)
print("correct inverse?", np.allclose(oref, inverse))


# Check that a boundary oref is sent to the boundary of the ball.
print("\nGluing map on the boundary")
d, n = 3, 4
mat = sample_stiefel(d, n)
mat[0] *= 0
mat[0, 0], mat[0, 1] = 1, 0.0000001
print("mat:\n", mat)
oref = compute_oref(mat)
print("oref:\n", oref)
schubert_symbol = get_schubert_symbol(oref)
print("schubert_symbol:\n", schubert_symbol)
vect = inverse_characteristic_map_grassmannian_from_parameters(
    oref=oref, schubert_symbol=schubert_symbol
)
print("norm of vect:\n", np.linalg.norm(vect))


# Get Schubert symbols
print("\nSchubert symbols")
d, n = 1, 4
print("Symbols:", generate_schubert_symbols(d, n))
d, n = 2, 4
print("Symbols:", generate_schubert_symbols(d, n))
d, n = 2, 5
print("Symbols:", generate_schubert_symbols(d, n))
