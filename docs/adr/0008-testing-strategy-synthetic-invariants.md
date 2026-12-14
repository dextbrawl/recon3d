# Testing strategy: parameterized synthetic generators and invariant verification

We decided that tests of vision and reconstruction algorithms in the repository will be based on in-memory synthetic scene generators and on the assertion of rigorous geometric invariants, avoiding dependence on uncontrolled real data or brittle magic values.

1. **In-memory synthetic generator**: A central fixture is built that projects known 3D points into virtual cameras with exact intrinsics and extrinsics. It allows evaluating pure cases (zero noise) and adding, in a parameterized way, Gaussian pixel noise and outliers to stress the RANSAC estimator. Tests run in milliseconds without disk access.
2. **Invariant assertion**: Each component is validated through universal mathematical properties:
   - Orthonormality and unit determinant of rotation matrices ($R^T R = I, \det(R) = +1$).
   - Strict chirality (triangulated points strictly in front of both cameras, $Z > 0$).
   - Epipolar constraint ($\hat{x}_2^T E \hat{x}_1 = 0$) and monotonic decrease of the cost function in Bundle Adjustment.
