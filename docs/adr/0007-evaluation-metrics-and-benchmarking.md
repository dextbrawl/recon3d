# Intrinsic evaluation metrics and comparison with COLMAP via Sim(3)

We decided to establish a canonical set of objective metrics to validate the reconstruction pipeline and allow its direct comparison against COLMAP or synthetic sequences with *ground truth*:

1. **Intrinsic metrics**: Reprojection error is adopted (global RMSE $< 1.5$ pixels and median $< 1.0$ pixel) together with the camera registration rate ($> 85\%$) and the mean length of visibility tracks ($\ge 3$ views per point).
2. **Extrinsic comparison**: Since monocular reconstruction has a global ambiguity in rotation, translation and scale (*gauge freedom*), a 7-DoF Sim(3) similarity alignment using the Umeyama algorithm over the camera optical center positions ($C_i = -R_i^T t_i$) is established as a mandatory prerequisite.
3. **Reference metrics**: After the Sim(3) alignment, trajectory fidelity is evaluated with the Absolute Trajectory Error (ATE) and the geodesic rotation angular error. The geometric consistency of the point cloud is evaluated with the symmetric Chamfer Distance, ensuring fair comparisons regardless of density differences between methods.
