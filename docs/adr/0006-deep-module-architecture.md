# Deep module architecture and lane decoupling

We decided to structure the system into 5 deep modules (`ingest`, `sfm`, `filter`, `export`, `eval`), ruling out the creation of preliminary abstractions between lanes (classical vs learned).

Learned feed-forward reconstruction methods (DUSt3R/MASt3R) do not operate through the canonical stages of classical computer vision (features, epipolar geometry, PnP, triangulation); therefore, introducing abstract "reconstructor" hierarchies or common interfaces at the algorithmic step level would constitute a speculative, shallow abstraction (*shallow module*).

Instead, each module exposes a minimal, compact interface:
- `ingest`: Video and calibration $\to$ Sequence of undistorted `Keyframe`s with 2D masks.
- `sfm`: Sequence of `Keyframe`s $\to$ immutable `ReconstructionResult` ($T_{w \to c}$ poses and 3D points).
- `filter`: 3D statistical outlier cleanup (*Statistical Outlier Removal*).
- `export`: Serialization to disk (binary PLY and `metadata.json`).
- `eval`: Metric comparison of poses and point clouds against *Ground Truth* or COLMAP through Sim(3) alignment (Umeyama).
