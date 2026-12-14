# Bundle Adjustment stopping criterion

- **Status**: Accepted
- **Resolution date**: 2026-12-05

We decided that each BA stage (linear and robust) stops at `ftol = 1e-5` and at most 200 evaluations of the residual function. Until now the SciPy defaults were used: `ftol = 1e-8` and no cap (100 × number of parameters). Both values are parameters of `bundle_adjust` and of `ReconstructionConfig` (`ba_ftol`, `ba_max_nfev`).

## Rationale

On real video BA took about 30–35 minutes per video (book3: 56,012 evaluations in the robust stage). The diagnosis was done with the real problem dumped to disk right before BA:

| Variant | book2 (59 views, 12,388 points) | book3 (34 views, 4922 points) |
|---|---|---|
| `ftol = 1e-8`, no cap | ~36 min, RMSE 0.342 px | ~32 min, RMSE 0.313 px |
| `ftol = 1e-6`, no cap | 93 s, RMSE 0.342 px | 100 s, RMSE 0.313 px |
| `ftol = 1e-5` | 34 s, RMSE 0.342 px | 8.5 s, RMSE 0.310 px |

- The optimum is reached in about 50–150 evaluations. After that, the inexact TRF steps with `lsmr` keep lowering the cost by ~1e-6 relative per step, so `ftol = 1e-8` is never met.
- In that tail the reconstruction drifts along a **nearly flat valley** of the cost (as in ADR-0013): the RMSE does not change in the fourth digit, but the cameras move by up to ~1° relative to a 3000-evaluation run. The data do not constrain that direction (it is the same drift that #27 addresses), so continuing to iterate does not give a better solution, only another equally good one.
- Other causes were ruled out, testing one variable at a time: fixing the global scale (gauge) changes nothing, `x_scale = 1` makes the result worse and more inner `lsmr` iterations do not help.
- The cap of 200 is a safety net. With `ftol = 1e-5` both stages stop by convergence before reaching it on both videos.

## Consequences

- BA goes from ~35 min to under 40 s per video, with the same RMSE.
- Poses may differ by ~1° from those a much longer optimization would give. It is not an error measurable with the data; true drift is resolved with loop closure (#27), not with more iterations.
- The synthetic BA quality tests (exact fixed point, RMSE at the noise level, gauge) still pass with the new values.
