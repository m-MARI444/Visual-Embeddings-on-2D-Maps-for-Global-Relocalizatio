# Experiments and limits

## What the code measures

Each image is compared with references from the same camera by cosine similarity. Each map node takes its highest image score. Greedy suppression removes candidates closer than 2 m to an earlier choice. The paired policies alternate ranks and skip duplicates. Camera scores are never compared directly across the two lists.

For each region the native matcher samples a square extending 2 m from the center along each axis. A refined pose scores laser endpoints against the distance field with a Gaussian width of 0.08 m. Five interior samples per beam must be free. A regional proposal needs a score of at least 0.45 and a margin of 1.5 over the strongest distinct sampled rival.

The global check looks for a distinct free pose scoring at least two thirds of the proposal. Separation above 0.40 m or 12 degrees counts as distinct. A rival, unresolved region or exhausted budget withholds the estimate. The default budget is two million evaluations. A unique result is conditional on this model, grid and search.

## Joint counts

The CSV files contain counts of equivalent outcomes. They omit individual observations, node positions, timestamps and site geometry. Summing the count column reconstructs the denominators. They support aggregate analysis but cannot reconstruct the physical experiments.

- `outcomes.csv` compares all four policies on the same 322 samples at each exclusion radius. A hit means a shortlisted center fell within 2 m of the reference at front exposure. Regional and global agreement require translation within 0.50 m and yaw within 5 degrees of the scan-time trajectory reference. All withheld results remain in the denominator.
- `coverage.csv` separates 331 recorded queries from 483 simulated sites. The recorded audit used front-first retrieval and a 0.5 m exclusion. Only weak or empty regional searches could retry with up to 20 regions. The 324 retrieval hits yielded 218 verified agreements. Two misses also passed after geometric search. Simulated sites used a regional test only. Blank outcomes denote insufficient simulated input.
- `boundary.csv` compares original coverage, removal of a sector of the visual index and removal of the corresponding grid sector as well. Each of 305 selected route queries occurs once. The separate recording supplied 18 targets from a single maneuver. The route baseline used a 0.5 m exclusion and the separate trial used the full index. Both used front-first retrieval with retry.

## Missing coverage

| Set | Baseline agreements | After removing local images | False accepts after also cropping the grid |
|---|---:|---:|---:|
| Route queries | 197/305 | 1/305 | 0/305 |
| Separate recording | 17/18 | 0/18 | 0/18 |

The crops are controlled changes to a shared optimized map. Each route query was assigned to the cut placing it farthest outside, with a minimum 0.5 m margin. One incorrect regional proposal survived the local checks and exhausted the global budget. The other 304 had weak support or competing matches.

Missing images alone caused nearly identical abstention inside the original grid. Real independent outside starts and separately surveyed poses are needed to estimate deployment error. Nearby observations are correlated. Neither camera pitch alone nor general behavior in other buildings can be inferred from this experiment.

## Run the spatial controls

Use `visual_map.evaluation.exclude_nearby` to compute a reference mask for a test frame. Use `crop` to create a reduced grid and matching mask. Pass the mask to `Localizer.locate(valid=...)` on the original and reduced grids. Positions used to construct a split must never initialize the search. Keep failures and timeouts in the results.
