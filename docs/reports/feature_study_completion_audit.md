# Completion audit — subject/item feature research objective

2026-09-22. Completion means the requested experiments and conditional decisions
are finished and verified, not that they produced a winning competition model.

| Requirement | Authoritative evidence inspected | Outcome |
|---|---|---|
| Compare no subject function, config/time, and full subject function | Stage A five complete nested selection records; 15-arm grids; restored historical-source/data audit | Complete |
| Keep other settings fixed and select inside validation | Stage A candidate grid, fixed anchor settings, outer-label mutation tests, saved selection/configuration matching | Complete |
| Compare zero, partial, and full item strength | Stage A scales 0/.25/.5/.75/1; centered post-fit implementation and zero/full-scale tests; acquired-label API checks | Complete |
| Separate ranking quality from confidence/scale | Saved AUC, flat-item gain, per-budget loss and matched scale comparisons; Stage A interpretation | Complete |
| Test finer subject and item groups using refitted ablations | Exact 15-way partition, equivalent anchor fit, 15 independent removals; 88 verified outer fixed fits including controls/additions | Complete |
| Try difficulty-specific features grounded in residuals | Three declared visual/action/language additions, individually and jointly fitted; per-domain matched loss and ranking reports | Complete; gains small/mixed, action counts mostly harmful |
| Examine systematic subject-by-task errors | Stage A training-side residual tables; Stage B shared-visible-item pairing and split-half contrasts recomputed from data | Complete |
| Test a small interaction if residual evidence supports it | Five predeclared support gates; all closed. 63-coefficient implementation and open-gate branch tested synthetically | Conditional branch correctly skipped on real data; no claim of empirical interaction performance |
| Preserve nested selection and full outcome methodology | Outer-label isolation tests; native fractional outcomes and repeated-response Brier inherited and checked; final export audit | Complete |
| Verify current model/API and preserve earlier work | 74 tests; 96 Stage A and 96 Stage B real API checks; final hashes/coefficient matches; V2/Stage A source and artifacts unchanged | Complete |
| Keep architecture as a versioned log | V4 diagrams/equation/variables/status; historical V0–V3 preserved; report links checked | Complete |

Evidence:

- [Stage A verification](../../artifacts/results/feature-trust-a/verification.json):
  five selection contexts, 18 outer arms, 420 curves per arm, maximum reconstructed
  Brier error 5.28e-16, 96 API comparisons with zero discrepancy.
- [Stage B verification](../../artifacts/results/feature-refinement-b/verification.json):
  five selection/gate contexts, 88 fixed refits, 24 outer arms, 420 curves per arm,
  maximum reconstructed Brier error 6.67e-16, 96 API comparisons with zero discrepancy.
- [Stage B results and limitations](feature_refinement_results.md):
  selected ALC 0.186518 versus Stage A 0.186405; no empirical interaction promotion.

No required experiment is still running. Further feature collection, relaxing
the interaction criterion, 2PL, multidimensional IRT, and a competition submission
are separate possible research tasks, not implied by completing this sequence.
