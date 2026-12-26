# Architecture documentation

The user wants `docs/architecture.md` maintained as a living, versioned architecture
log. Read it before changing the model or experimental architecture.

- When prediction, features, the objective, measurement handling, acquired-label
  adaptation, or validation topology changes, update the architecture log in the
  same task. Diagrams and equations must describe the actual code.
- For material architecture changes, add a dated snapshot and update the current
  pointer. Preserve older snapshots and distinguish proposed, implemented,
  evaluated, and selected/exported architectures.
- Identify observed inputs, quantities learned offline, quantities updated online,
  fixed assumptions, and missing information. Separate measured weaknesses from
  hypotheses about their cause.
- Link relevant code and evidence. Selection scores are not held-out performance;
  passing tests are not evidence of generalization.
- Small documentation corrections do not require a new architecture version.
  Do not rerun expensive experiments solely to update the documentation.
