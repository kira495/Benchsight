# External source revisions

This file records the external inputs used during development. It contains no
credentials or gated data.

## Competition rules

- Official page: <https://aimslab.stanford.edu/competition/>
- Last checked: 2026-09-21
- Final codebase and report deadline shown: 2026-10-30 23:59 AoE
- Live interface: streaming Boolean acquisition and label budgets
  `0/1/3/7/15/31`

## Official PAIEC baselines

- Repository: <https://github.com/aims-foundations/paiec_baseline>
- Local ignored checkout: `vendor/paiec_baseline/`
- Revision: `82d330ddcdb16016a3ae9e048db7e588ba2c6a39`
- Commit date: 2026-09-15
- Commit subject: `Add empirical mean baseline with BLE acquisition`

## Measurement DB

- Repository: <https://huggingface.co/datasets/aims-foundations/measurement-db>
- Local ignored snapshot: `data/measurement-db/`
- Recorded local revision: `2338e6afea4dd6336e42b7b7bf3f7858398f4e15`
- Local snapshot date: 2026-09-15
- Local audit result: six collections, 12,549 items, and 571,921 response rows
- Current public revision checked on 2026-09-21:
  `bc8204d811823da849c6686bf124d4ca9f82e4de` (last modified 2026-09-18)
- The public dataset card still reports six collections and 571,921 observations,
  but now describes schema version 3. The local snapshot is therefore content-
  complete by row count but schema-stale. Refreshing the gated checkout requires
  renewing the project-scoped Hugging Face login.

## Starter kit

- Preserved archive: `vendor/starting_kit.zip`
- Extracted copy: `vendor/starting_kit/`
- SHA-256: `a870970a7b9e82385929db37435aac29e3f0ee648cce7df143787b88ac4770f6`
- Status: current streaming-interface kit, downloaded and verified locally.
- Current Codabench kit metadata checked on 2026-09-21: dataset ID `981981`,
  created 2026-09-16, filename `starting_kit.zip`, size 32,430 bytes, internal
  name `paiec-17828-starting_kit-5f7b7bf-a870970a`.
- Download status: complete.
