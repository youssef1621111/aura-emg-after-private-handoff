# Aura EMG: after-private-leaderboard research handoff

This repository is an AI-readable handoff of the Aura VR calibration-free EMG competition work. It contains selected source code, a technical audit of the model families and final scores, and explicit rules for any future analysis. It contains no competition workbooks or trained artifacts.

## Competition status

The competition deadline was **2026-12-01 00:00 UTC**. The private leaderboard is now final. The requested 0.97 private score was **not reached**, and no new Kaggle submissions can improve it. An agent can continue reproducible offline analysis or adapt the allowed sensor methods to another dataset/competition; it cannot continue this competition's submission loop.

The Kaggle submission API reported these key results:

| Submission | Public | Private | Audit status |
|---|---:|---:|---|
| v114 `58826311` | 0.89128 | 0.78288 | Ineligible: used class-quota/protocol decoding and boundary/order postprocessing |
| v140 `58835077` | 0.89128 | 0.77194 | Ineligible for the same decoder; wavelet addition did not improve private LB |
| v6 alignment `58715707` | 0.63156 | **0.74940** | Highest private score among the audited rule-compliant submissions |
| v368 `59063900` | 0.74697 | 0.71096 | Eligible independent-argmax submission |
| v314 `58960774` | **0.76544** | 0.70270 | Eligible; public-score incumbent, not the private-score incumbent |
| v362 `59063083` | 0.75413 | 0.65438 | Eligible; lower than v314 on both boards |
| v6 rank blend `58716877` | 0.67784 | 0.69699 | Eligible sensor-model blend |
| v6 covariance reference `58683968` | 0.71794 | 0.63779 | Eligible reference model |
| v1 GPU ensemble `58666621` | 0.56552 | 0.57435 | Eligible independent-window model |

“Highest private score among audited rule-compliant submissions” refers to code review of the listed method; it is not a claim that the complete account submission history has received a formal organizer eligibility ruling. The score snapshot and method caveats are expanded in [`docs/submissions-and-audit.md`](docs/submissions-and-audit.md).

## What the useful eligible models did

### v6 alignment: best audited private result

The v6 alignment pipeline is the strongest eligible starting point after private scores were revealed:

- It uses centered 1.4-second EMG/IMU action windows, sensor-only preprocessing, and recording-held-out folds.
- It combines handcrafted signal descriptors with covariance, multiscale covariance, CSP, and related spatial features.
- It uses recording-level unlabeled sensor statistics for covariance alignment. The host clarified that per-file sensor-only statistics are allowed for the Kaggle batch-scoring protocol when disclosed.
- It excludes `train_23`, does not use class quotas, sample order, recording identity as a predictor, or annotation-derived fields, and emits independent per-action argmax labels.
- The saved verification replay had 348 rows and zero prediction difference when test action order was reversed and restored. The local source bundle is under `src/v6_model/`; the corresponding training/data artifacts are deliberately absent.

The large gap between public 0.63156 and private 0.74940 shows why public score was a poor model-selection target here. v314 had the best eligible public score, but v6 alignment finished higher privately.

### v314: best eligible public result

v314 combined the v281 six-class base probabilities with a raw-orientation IMU pinch/open specialist. The specialist averaged two balanced RBF-SVC heads (`C=10` and `C=30`); it redistributed only the base model's pinch/open probability mass and left other class mass unchanged. The system used recording-held-out validation on two fold maps and no quota or order decoder. Its `0.76544` public / `0.70270` private result makes it a useful comparison model, but not the private winner.

The archived v314 base used recording-level unlabeled sensor statistics. This is documented batch inference, not strict one-window streaming inference.

## The 0.89128 submissions and why they are not a solution to carry forward

v114 combined a six-class all-crop model with a binary pinch/rest RBF-SVC specialist, nested log-odds calibration, sensor-neighbor probability refinement, a top-five boundary graph, and inferred per-recording class quotas. v140 retained that pipeline and added a three-seed, balanced RBF-SVC pinch/rest expert on 2,016 four-level D4 wavelet-packet features with a 35% specialist blend. Both scored 0.89128 public; v140 fell from 0.78288 to 0.77194 private relative to v114.

The quota decoder injected expected test-file class counts from the task protocol. The boundary graph also used cross-action structure. Those final stages violate the competition restrictions on class-count/protocol priors and sequence/order reconstruction. Their executable decoder code and test-derived artifacts are intentionally absent. The reusable, data-free wavelet feature transform and pair-mass blend are in `src/historical_components/` for lawful research use; they do not reproduce the ineligible submissions or their scores.

## What was tried and what failed

The workspace contains extensive local experiments. The concise findings are:

- Pinch-to-rest confusion dominated the remaining errors. Several SVC specialists using raw, filtered, wavelet, targeted-channel, activation, normalization, and spatial-reference features failed the independent confirmation-map gate.
- Riemannian/CSP public methods were reproduced with `train_23` excluded. The standalone branches were substantially weaker than v314/v6; one cannot infer a winning ensemble from a public notebook's quoted score.
- Pretrained EMG/physiology encoders and the official AuraNet architecture were tested. The AuraNet public release contained architecture/training code but no usable pretrained weights; transfer branches did not improve grouped validation.
- Unlabeled domain adaptation, self-training, CORAL-like alignment, recording normalization, probability calibration, wavelets, and model blends were screened. Small gains often reversed on the independent confirmation map or private leaderboard.
- The most serious process error was treating public leaderboard gains and small CV gains as reliable signs of private improvement. v140's small CV gain and unchanged public score coincided with a private regression.
- A second process error was accepting high scores from methods that used task-protocol priors. v114/v140 must be treated as ineligible postmortem examples, not deployable solutions.

See [`docs/experiments-and-next-agent.md`](docs/experiments-and-next-agent.md) for a model-family summary and instructions to the next agent.

## Repository map

- `src/v6_model/`: selected training, feature, validation, and replay source for the best audited eligible private submission family. It excludes trained weights and dataset-derived manifests.
- `src/public_reference/`: source-only copy of the Apache-2.0 public covariance/CSP reference implementation used in the experiments, including its license and source manifest.
- `src/historical_components/`: data-free D4 packet feature and pair-mass blend utilities from the v114/v140 postmortem.
- `docs/`: score audit and AI-agent continuation brief.
- `data/README.md`: local data handling instructions. The actual competition inputs must not be committed.

## Data, privacy, and compliance

Do not add raw competition data, labels, annotations, test predictions, feature caches, fitted weights, credentials, or other competition-derived artifacts. The `.gitignore` blocks common artifact formats, but every future commit still needs a manual review. Only competition v2 data are relevant; exclude `train_23` from all fitting and validation. Never read or reconstruct test labels, use class-count priors, infer labels from IDs/order, or create manual test corrections. Use action/recording identifiers only to align rows and form recording-disjoint validation groups.

The upstream public reference source has its own Apache-2.0 license in `src/public_reference/LICENSE`. No license grant is made for this repository's other original code.

## How a future agent should work

Start with [`AGENT_HANDOFF.md`](AGENT_HANDOFF.md). It states the exact state at handoff, the permitted inputs, the remaining audit questions, and a safe workflow for any offline follow-up. No claim of 0.97 should be made: the private score is final and the contest has closed.
