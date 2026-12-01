# Handoff instructions for the next AI agent

## State at handoff

- Competition: Kaggle Aura VR Calibration-Free EMG Challenge.
- Deadline: 2026-12-01 00:00 UTC; passed.
- Private scores are available and final. Do not claim a path to a higher competition LB score or attempt another submission.
- v114 is the account's highest private score at 0.78288 but is ineligible due quota/protocol and boundary/order decoding. v140 ties public at 0.89128 but drops to 0.77194 private and is also ineligible.
- Highest private score among code-audited eligible submissions is v6 alignment, 0.74940. v314 remains the highest eligible public score (0.76544 public / 0.70270 private).
- The core eligible v6 source is in `src/v6_model/`. Public reference source only is in `src/public_reference/`. No competition data or fitted artifacts are present.

## Non-negotiable rules

1. Do not read, infer, reconstruct, or use hidden test labels or annotations.
2. Do not train on `train_23`; the host identified overlap with `test_3`.
3. Do not use expected class counts, per-recording quotas, protocol proportions, sample order, action IDs, recording identity, or annotation fields as predictive inputs or decoders.
4. Do not manually edit predictions.
5. Never add competition data, labels, predictions, feature caches, model weights, or credentials to a public repo. Keep all data access in the authorized Kaggle environment/local authorized data path.
6. Per-file sensor-only unsupervised statistics were clarified as permitted for the Kaggle batch protocol when disclosed. They do not establish strict one-window streaming compatibility.

## Suggested offline follow-up

- Re-audit the v6 alignment pipeline and its archived assumptions. Confirm that each feature fit is fold-local, `train_23` is excluded, and the final inference uses only unlabeled sensors and independent per-action argmax.
- Compare v6 alignment against v314 on identical recording-held-out maps and seeds. Use grouped paired uncertainty, not public/private LB peeking or row-specific test guesses.
- Prioritize reproduction and explanation over more hyperparameter search. The private score gap across entries is large; first test whether validation matches the final scoring partition and whether file-level adaptation was applied consistently.
- If a genuinely new public dataset/model is used in future work, verify its license and disclose it as the competition rules require. Do not claim unverified pretrained weights.
- Write an experiment's protocol and eligibility audit before fitting. Stop if the proposed gain depends on test identities, order, quotas, hidden labels, or raw competition artifacts leaving the authorized environment.

## Important interpretation

The `v114` and `v140` methods are included as technical postmortems only. Do not restore their excluded decoder from a local machine or reproduce their LB score. The safe utilities in `src/historical_components/` are standalone components, not complete competition submissions.
