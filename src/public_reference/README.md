# Aura EMG: corrected batch validation and covariance/CSP ensemble

This version supersedes the earlier validation claims in this notebook. Two audit fixes:
detect contiguous guided runs **before** filtering annotation rows, and fit supervised CSP
filters wholly inside each **outer** cross-validation fold. Globally cross-fitted CSP followed
by a second CV loop is not sufficient to exclude outer-fold label influence.

## Verified result

Submission **58588374**: public macro-F1 **0.76548**, COMPLETE, 348 test actions.
Previous best: 0.75657. Rebuilt from original XLSX in a fresh directory and reproduced the
submitted CSV byte-for-byte (SHA256 `19be5954108686e2502f7f407039302e2181d45dd52d810d372cb9e278f8cc35`).
No official rank is claimed.

## Method

* Contiguous guided-only 1.4 s crops; per-channel mean centering; EMG 256 points in row order,
  IMU 64 points interpolated on time using fresh IMU samples. Full-window batch inference,
  not causal streaming. Approximate frequency axis after row-index resampling is a limitation.
* Three independently sampled training batches (seeds 100,101,102), one crop per training run.
  File-local gain scaling, covariance alignment and rank-Gaussian transforms are recomputed
  independently for each batch. Inference uses all unlabeled actions within each file; no labels
  or fitted parameters from another test file are used.
* Handcrafted EMG/IMU features (627), full-window spatial covariance matrix-log features (370),
  half/third-window covariance (540), OVR-CSP log powers (72).
* SVC C=4 in channel-scaled and temporal-cross-channel views, shrinkage LDA, LightGBM;
  fixed soft-vote weights **3,2,1,1**. No test priors, count matching, ordering, duration
  predictors, optical fields, or manual label edits. IDs are solely output keys/grouping.

## Validation

Seven GroupKFold folds across 28 recording files. Subject metadata beyond files is unavailable;
this is **recording-disjoint**, not independently verified participant-disjoint validation.
All crops of a recording stay on one side. Validation batch = one crop/run, independently
sampled; ALL file statistics use only that held-out batch. CSP uses only training-fold labels.

| model | crop seed777 | crop seed888 |
|---|---:|---:|
| channel SVC + covariance/CSP/multiscale | .70507 | .70987 |
| temporal-normalized SVC | .68341 | .68103 |
| LDA | .59939 | .60979 |
| LightGBM | .63121 | .64939 |
| **submitted B2 blend** | **.70776** | **.70800** |

CSP ablation on seed777: .69510 without vs .70507 with. Multi-scale ablation: .67610 without
vs .70507 with. These ablations support both representations under the corrected protocol.
The second crop seed is a stability check on the same recordings, not an independent cohort.
Coarse blend weights were selected on these CV results, so they are not an untouched test score.

Further six-draw training improved CV to .71697/.71806 but public score fell to .74181
(58590248); preserve B2 rather than claiming every local gain transfers. SVM probability=True
was rejected locally (.68410 vs .70507), as was dropping the multi-scale SVC block.

## Sources and provenance

Original implementation, no copied third-party solution code, no external data/pretrained models.
Scientific/public method references inspected:
* [He & Wu, Euclidean space alignment](https://arxiv.org/abs/1808.05464).
* [pyRiemann](https://github.com/pyRiemann/pyRiemann), BSD-3-Clause: covariance/tangent-space
  classification and transfer learning (method reference, not bundled).
* [Guided dense envelope baseline](https://www.kaggle.com/code/sanjay0614/vr-emg-v21-guided-dense-envelope-blend):
  guided crops and temporal envelopes; ours adds covariance/CSP and batch-matched validation.
* [Multimodal sEMG baseline](https://www.kaggle.com/code/avikdas567/calibration-free-multimodal-semg-gesture-decoding):
  spatial harmonics, GBDT/deep ensemble. Its original 437-action/Euler-angle version is not
  compatible with current v2 inputs; no Euler features are used here.
* [Competition inputs and rules](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg).

Code is Apache-2.0. NumPy/pandas/SciPy/scikit-learn use BSD-family licenses; LightGBM MIT,
openpyxl MIT, pyarrow Apache-2.0, joblib BSD-3-Clause. Install these upstream packages separately.
Competition XLSX, labels, cached windows/features, predictions and fitted weights are NOT in
the public code dataset. The data remain subject to competition-only use and redistribution rules.

## Exact run instructions

1. Accept the competition rules, attach competition `vr-calibration-free-emg-challenge-pieeg`
   and public source-only dataset `arsen123/aura-emg-batch-csp-source`.
2. Run all cells, CPU sufficient; around 5 minutes for cache/features/final fit, plus about
   15 minutes for both validation seeds. Set `RUN_VALIDATION=True` to regenerate validation.
3. The prediction artifact is `/kaggle/working/aura_run/submission.csv`.
4. Local equivalent: `python -m pip install -r requirements.txt`, then
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_solution.py --data /path/to/competition --out ./run --validate`.
   Run from a clean output directory. No network is used by training/inference.

The cell below removes only newly generated intermediary competition-derived files from its
dedicated output folder before notebook outputs are published, retaining submission.csv alone.

## Code version

`55ba023e15e3e17f05bb00e6f65935b1a1e5813fb3d9a3b51dca509800b39d85`

## Explicit release allowlist

- aura_io.py
- prepare_clean.py
- feats3.py
- cov_feats.py
- cov_ms.py
- csp_feats.py
- batch_solution.py
- run_solution.py
- requirements.txt
- LICENSE
- README.md
- manifest.json
- dataset-metadata.json
