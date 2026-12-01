# Experiments and next-agent notes

## Model families explored

- Raw sensor windows with a GPU CNN/tree ensemble and multiple seed/fold validations.
- Handcrafted time, amplitude, envelope, spectral, IMU, spatial, covariance, and CSP features.
- SVC, kernel ridge, LDA, LightGBM, Extra Trees, CatBoost, and neural encoders.
- Pair specialists for pinch/rest, pinch/open, and point/thumb-up; nested probability calibration and mass-preserving probability injection.
- D4 wavelet packets, mains filtering, robust clipping, spatial rereferencing, activation gates, and targeted-channel features.
- Recording-local normalization, covariance alignment, domain weighting, CORAL-like adaptation, pseudo-labeling/self-training, and test-time unsupervised statistics.
- Public transfer candidates including Riemannian/CSP approaches and external physiology/EMG pretrained encoders.

## What the evidence said

- v6 alignment generalized better privately than the public-score-leading eligible model v314. Its private score was 0.74940 despite a 0.63156 public score.
- v314 achieved 0.76544 public but 0.70270 private.
- v368 scored lower publicly than v314 but slightly higher privately (0.71096). This reinforces that public-LB tuning was unreliable.
- v114 and v140 were the public leaders at 0.89128 but were ineligible. v140's local CV gain was about 0.0018 on each of two maps, did not change public score, and reduced private score by 0.01094 relative to v114.
- Pinch-to-rest remained a major recorded confusion. Specialized branches often improved one map and regressed on the confirmation map; most were rejected by a two-map promotion gate.
- Riemannian and other public feature families did not outperform the incumbent in clean train_23-excluded grouped validation. Public score claims must be checked for data overlap, quota/order decoding, and whether the notebook actually ran the submitted code.
- External pretrained models were not a reliable fix. In particular, the official AuraNet source was an architecture/training recipe, not a downloadable pretrained checkpoint.

## Public references reviewed

These are links to public Kaggle code pages used for method review; their leaderboard claims are not assumed to be eligible or reproducible:

- [Foysal: “4 Data Leaks, Perfect Score”](https://www.kaggle.com/code/foysalemonshanto/aura-emg-4-data-leaks-perfect-score-full-edafix) — uses a train/test overlap shortcut; excluded.
- [Ahmed: “0.805 Aura EMG honest pipeline”](https://www.kaggle.com/code/ahmednourallah/0-805-aura-emg-honest-pipeline-why-your-cv-lies) — the linked cache builder includes every `train_*.parquet`, including the announced overlap recording; score not used as a clean reference.
- [Rishabh: Riemannian + circular CNN guide](https://www.kaggle.com/code/rishabhbafnaiiitd/aura-semg-riemannian-circular-cnn-guide) — useful feature ideas; clean CPU pilots were weak.
- [Rishabh: calibration-free challenge kickstart](https://www.kaggle.com/code/rishabhbafnaiiitd/aura-calibration-free-emg-challenge-kickstart) — reviewed as public baseline code.
- [Sanjay: guided dense-envelope blend](https://www.kaggle.com/code/sanjay0614/vr-emg-v21-guided-dense-envelope-blend) — guided windows and temporal envelope features.

The local environment includes more downloaded public-source snapshots, but they are not all copied here. No competition notebook outputs, data files, or model weights were uploaded.

## Reproduction orientation

The source under `src/v6_model/` is the recorded eligible model family. Its training scripts expect the official data and an OOF baseline manifest generated from that data; neither the manifest nor any derived OOF/test predictions are included. `src/public_reference/` is source-only code with its Apache-2.0 license. A future agent should first inspect the CLI arguments and fold/data contracts in the source files, then create all caches locally from authorized data while excluding `train_23`.

The v114/v140 component file names are in `src/historical_components/`. They reproduce only the data-free D4 feature mapping and pair-mass probability transform; they do not produce the historical leaderboard scores.
