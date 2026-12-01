# Submission and eligibility audit

Private scores below were read from the final Kaggle submission listing on 2026-12-01. Public scores and private scores are distinct; a higher public score did not reliably predict a higher private result.

| ID | Version / description | Public | Private | Audit note |
|---:|---|---:|---:|---|
| 59063900 | v368, independent argmax + nested robust-IMU blend | 0.74697 | 0.71096 | No quotas/sequence decoder in the recorded method |
| 59063083 | v362, multi-scale KRR with disclosed sensor-only recording normalization | 0.75413 | 0.65438 | Lower private result |
| 58960774 | v314, pairwise IMU specialist | 0.76544 | 0.70270 | Eligible; uses allowed unlabeled per-file sensor statistics |
| 58835077 | v140, wavelet expert + v114 postprocessing | 0.89128 | 0.77194 | Ineligible quota/protocol and boundary/order decoder |
| 58826311 | v114, calibrated pinch specialist + top-five graph | 0.89128 | 0.78288 | Ineligible quota/protocol and boundary/order decoder |
| 58825890 | v112, nested pinch odds calibration | 0.87452 | 0.75705 | Earlier submission in the same postprocessing lineage; treat as ineligible absent a separate organizer audit |
| 58822785 | v95, pinch specialist + boundary messages | 0.87452 | 0.76686 | Boundary/postprocessing lineage; not the eligible baseline |
| 58817441 | v82, sequence prior and protocol alignment | 0.20881 | 0.16639 | Explicitly sequence/protocol based; ineligible |
| 58787720 | bounded channel reliability + within-recording smoothing | 0.86350 | 0.72219 | Do not treat as eligible without auditing exact decoder |
| 58786100 | quota decoding + within-recording neighbor smoothing | 0.83572 | 0.72219 | Ineligible quota decoding |
| 58784659 | calibrated pair specialist with recording quotas | 0.84674 | 0.72560 | Ineligible quota decoding |
| 58771524 | expected macro-F1 assignment under recording quotas | 0.84674 | 0.72219 | Ineligible quota decoding |
| 58771408 | recording class-quota decoder | 0.86063 | 0.71643 | Ineligible quota decoding |
| 58716877 | v6 private-generalization rank blend | 0.67784 | 0.69699 | Sensor-model blend; no known quota decoder |
| 58715707 | v6 private-generalization alignment | 0.63156 | 0.74940 | Highest private score among code-audited eligible submissions |
| 58683968 | v2 covariance reference | 0.71794 | 0.63779 | Sensor-only reference method |
| 58666621 | independent-window GPU ensemble v1 | 0.56552 | 0.57435 | Low result, independent-window approach |

The v6 alignment replay record contains a 348-row output and exact replay under reversed input action order. Its source excludes `train_23` and emits independent argmax predictions; it uses only the authorized file's unlabeled sensor statistics. The public/private gap warns that neither local CV nor public LB should be mistaken for private performance.

The v114 local candidate record says “UNSENT candidate,” while Kaggle records a v114 submission. The Kaggle API does not expose a checksum of the uploaded file. Thus the method lineage and official score are verified, but a byte-for-byte mapping from the archived local candidate to the uploaded file is not.
