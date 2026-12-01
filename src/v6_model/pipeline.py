"""Independent-window EMG models with participant-disjoint validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

EMG = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]


def read_table(path):
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_manifest(path, training):
    path = Path(path).resolve()
    df = pd.read_csv(path, dtype={"ID": str, "group": str, "gesture": str})
    required = {"ID", "path"} | ({"group", "gesture"} if training else set())
    if not required.issubset(df.columns):
        raise ValueError(f"Manifest requires {sorted(required)}")
    if df.empty or df[list(required)].isna().any().any() or df.ID.duplicated().any():
        raise ValueError("Manifest must be nonempty with unique IDs and no missing required values")
    df["path"] = df.path.map(lambda p: str((path.parent / p).resolve()))
    return df


def window(row):
    df = read_table(row.path)
    start = getattr(row, "start", 0)
    stop = getattr(row, "stop", len(df))
    start = 0 if pd.isna(start) else int(start)
    stop = len(df) if pd.isna(stop) else int(stop)
    if not 0 <= start < stop <= len(df):
        raise ValueError(f"Invalid sample bounds for {row.ID}: {start}:{stop}")
    df = df.iloc[start:stop]
    if len(df) < 16 or not set(EMG).issubset(df.columns):
        raise ValueError(f"{row.ID}: need >=16 samples and channels {EMG}")
    return df


def describe(x, fs, prefix, out):
    """Time and spectral features from centered channels; no cross-window state."""
    eps = 1e-12
    rms = np.sqrt(np.mean(x*x, axis=0))
    stats = {
        "log_rms": np.log(rms + eps),
        "mav": np.mean(np.abs(x), axis=0),
        "waveform_length": np.mean(np.abs(np.diff(x, axis=0)), axis=0),
        "q95_abs": np.quantile(np.abs(x), .95, axis=0),
        "crest": np.max(np.abs(x), axis=0) / (rms + eps),
        "zero_cross": np.mean(x[1:] * x[:-1] < 0, axis=0),
    }
    f, psd = signal.welch(x, fs=fs, nperseg=min(len(x), 128), axis=0)
    total = psd.sum(axis=0) + eps
    stats["mean_freq"] = (f[:, None] * psd).sum(axis=0) / total
    prob = psd / total
    stats["spectral_entropy"] = -(prob * np.log(prob + eps)).sum(axis=0)
    for lo, hi in [(0, 10), (10, 20), (20, 45), (45, 55), (55, 90), (90, 120)]:
        mask = (f >= lo) & (f < min(hi, fs / 2 + eps))
        stats[f"power_{lo}_{hi}"] = psd[mask].sum(axis=0) / total
    for name, values in stats.items():
        for i, val in enumerate(values):
            out[f"{prefix}_{name}_{i}"] = float(val)
    for i in range(x.shape[1]):
        for j in range(i):
            den = np.linalg.norm(x[:, i]) * np.linalg.norm(x[:, j])
            out[f"{prefix}_corr_{j}_{i}"] = float(x[:, i] @ x[:, j] / (den + eps))


def features(df, fs, modality):
    out = {}
    cols = EMG if modality == "emg" else IMU if modality == "imu" else EMG + IMU
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required channels: {sorted(missing)}")
    for kind, channels in [("emg", EMG), ("imu", IMU)]:
        if not set(channels).issubset(cols):
            continue
        raw = df[channels].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        valid = np.isfinite(raw)
        for i, ch in enumerate(channels):
            out[f"{kind}_missing_{ch}"] = float(1 - valid[:, i].mean())
        # Interpolation is confined to this example; all-missing channels become zero.
        x = pd.DataFrame(np.where(valid, raw, np.nan)).interpolate(limit_direction="both").fillna(0).to_numpy(copy=True)
        x -= x.mean(axis=0)
        describe(x, fs, kind + "_raw", out)
        if kind == "emg":
            if fs <= 40:
                raise ValueError("EMG fs must exceed 40 Hz")
            sos = signal.butter(4, [20, min(120, .48 * fs)], fs=fs, btype="bandpass", output="sos")
            # Reset filter for every independent window, identically in fit and predict.
            filtered = signal.sosfilt(sos, x, axis=0)
            for hz in [50, 100]:
                if hz < fs / 2:
                    b, a = signal.iirnotch(hz, 30, fs)
                    filtered = signal.lfilter(b, a, filtered, axis=0)
            scale = np.maximum(np.median(np.abs(filtered), axis=0) / .6745, 1e-6)
            describe(filtered, fs, "emg_filtered", out)
            describe(filtered / scale, fs, "emg_normalized", out)
            # Relative channel activation preserves spatial information without overall gain.
            power = np.mean(filtered ** 2, axis=0)
            for i, p in enumerate(power / (power.sum() + 1e-12)):
                out[f"emg_relative_power_{i}"] = float(p)
        for part, chunk in enumerate(np.array_split(x, 4)):
            for i, val in enumerate(np.sqrt(np.mean(chunk**2, axis=0))):
                out[f"{kind}_quarter_{part}_rms_{i}"] = float(val)
    return out


def extract(manifest, fs, modality):
    rows = []
    for i, row in enumerate(manifest.itertuples(index=False)):
        rows.append(features(window(row), fs, modality))
        if (i + 1) % 100 == 0:
            print(f"Extracted {i + 1}/{len(manifest)} windows", flush=True)
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


def candidates(seed):
    return {
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=.1, class_weight="balanced", max_iter=3000, random_state=seed)),
        "svm": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(C=3, class_weight="balanced", probability=True, random_state=seed)),
        "extra_trees": make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, max_features=.7, class_weight="balanced", n_jobs=-1, random_state=seed)),
        "hist_boost": make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=15, l2_regularization=10, random_state=seed)),
    }


def train(args):
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest, True)
    x = extract(manifest, args.fs, args.modality)
    labels = LabelEncoder().fit(manifest.gesture)
    y = labels.transform(manifest.gesture)
    groups = manifest.group.to_numpy()
    if len(np.unique(groups)) < 2 or len(labels.classes_) < 2:
        raise ValueError("Training requires multiple participants and classes")
    splitter = LeaveOneGroupOut() if args.folds == 0 else StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    splits = list(splitter.split(x, y, groups))
    models, probabilities, report = {}, {}, {}
    for name, estimator in candidates(args.seed).items():
        oof = np.zeros((len(y), len(labels.classes_)))
        fold_models, fold_scores = [], []
        for fold, (tr, va) in enumerate(splits):
            if set(y[tr]) != set(range(len(labels.classes_))):
                raise ValueError(f"Fold {fold} training lacks a class; revise participant split")
            model = clone(estimator).fit(x.iloc[tr], y[tr])
            oof[va] = model.predict_proba(x.iloc[va])
            score = f1_score(y[va], oof[va].argmax(1), labels=np.arange(len(labels.classes_)), average="macro", zero_division=0)
            fold_scores.append(float(score))
            fold_models.append(model)
            print(f"{name} fold={fold} macro_f1={score:.5f}", flush=True)
        pred = oof.argmax(1)
        report[name] = {"macro_f1": float(f1_score(y, pred, average="macro")), "fold_macro_f1": fold_scores,
                        "classification": classification_report(y, pred, target_names=labels.classes_, output_dict=True, zero_division=0),
                        "confusion_matrix": confusion_matrix(y, pred).tolist()}
        models[name], probabilities[name] = fold_models, oof
    # Fixed equal blend avoids fitting ensemble weights to the same validation examples.
    probabilities["ensemble"] = np.mean(list(probabilities.values()), axis=0)
    for name, proba in probabilities.items():
        pred = proba.argmax(1)
        pd.DataFrame(proba, columns=labels.classes_).assign(ID=manifest.ID.to_numpy()).to_csv(dest / f"oof_{name}.csv", index=False)
        per_group = {str(g): float(f1_score(y[groups == g], pred[groups == g], labels=np.arange(len(labels.classes_)), average="macro", zero_division=0)) for g in np.unique(groups)}
        report.setdefault(name, {})["macro_f1"] = float(f1_score(y, pred, average="macro"))
        report[name]["participant_macro_f1"] = per_group
    (dest / "metrics.json").write_text(json.dumps(report, indent=2))
    manifest.to_csv(dest / "training_manifest.csv", index=False)
    x.to_parquet(dest / "features.parquet", index=False)
    joblib.dump({"models": models, "classes": labels.classes_, "columns": list(x.columns), "fs": args.fs, "modality": args.modality}, dest / "models.joblib")
    print(json.dumps({k: v["macro_f1"] for k, v in report.items()}, indent=2))


def predict(args):
    bundle = joblib.load(args.model)
    manifest = load_manifest(args.manifest, False)
    x = extract(manifest, bundle["fs"], bundle["modality"])
    if set(x.columns) != set(bundle["columns"]):
        raise ValueError("Inference feature schema differs from training")
    x = x[bundle["columns"]]
    names = list(bundle["models"]) if args.estimator == "ensemble" else [args.estimator]
    proba = np.mean([np.mean([m.predict_proba(x) for m in bundle["models"][name]], axis=0) for name in names], axis=0)
    submission = pd.DataFrame({"ID": manifest.ID, "gesture": bundle["classes"][proba.argmax(1)]})
    sample = pd.read_csv(args.sample_submission, dtype={"ID": str})
    if list(sample.columns) != ["ID", "gesture"] or sample.ID.isna().any() or sample.ID.duplicated().any() or set(sample.ID) != set(submission.ID):
        raise ValueError("Sample submission must contain ID,gesture and match test IDs exactly")
    submission = sample[["ID"]].merge(submission, on="ID", how="left", validate="one_to_one", sort=False)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    pd.DataFrame(proba, columns=bundle["classes"]).assign(ID=manifest.ID.to_numpy()).to_csv(str(args.output) + ".probabilities.csv", index=False)
    print(f"Saved {len(submission)} predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--manifest", required=True)
    fit.add_argument("--output", default="runs/baseline")
    fit.add_argument("--fs", type=float, default=250)
    fit.add_argument("--modality", choices=["emg", "imu", "both"], default="emg")
    fit.add_argument("--folds", type=int, default=0, help="0 = leave one participant out")
    fit.add_argument("--seed", type=int, default=42)
    fit.set_defaults(func=train)
    infer = sub.add_parser("predict")
    infer.add_argument("--manifest", required=True)
    infer.add_argument("--model", required=True)
    infer.add_argument("--sample-submission", required=True)
    infer.add_argument("--output", default="submission.csv")
    infer.add_argument("--estimator", choices=["ensemble", "logistic", "svm", "extra_trees", "hist_boost"], default="ensemble")
    infer.set_defaults(func=predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
