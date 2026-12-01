"""Nested recording-group experiments and portable v4 estimators."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from v4_features import CLASSES

REST = CLASSES.index('rest')
ACTIVE = np.flatnonzero(np.arange(6) != REST)
SPECS = {
    'features_ridge': ('base', 'ridge', False),
    'covariance_ridge': ('covlog', 'ridge', False),
    'csp_ridge': ('csp', 'ridge', False),
    'csp_catboost': ('csp', 'catboost', False),
    'csp_file_ridge': ('csp', 'ridge', True),
}


def score(y, prediction):
    return f1_score(y, prediction, labels=np.arange(6), average='macro', zero_division=0)


def file_normalize(x, files):
    normalized = np.empty_like(x)
    for key in np.unique(files):
        idx = files == key
        center = np.median(x[idx], axis=0)
        scale = 1.4826 * np.median(np.abs(x[idx] - center), axis=0)
        normalized[idx] = np.clip((x[idx] - center) / np.where(scale > 1e-8, scale, 1), -8, 8)
    return normalized


def fit_csp(cov, y):
    filters = []
    for cls in range(6):
        pos, neg = cov[y == cls].mean(axis=0), cov[y != cls].mean(axis=0)
        _, basis = eigh(pos, pos + neg)
        filters.append(basis[:, [0, 1, -2, -1]])
    return np.concatenate(filters, axis=1)


def make_matrix(data, block, projection=None):
    base, log_cov, cov = data
    if block == 'base':
        return base
    if block == 'covlog':
        return np.column_stack((base, log_cov))
    var = np.einsum('ic,nij,jc->nc', projection, cov, projection)
    return np.column_stack((base, log_cov, np.log(np.maximum(var, 1e-9))))


def squared_distance(x, y):
    distance = -2 * (x @ y.T)
    distance += np.einsum('ij,ij->i', x, x)[:, None]
    distance += np.einsum('ij,ij->i', y, y)[None, :]
    return np.maximum(distance, 0, out=distance) / x.shape[1]


def fit_model(data, y, files, spec, seed, device):
    block, family, batch = spec
    projection = fit_csp(data[2], y) if block == 'csp' else None
    x = make_matrix(data, block, projection)
    if batch:
        x = file_normalize(x, files)
    bundle = dict(spec=spec, csp=projection)
    if family == 'catboost':
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=550, depth=5, learning_rate=.04,
                                   auto_class_weights='Balanced', random_seed=seed,
                                   task_type=device, devices='0' if device == 'GPU' else None,
                                   thread_count=2, verbose=False, allow_writing_files=False)
        model.fit(x, y)
        bundle['catboost'] = model
        return bundle
    scaler = StandardScaler().fit(x)
    x = np.clip(scaler.transform(x), -8, 8)
    distances = squared_distance(x, x)
    label = np.eye(6)[y]
    heads = []
    for gamma in (.5, 1.0):
        gram = np.exp(-gamma * distances)
        for alpha in (.01, .03):
            regularized = gram.copy()
            regularized.flat[::len(x) + 1] += alpha
            heads.append((gamma, cho_solve(cho_factor(regularized, check_finite=False),
                                         label, check_finite=False)))
    bundle.update(scaler=scaler, support=x, heads=heads)
    return bundle


def logits(bundle, data, files):
    block, family, batch = bundle['spec']
    x = make_matrix(data, block, bundle['csp'])
    if batch:
        x = file_normalize(x, files)
    if family == 'catboost':
        return bundle['catboost'].predict(x, prediction_type='RawFormulaVal')
    x = np.clip(bundle['scaler'].transform(x), -8, 8)
    distance = squared_distance(x, bundle['support'])
    return 4 * np.mean([np.exp(-gamma * distance) @ weights
                        for gamma, weights in bundle['heads']], axis=0)


def fit_gate(logits_oof, truth):
    def nll(temperature):
        log_p = logits_oof / temperature
        return np.mean(logsumexp(log_p, axis=1) - log_p[np.arange(len(truth)), truth])

    temperature = float(minimize_scalar(nll, bounds=(.1, 10), method='bounded').x)
    margin = active_margin(logits_oof / temperature)
    gate = LogisticRegression().fit(margin, truth != REST)
    p_active = gate.predict_proba(margin)[:, 1]
    active_label = ACTIVE[logits_oof[:, ACTIVE].argmax(axis=1)]
    thresholds = np.linspace(.30, .70, 9)
    threshold = max(thresholds, key=lambda q: (score(truth, np.where(p_active >= q, active_label, REST)),
                                               -abs(q - .5)))
    return temperature, gate, float(threshold)


def active_margin(z):
    return (logsumexp(z[:, ACTIVE], axis=1) - z[:, REST])[:, None]


def decision(z, calibration=None):
    if calibration is None:
        return softmax(z, axis=1), z.argmax(axis=1)
    temperature, gate, threshold = calibration
    z = z / temperature
    active = gate.predict_proba(active_margin(z))[:, 1]
    p = np.zeros_like(z)
    p[:, ACTIVE] = softmax(z[:, ACTIVE], axis=1) * active[:, None]
    p[:, REST] = 1 - active
    return p, np.where(active >= threshold, ACTIVE[z[:, ACTIVE].argmax(axis=1)], REST)


def take(data, idx):
    return tuple(a[idx] for a in data)


def predict_bundle(bundles, data, files=None, gate=False):
    raw = [logits(model, data, files) for model, _ in bundles]
    probabilities = np.mean([decision(z, c if gate else None)[0]
                             for z, (_, c) in zip(raw, bundles)], axis=0)
    if not gate:
        return probabilities, probabilities.argmax(axis=1)
    threshold = np.mean([c[2] for _, c in bundles])
    predicted = np.where(1 - probabilities[:, REST] >= threshold,
                         ACTIVE[probabilities[:, ACTIVE].argmax(axis=1)], REST)
    return probabilities, predicted


def paired_ci(y, group, ref, pred):
    matrices = []
    for guess in (ref, pred):
        matrices.append(np.stack([confusion_matrix(y[group == key], guess[group == key], labels=range(6))
                                  for key in np.unique(group)]))
    rng = np.random.default_rng(2026)
    indices = rng.integers(len(matrices[0]), size=(2000, len(matrices[0])))
    values = []
    for matrix in matrices:
        cm = matrix[indices].sum(axis=1)
        values.append((2 * np.diagonal(cm, axis1=1, axis2=2) /
                       np.maximum(cm.sum(1) + cm.sum(2), 1)).mean(1))
    return np.quantile(values[1] - values[0], [.025, .975]).tolist()


def measures(y, p, pred, groups, reference):
    cm = confusion_matrix(y, pred, labels=range(6))
    files = {g: score(y[groups == g], pred[groups == g]) for g in np.unique(groups)}
    return dict(macro_f1=score(y, pred), median_recording_f1=float(np.median(list(files.values()))),
                worst_recording_f1=min(files.values()), recording_f1=files, confusion=cm.tolist(),
                class_recall=dict(zip(CLASSES, np.diag(cm) / np.maximum(cm.sum(1), 1))),
                class_precision=dict(zip(CLASSES, np.diag(cm) / np.maximum(cm.sum(0), 1))),
                log_loss=float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean()),
                paired_delta_95=paired_ci(y, groups, reference, pred))


def run(args):
    source, output = Path(args.features), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(source / 'windows.csv')
    cache = np.load(source / 'features.npz')
    data = tuple(cache[key] for key in ('base', 'covlog', 'cov'))
    test = tuple(cache[f'test_{key}'] for key in ('base', 'covlog', 'cov'))
    files, folds, centers = (meta[c].to_numpy() for c in ('recording', 'fold', 'center'))
    y = meta.gesture.map({label: i for i, label in enumerate(CLASSES)}).to_numpy(int)
    base = pd.read_csv(args.baseline)
    fields = ['recording', 'bout', 'gesture', 'start', 'center', 'fold']
    pd.testing.assert_frame_equal(meta[fields], base[fields])
    old = base.loc[centers, CLASSES].to_numpy()
    old_label = old.argmax(axis=1)
    report = {'baseline': measures(y[centers], old, old_label, files[centers], old_label)}
    for name in args.models:
        spec = SPECS[name]
        if spec[2] and not args.test_groups:
            raise ValueError('File normalization requires the action-to-workbook map')
        test_files = None
        if spec[2]:
            audit = pd.read_csv(args.test_groups)
            test_files = audit.loc[audit.recording.str.startswith('test_')].set_index(
                'segment').loc[cache['ids'], 'recording'].to_numpy()
        for seed in ([42] if spec[1] == 'ridge' else args.seeds):
            oof = np.zeros((int(centers.sum()), 6))
            gated = np.empty_like(oof)
            gated_pred = np.empty(len(oof), dtype=int)
            bundles = []
            center_rows = np.flatnonzero(centers)
            for fold in range(5):
                train = np.flatnonzero((folds != fold) & ~centers)
                candidate = center_rows[folds[centers] == fold]
                inner_centers = center_rows[folds[centers] != fold]
                inner_logits = np.empty((len(inner_centers), 6))
                for _, validation in GroupKFold(4).split(inner_centers, groups=files[inner_centers]):
                    held = inner_centers[validation]
                    fit = train[~np.isin(files[train], files[held])]
                    model = fit_model(take(data, fit), y[fit], files[fit], spec, seed, args.device)
                    inner_logits[validation] = logits(model, take(data, held), files[held])
                calibration = fit_gate(inner_logits, y[inner_centers])
                model = fit_model(take(data, train), y[train], files[train], spec, seed, args.device)
                z = logits(model, take(data, candidate), files[candidate])
                mask = folds[centers] == fold
                oof[mask] = decision(z)[0]
                gated[mask], gated_pred[mask] = decision(z, calibration)
                bundles.append((model, calibration))
                print(name, seed, fold, round(score(y[candidate], z.argmax(1)), 4),
                      'gate threshold', calibration[2], flush=True)
            key = f'{name}_{seed}'
            for tag, p, pred in ((key, oof, oof.argmax(1)), (key + '_gate', gated, gated_pred)):
                report[tag] = measures(y[centers], p, pred, files[centers], old_label)
                frame = meta.loc[centers, fields].reset_index(drop=True)
                frame.join(pd.DataFrame(p, columns=CLASSES)).assign(
                    prediction=np.asarray(CLASSES)[pred]).to_csv(output / f'oof_{tag}.csv', index=False)
            for use_gate in (False, True):
                tag = key + ('_gate' if use_gate else '')
                test_scores, test_classes = predict_bundle(bundles, test, test_files, use_gate)
                pd.DataFrame(test_scores, columns=CLASSES).assign(action_id=cache['ids']).to_csv(
                    output / f'probabilities_{tag}.csv', index=False)
                pd.DataFrame({'action_id': cache['ids'], 'gesture': np.asarray(CLASSES)[test_classes]}
                             ).to_csv(output / f'submission_{tag}.csv', index=False)
            joblib.dump(bundles, output / f'model_{key}.joblib', compress=1)
            (output / 'metrics.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--baseline', default='runs/aura-recording-held-out-experiments-v3/experiment/oof_baseline.csv')
    p.add_argument('--device', choices=['CPU', 'GPU'], default='CPU')
    p.add_argument('--models', nargs='+', choices=list(SPECS), default=['features_ridge', 'covariance_ridge', 'csp_ridge'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--test-groups')
    run(p.parse_args())
