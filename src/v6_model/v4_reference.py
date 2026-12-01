"""Compare the published covariance features on our frozen recording folds."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from v4_features import CLASSES, read_workbook
from v4_train import measures, squared_distance


def load_reference(source):
    manifest = json.loads((source / 'manifest.json').read_text())
    for filename, expected in manifest['sha256'].items():
        if hashlib.sha256((source / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Unexpected reference source digest for {filename}')
    sys.path.insert(0, str(source.resolve()))
    import aura_io
    import batch_solution
    return manifest['code_version'], aura_io, batch_solution


def transform(io, q):
    return io.centre(io.emg_from_block(q)), io.centre(io.imu_from_block(q))


def materialize(data, meta, io):
    x = [None] * len(meta)
    for recording, rows in meta.groupby('recording'):
        frame = read_workbook(data / 'train' / f'{recording}.xlsx')
        times = frame.t.to_numpy()
        for index, event in rows.iterrows():
            i, j = np.searchsorted(times, (event.start, event.start + 1.4))
            x[index] = transform(io, frame.iloc[i:j])
    return tuple(np.stack(component) for component in zip(*x))


def fit_predict(library, train, test, gammas=(.5, 1.), alphas=(.01, .03), sample_weight=None):
    weights = library.fit_csp_cov(train['C'], train['y']) if 'C' in train else None
    scaler = StandardScaler()
    x = scaler.fit_transform(library.matrix(train, weights)).astype('float64')
    t = scaler.transform(library.matrix(test, weights)).astype('float64')
    y = np.eye(6)[train['y']]
    train_distances = squared_distance(x, x)
    test_distances = squared_distance(t, x)
    outputs, heads = [], []
    inverse_weight = 1.
    if sample_weight is not None:
        weights_per_row = np.asarray(sample_weight, dtype=float)
        if (weights_per_row.shape != (len(x),) or not np.isfinite(weights_per_row).all() or
                (weights_per_row <= 0).any()):
            raise ValueError('Sample weights must be finite, positive, and aligned to training rows')
        inverse_weight = 1. / weights_per_row
    for gamma in gammas:
        kernel = np.exp(-gamma * train_distances)
        test_kernel = np.exp(-gamma * test_distances)
        for alpha in alphas:
            gram = kernel.copy()
            gram.flat[::len(gram) + 1] += alpha * inverse_weight
            dual = cho_solve(cho_factor(gram, overwrite_a=True, check_finite=False), y, check_finite=False)
            outputs.append(softmax(4 * test_kernel @ dual, axis=1))
            heads.append((gamma, dual))
    return np.mean(outputs, axis=0), (weights, scaler, x, heads)


def predict(library, model, entries):
    weights, scaler, support, heads = model
    x = scaler.transform(library.matrix(entries, weights)).astype('float64')
    distance = squared_distance(x, support)
    return np.mean([softmax(4 * (np.exp(-gamma * distance) @ dual), axis=1)
                    for gamma, dual in heads], axis=0)


def test_predictions(data, io, library, models, class_order, reverse=False, infer=None):
    sample = pd.read_csv(data / 'sample_submission.csv')
    actions = {}
    for path in sorted((data / 'test').glob('*.xlsx'), reverse=reverse):
        for action, frame in read_workbook(path).groupby('action_id', sort=False):
            if action in actions:
                raise ValueError(f'Duplicate action {action}')
            actions[action] = (*transform(io, frame), path.stem)
    if len(actions) != 348 or set(actions) != set(sample.action_id) or not sample.action_id.is_unique:
        raise ValueError('Test actions differ from sample')
    # Keep floating-point reductions and rank transforms in a canonical order.
    # Workbook traversal and caller row order can vary without changing that order.
    canonical = sorted(actions)
    emg, imu, recording = zip(*(actions[action] for action in canonical))
    files = np.asarray(recording)
    emg, imu = np.stack(emg), np.stack(imu)
    if infer is None:
        entries = dict(library.features(emg, imu, files, 'ch'), g=files)
        probabilities = np.mean([predict(library, model, entries)[:, class_order]
                                 for model in models], axis=0)
    else:
        probabilities = infer(emg, imu, files)
    order = list(actions) if reverse else sample.action_id.to_list()
    return pd.DataFrame(probabilities, index=canonical).loc[order]


def run(args):
    data, output = Path(args.data), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    revision, io, library = load_reference(Path(args.source))
    meta = pd.read_csv(args.baseline).reset_index(drop=True)
    if meta.recording.eq('train_23').any():
        raise ValueError('Overlap recording must be excluded')
    e, i = materialize(data, meta, io)
    g, f, centered = (meta[k].to_numpy() for k in ('recording', 'fold', 'center'))
    y = meta.gesture.map({c: n for n, c in enumerate(library.CLASSES)}).to_numpy()
    order = [library.CLASSES.index(c) for c in CLASSES]
    target = meta.loc[centered, 'gesture'].map({c: n for n, c in enumerate(CLASSES)}).to_numpy()
    reference = meta.loc[centered, CLASSES].to_numpy().argmax(1)
    center_rows = np.flatnonzero(centered)
    rng = np.random.default_rng(args.seed)
    # Independently normalize each draw. One crop per bout matches the test file structure.
    by_bout = meta.groupby(['recording', 'bout'], sort=True).indices
    draws = [center_rows]
    for _ in range(args.draws - 1):
        draws.append(np.array([rng.choice(idx) for idx in by_bout.values()]))
    blocks = [dict(library.features(e[idx], i[idx], g[idx], 'ch'), y=y[idx],
                   g=g[idx], batch=np.char.add(g[idx].astype(str), f'_{n}'))
              for n, idx in enumerate(draws)]
    val = blocks[0]
    p = np.empty((len(center_rows), 6))
    models = []
    for fold in range(5):
        held = np.unique(g[f == fold])
        train = {key: np.concatenate([d[key][~np.isin(d['g'], held)] for d in blocks])
                 for key in blocks[0]}
        mask = f[center_rows] == fold
        prediction, model = fit_predict(library, train, library.subset(val, mask))
        models.append(model)
        p[mask] = prediction[:, order]
        print('Public features, matched fold', fold, 'complete', flush=True)
    frame = meta.loc[centered, ['recording', 'bout', 'gesture', 'start', 'fold']].reset_index(drop=True)
    frame.join(pd.DataFrame(p, columns=CLASSES)).to_csv(output / 'oof.csv', index=False)
    report = dict(source_revision=revision, draws=args.draws, seed=args.seed,
                  protocol='Matched folds, centered evaluation, overlap excluded, feature normalization only',
                  metrics=measures(target, p, p.argmax(1), g[centered], reference))
    (output / 'metrics.json').write_text(json.dumps(report, indent=2))
    print('Matched macro F1', report['metrics']['macro_f1'], flush=True)
    if not args.export:
        return
    predictions = test_predictions(data, io, library, models, order)
    ids = predictions.index.to_list()
    joblib.dump({'source_revision': revision, 'models': models, 'class_order': CLASSES},
                output / 'batch_model.joblib', compress=1)
    saved = joblib.load(output / 'batch_model.joblib')
    replay = test_predictions(data, io, library, saved['models'], order, reverse=True).loc[ids]
    np.testing.assert_allclose(replay, predictions, atol=1e-5, rtol=0)
    classes = predictions.to_numpy().argmax(1)
    np.testing.assert_array_equal(replay.to_numpy().argmax(1), classes)
    pd.DataFrame({'action_id': ids, 'gesture': np.asarray(CLASSES)[classes]}
                 ).to_csv(output / 'verified_submission.csv', index=False)
    (output / 'verification.json').write_text(json.dumps({
        'rows': len(ids), 'batch': True, 'source_revision': revision,
        'sha256': hashlib.sha256((output / 'verified_submission.csv').read_bytes()).hexdigest(),
    }, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data')
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--baseline', default='runs/aura-recording-held-out-experiments-v3/experiment/oof_baseline.csv')
    p.add_argument('--draws', type=int, choices=range(1, 4), default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--export', action='store_true')
    run(p.parse_args())
