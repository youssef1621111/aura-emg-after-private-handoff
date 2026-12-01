"""Recording-held-out Aura experiments and portable action inference."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import GroupKFold
import torch
from torch import nn

from gpu_train import CLASSES, COLS, Net, encode
from pipeline import features


def align(frame, columns, flag, rate):
    rows = frame.loc[frame[flag].eq(1), ['t', *columns]]
    values = rows[columns].to_numpy(float)
    times = rows.t.to_numpy(float)
    grid = np.arange(round(1.4 * rate)) / rate + frame.t.iloc[0]
    if not len(times):
        return np.zeros((len(grid), len(columns)))
    values = pd.DataFrame(values).replace([np.inf, -np.inf], np.nan).interpolate(
        limit_direction='both').fillna(0).to_numpy()
    unique, starts, counts = np.unique(times, return_index=True, return_counts=True)
    if flag == 'emg_new':
        gaps = np.diff(unique)
        widths = np.r_[gaps, np.median(gaps) if len(gaps) else 1 / rate]
        times = np.repeat(unique, counts) + np.concatenate([
            np.arange(n) * width / n for n, width in zip(counts, widths)
        ])
    else:
        values = np.add.reduceat(values, starts, axis=0) / counts[:, None]
        times = unique
    gaps = np.diff(times)
    fine_rate = max(rate, min(1000, round(1 / np.median(gaps)))) if len(gaps) else rate
    fine_grid = grid[0] + np.arange(round(1.4 * fine_rate)) / fine_rate
    regular = np.column_stack([np.interp(fine_grid, times, v) for v in values.T])
    if fine_rate > rate:
        sos = signal.butter(4, .45 * rate, fs=fine_rate, output='sos')
        regular = signal.sosfiltfilt(sos, regular, axis=0)
    aligned = np.column_stack([np.interp(grid, fine_grid, v) for v in regular.T])
    return aligned - aligned.mean(axis=0)


def represent(frame):
    e = align(frame, COLS[:8], 'emg_new', 250)
    m = align(frame, COLS[8:], 'imu_new', 50)
    # Match the legacy feature extractor and its bandwidth for the timing ablation.
    common = np.column_stack([signal.resample(e, 256, axis=0), signal.resample(m, 256, axis=0)])
    timed_frame = pd.DataFrame(common, columns=COLS)
    timed_frame['emg_new'] = timed_frame['imu_new'] = 1
    _, timed = encode(timed_frame)
    added = []
    for width in (12, 25, 50):
        env = signal.convolve(np.abs(e), np.ones((width, 1)) / width, mode='valid')
        median = np.median(env, axis=0)
        peak = env.max(axis=0)
        added.extend([median, peak, peak / np.maximum(median, 1e-6)])
    for part in (e, e[:175], e[175:]):
        cov = np.cov(part.T)
        power = np.diag(cov).copy()
        cov = .9 * cov + .1 * np.eye(8) * power.mean()
        added.extend([power, power / max(power.sum(), 1e-12), cov[np.triu_indices(8)]])
    for part in (m[:, :3], m[:, 3:]):
        mag = np.linalg.norm(part, axis=1)
        added.append(np.quantile(mag, [.1, .5, .9]))
    amplitude = np.sqrt((e**2).mean(axis=0))
    amplitude = np.r_[amplitude, np.sqrt((m**2).mean(axis=0))]
    seq = [np.arcsinh(a / max(np.median(s), 1e-6)).T.astype('float32')
           for a, s in ((e, amplitude[:8]), (m, amplitude[8:]))]
    return np.asarray(list(timed.values()), dtype='float32'), np.concatenate(added), *seq, np.log1p(amplitude).astype('float32')


def encode_action(t, signals, fresh):
    t, signals, fresh = map(np.asarray, (t, signals, fresh))
    if (t.ndim != 1 or len(t) < 2 or signals.shape != (len(t), 14)
            or fresh.shape != (len(t), 2) or not np.isfinite(t).all()
            or (np.diff(t) < 0).any() or t[-1] == t[0]):
        raise ValueError('Expected ordered timestamps, N×14 signals and N×2 freshness flags')
    frame = pd.DataFrame(signals, columns=COLS)
    frame['t'] = t
    frame[['emg_new', 'imu_new']] = fresh
    return represent(frame)


class Residual(nn.Module):
    def __init__(self, inp, out, kernel, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(inp, out, kernel, stride, kernel // 2),
                                  nn.GroupNorm(8, out), nn.GELU(),
                                  nn.Conv1d(out, out, 3, padding=1), nn.GroupNorm(8, out))
        self.skip = nn.Conv1d(inp, out, 1, stride)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(self.body(x) + self.skip(x))


def branch(channels, kernels):
    return nn.Sequential(*(Residual(a, b, k, s) for a, b, k, s in
                           zip((channels, 32, 64), (32, 64, 96), kernels, (1, 2, 2))))


def pool(x):
    return torch.cat((x.mean(-1), x.amax(-1)), dim=1)


class DualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emg = branch(8, (9, 7, 5))
        self.imu = branch(6, (5, 5, 3))
        self.head = nn.Sequential(nn.Linear(398, 128), nn.GELU(), nn.Dropout(.3), nn.Linear(128, 6))

    def forward(self, e, m, amplitude):
        return self.head(torch.cat((pool(self.emg(e)), pool(self.imu(m)), amplitude), dim=1))


def read_workbook(path):
    try:
        return pd.read_excel(path, engine='calamine')
    except ImportError:
        return pd.read_excel(path)


def prepare(root, old):
    arrays, metadata, test, ids = [], [], [], []
    def convert(q):
        legacy, raw = encode(q)
        return (np.asarray(list(raw.values()), dtype='float32'), legacy,
                *encode_action(q.t, q[COLS], q[['emg_new', 'imu_new']]))
    for path in sorted((root / 'train').glob('*.xlsx')):
        if path.stem == 'train_23':
            continue
        d = read_workbook(path)
        label = d.label.where(d.label_source.eq('guided') & d.label.isin(CLASSES)).fillna('')
        for bout, q in d.groupby(label.ne(label.shift()).cumsum()):
            gesture = label.loc[q.index[0]]
            if not gesture or q.t.iloc[-1] - q.t.iloc[0] < 1.4 - 1e-6:
                continue
            start, stop = q.t.iloc[[0, -1]]
            crops = [(s, False) for s in np.arange(start, stop - 1.4 + 1e-6, .7)]
            crops.append(((start + stop - 1.4) / 2, True))
            for s, center in crops:
                crop = q.loc[q.t.ge(s) & q.t.lt(s + 1.4)]
                if len(crop) < 32:
                    continue
                arrays.append(convert(crop))
                metadata.append((path.stem, int(bout), gesture, float(s), center))
        print(path.name, len(arrays), flush=True)
    for path in sorted((root / 'test').glob('*.xlsx')):
        for action, q in read_workbook(path).groupby('action_id', sort=False):
            test.append(convert(q))
            ids.append(action)
    meta = pd.DataFrame(metadata, columns=['recording', 'bout', 'gesture', 'start', 'center'])
    fold_by_group = json.loads(Path(old).read_text())
    meta["fold"] = meta.recording.map(fold_by_group).astype(int)
    return tuple(map(np.stack, zip(*arrays))), tuple(map(np.stack, zip(*test))), meta, ids


def fit_neural(kind, arrays, y, train, valid, seed, device, epochs=None, pretrained=None):
    torch.manual_seed(seed)
    model = (Net() if kind == 'legacy' else DualEncoder()).to(device)
    if pretrained is not None:
        model.emg.load_state_dict(pretrained)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    weights = len(train) / (6 * np.maximum(np.bincount(y[train], minlength=6), 1))
    loss = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    xs = tuple(torch.as_tensor(a, dtype=torch.float32) for a in arrays)
    yt = torch.as_tensor(y)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        *(a[train] for a in xs), yt[train]), batch_size=128, shuffle=True)
    best, duration = -1., 1
    for epoch in range(1, (epochs or (30 if kind == 'legacy' else 40)) + 1):
        model.train()
        for *batch, labels in loader:
            batch = [a.to(device) for a in batch]
            for i in range(1 if kind == 'legacy' else 2):
                shape = (*batch[i].shape[:2], 1)
                batch[i] = batch[i] * (torch.rand(shape, device=device) > .05) * torch.exp(.15 * torch.randn(shape, device=device))
            opt.zero_grad()
            loss(model(*batch), labels.to(device)).backward()
            opt.step()
        if epochs is None:
            score = macro(y[valid], neural_predict(model, tuple(a[valid] for a in arrays)).argmax(1))
            if score > best:
                best, duration = score, epoch
            if epoch - duration >= 8:
                break
    return model.cpu().eval(), duration


def neural_predict(model, arrays):
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(*(torch.as_tensor(a[i:i+256], dtype=torch.float32, device=device)
                                        for a in arrays)).softmax(1).cpu().numpy()
                               for i in range(0, len(arrays[0]), 256)])


def macro(y, pred):
    return f1_score(y, pred, labels=np.arange(6), average='macro', zero_division=0)


def tree_model(name, seed, device, iterations=1200):
    if name == 'extra':
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_features=.7,
                                    class_weight='balanced', n_jobs=2, random_state=seed)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=iterations, depth=6, learning_rate=.04,
                              loss_function='MultiClass', task_type='GPU' if device == 'cuda' else 'CPU',
                              random_seed=seed, verbose=False, allow_writing_files=False,
                              thread_count=2, auto_class_weights='Balanced')


def bootstrap(y, groups, old, new):
    rng = np.random.default_rng(2026)
    indices = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    matrices = [np.stack([confusion_matrix(y[i], p[i], labels=range(6)) for i in indices])
                for p in (old, new)]
    draw = rng.integers(len(indices), size=(2000, len(indices)))
    scores = []
    for matrix in matrices:
        cm = matrix[draw].sum(axis=1)
        scores.append((2 * np.diagonal(cm, axis1=1, axis2=2) /
                       np.maximum(cm.sum(1) + cm.sum(2), 1)).mean(1))
    return np.quantile(scores[1] - scores[0], [.025, .975]).tolist()


def pretrain_uci(archive, device):
    from zipfile import ZipFile
    samples, labels, subjects = [], [], []
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            if '_raw_data_' not in name or not name.endswith('.txt'):
                continue
            with source.open(name) as stream:
                d = pd.read_csv(stream, sep='\t').iloc[:, :10].dropna()
            t = d.iloc[:, 0].to_numpy() / 1000
            emg = d.iloc[:, 1:9].to_numpy()
            y = d.iloc[:, 9].to_numpy(int)
            bounds = np.r_[0, np.flatnonzero(np.diff(y)) + 1, len(y)]
            for a, b in zip(bounds[:-1], bounds[1:]):
                if y[a] not in range(1, 8):
                    continue
                for start in np.arange(t[a], t[b - 1] - 1.4 + 1e-6, 1.4):
                    # Use timestamps and a common bandwidth below the nominal Myo Nyquist.
                    grid = start + np.arange(1400) / 1000
                    raw = np.column_stack([np.interp(grid, t[a:b], v) for v in emg[a:b].T])
                    sos = signal.butter(4, 85, fs=1000, output='sos')
                    x = signal.sosfiltfilt(sos, raw, axis=0)[::4]
                    x -= x.mean(0)
                    scale = max(np.median(np.sqrt((x*x).mean(0))), 1e-6)
                    samples.append(np.arcsinh(x / scale).T.astype('float32'))
                    labels.append(y[a] - 1)
                    subjects.append(name.split('/')[-2])
    x, y, g = np.stack(samples), np.asarray(labels), np.asarray(subjects)
    hold = np.isin(g, sorted(set(g))[::6])
    torch.manual_seed(42)
    encoder = branch(8, (9, 7, 5)).to(device)
    head = nn.Linear(192, 7).to(device)
    opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=.001, weight_decay=.01)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        torch.from_numpy(x[~hold]), torch.from_numpy(y[~hold])), batch_size=128, shuffle=True)
    best, weights = -1, None
    for _ in range(20):
        encoder.train()
        for batch, target in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(head(pool(encoder(batch.to(device)))), target.to(device)).backward()
            opt.step()
        encoder.eval()
        with torch.inference_mode():
            pred = head(pool(encoder(torch.from_numpy(x[hold]).to(device)))).argmax(1).cpu()
        score = f1_score(y[hold], pred, average='macro', labels=range(7), zero_division=0)
        if score > best:
            best = score
            weights = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    print('UCI held-out subject F1', best, flush=True)
    return weights


def run(args):
    root, output = Path(args.data), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    arrays, test, meta, ids = prepare(root, args.folds)
    meta.to_csv(output / 'windows.csv', index=False)
    raw, legacy, timed, envelope, emg, imu, rms = arrays
    vectors = {'baseline': raw, 'timing': timed,
               'envelopes': np.column_stack([timed, envelope]).astype('float32')}
    test_vectors = dict(zip(vectors, [test[0], test[2], np.column_stack(test[2:4]).astype('float32')]))
    y = np.array([CLASSES.index(c) for c in meta.gesture])
    groups, center = meta.recording.to_numpy(), meta.center.to_numpy()
    pretrained = pretrain_uci(args.uci_archive, device) if args.uci_archive else None
    names = ['baseline', 'timing', 'envelopes', 'trees', 'dual', 'blend']
    if pretrained is not None:
        names += ['transfer', 'transfer_blend']
    predictions = {name: [] for name in names}
    test_predictions = {name: [] for name in names}
    for seed in args.seeds:
        oof = {name: np.zeros((len(y), 6)) for name in names}
        fold_test = {name: [] for name in names}
        for fold in range(5):
            train = np.flatnonzero((meta.fold != fold) & ~center)
            va = np.flatnonzero(meta.fold == fold)
            inner_tr, inner_va = next(GroupKFold(4).split(train, groups=groups[train]))
            fit = train[inner_tr]
            stop_groups = np.unique(groups[train[inner_va]])
            stop = np.flatnonzero(np.isin(groups, stop_groups) & center)
            model_seed = seed + fold
            states = {}
            def record(name, p, q):
                oof[name][va] = p
                fold_test[name].append(q)
            neural = {}
            for name, kind, x, xt, weights in [
                ('legacy', 'legacy', (legacy,), (test[1],), None),
                ('dual', 'dual', (emg, imu, rms), test[4:], None),
                *([('transfer', 'dual', (emg, imu, rms), test[4:], pretrained)] if pretrained is not None else [])
            ]:
                _, epochs = fit_neural(kind, x, y, fit, stop, model_seed, device, pretrained=weights)
                model, _ = fit_neural(kind, x, y, train, stop, model_seed, device, epochs, weights)
                states[name] = model.state_dict()
                neural[name] = (neural_predict(model, tuple(a[va] for a in x)), neural_predict(model, xt))
            tree_pairs = {}
            for stage, x in vectors.items():
                fitted = []
                for family in ('cat', 'extra'):
                    model = tree_model(family, model_seed, device)
                    if family == 'cat':
                        model.fit(x[fit], y[fit], eval_set=(x[stop], y[stop]), early_stopping_rounds=100)
                        model = tree_model(family, model_seed, device, model.tree_count_)
                    model.fit(x[train], y[train])
                    states[f'{stage}_{family}'] = model
                    fitted.append((model.predict_proba(x[va]), model.predict_proba(test_vectors[stage])))
                tree_pairs[stage] = fitted
            def blend(pairs, weights):
                return tuple(sum(w * a for w, a in zip(weights, components)) for components in zip(*pairs))
            for name in ('baseline', 'timing', 'envelopes'):
                record(name, *blend([*tree_pairs[name], neural['legacy']], [.45, .35, .2]))
            record('trees', *blend(tree_pairs['envelopes'], [.5625, .4375]))
            record('dual', *neural['dual'])
            record('blend', *blend([*tree_pairs['envelopes'], neural['dual']], [.45, .35, .2]))
            if 'transfer' in neural:
                record('transfer', *neural['transfer'])
                record('transfer_blend', *blend([*tree_pairs['envelopes'], neural['transfer']], [.45, .35, .2]))
            if not args.metrics_only:
                joblib.dump(states, output / f'model_{seed}_{fold}.joblib', compress=1)
            print('Seed', seed, 'fold', fold, {k: round(macro(y[va][center[va]], v[va][center[va]].argmax(1)), 4)
                  for k, v in oof.items()}, flush=True)
        for name in names:
            predictions[name].append(oof[name])
            test_predictions[name].append(np.mean(fold_test[name], axis=0))
    sample = pd.read_csv(root / 'sample_submission.csv')
    if len(ids) != 348 or len(set(ids)) != 348 or set(ids) != set(sample.action_id):
        raise ValueError('Test actions differ from sample submission')
    report = {}
    base = np.mean(predictions['baseline'], axis=0).argmax(1)
    baseline_mean = np.mean([macro(y[center], p[center].argmax(1)) for p in predictions['baseline']])
    base_groups = {g: macro(y[center & (groups == g)], base[center & (groups == g)]) for g in np.unique(groups)}
    for name in names:
        p = np.mean(predictions[name], axis=0)
        pred = p.argmax(1)
        scores = [macro(y[center], r[center].argmax(1)) for r in predictions[name]]
        per_group = {g: macro(y[center & (groups == g)], pred[center & (groups == g)]) for g in np.unique(groups)}
        cm = confusion_matrix(y[center], pred[center], labels=range(6))
        report[name] = dict(seed_scores=scores, mean_f1=float(np.mean(scores)), pooled_f1=macro(y[center], pred[center]),
                            all_crop_f1=macro(y[~center], pred[~center]), recording_f1=per_group,
                            improved_recording_fraction=float(np.mean([per_group[g] > base_groups[g] for g in per_group])),
                            pinch_recall=float(cm[2, 2] / max(1, cm[2].sum())),
                            rest_precision=float(cm[4, 4] / max(1, cm[:, 4].sum())),
                            confusion=cm.tolist(),
                            paired_ci=bootstrap(y[center], groups[center], base[center], pred[center]))
        meta.join(pd.DataFrame(p, columns=CLASSES)).to_csv(output / f'oof_{name}.csv', index=False)
        probabilities = np.mean(test_predictions[name], axis=0)
        sub = pd.DataFrame({'gesture': np.array(CLASSES)[probabilities.argmax(1)]}, index=ids)
        sample[['action_id']].join(sub, on='action_id', validate='one_to_one').to_csv(output / f'submission_{name}.csv', index=False)
        pd.DataFrame(probabilities, columns=CLASSES).assign(action_id=ids).to_csv(output / f'probabilities_{name}.csv', index=False)
    eligible = [n for n in names if len(args.seeds) >= 3 and report[n]['mean_f1'] >= baseline_mean + .01
                and np.median(list(report[n]['recording_f1'].values())) > np.median(list(base_groups.values()))
                and ('transfer' not in n or report['transfer']['mean_f1'] > report['dual']['mean_f1'])]
    best = max((report[n]['mean_f1'] for n in eligible), default=0)
    chosen = next((n for n in ('dual', 'trees', 'timing', 'envelopes', 'blend', 'transfer', 'transfer_blend')
                   if n in eligible and report[n]['mean_f1'] >= best - .005), None)
    versions = {p: importlib.metadata.version(p) for p in
                ('numpy', 'pandas', 'scipy', 'scikit-learn', 'catboost', 'torch', 'joblib')}
    (output / 'metrics.json').write_text(json.dumps(dict(chosen=chosen, seeds=args.seeds, scores=report,
        classes=CLASSES, dependencies=versions, device=device, centered_windows=int(center.sum()),
        stride_windows=int((~center).sum())), indent=2))
    print('Promotion candidate:', chosen, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--folds', default='recording_folds.json')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--uci-archive')
    parser.add_argument('--metrics-only', action='store_true', help='Skip writing model weights during screening')
    run(parser.parse_args())
