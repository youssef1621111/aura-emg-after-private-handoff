"""Matched, nested validation of two probability-preserving gesture specialists."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from v4_features import CLASSES, read_workbook
from v4_reference import fit_predict, load_reference, materialize, predict, transform
from v4_train import measures, score

PAIRS = [('pinch', 'rest'), ('point', 'thumb-up')]
GRID = (0., .25, .5, .75, 1.)


def feature_view(lib, view):
    if view == 'reference':
        return lib
    from types import SimpleNamespace
    from cov_feats import bandpass, cov_feats, _vec, _logm

    def features(e, i, g, _):
        h = lib.feats3.build(e, i).to_numpy('float32')
        scaled = lib.cf.scale_tc(e, g) if view in ('amplitude', 'alignment') else e
        align = view == 'alignment'
        r = lib.cf.build_both(scaled, g, trace_norm=False).to_numpy() if align else np.tile(
            cov_feats(scaled, g, recentre=False, trace_norm=False).to_numpy(), (1, 2))
        if align:
            m = lib.cov_ms.build(scaled, g).to_numpy()
        else:
            chunks = []
            for lo, hi in lib.cov_ms.BANDS:
                band = bandpass(scaled, lo, hi)
                for splits in lib.cov_ms.SPLITS:
                    length = band.shape[1] // splits
                    for j in range(splits):
                        segment = band[:, j*length:(j+1)*length]
                        cov = np.einsum('nti,ntj->nij', segment, segment) / length
                        trace = np.trace(cov, axis1=1, axis2=2)
                        chunks.append(_vec(_logm(cov / (trace[:, None, None] + 1e-12))))
            m = np.column_stack(chunks)
        covariances = []
        for band in lib.cs.band_signals(scaled).values():
            z = lib.cs.file_align(band, g) if align else band
            covariances.append(np.einsum('nti,ntj->nij', z, z) / z.shape[1])
        return dict(H=h, R=r, M=m, C=np.stack(covariances, 1))

    def matrix(d, filters):
        csp = [np.log(np.maximum(np.einsum('ik,nij,jk->nk', w, d['C'][:, b], w), 1e-12))
               for b, w in enumerate(filters)]
        return np.nan_to_num(np.c_[d['H'], d['R'], *csp, d['M']])

    return SimpleNamespace(features=features, matrix=matrix, CLASSES=lib.CLASSES,
                           fit_csp_cov=lib.fit_csp_cov, subset=lib.subset)


def choose_pair(probabilities, specialist, pair, weight):
    result = probabilities.copy()
    if weight == 0:
        return result
    a, b = pair
    top = np.argsort(probabilities, axis=1, kind='stable')[:, -2:]
    eligible = ((top == a).any(1) & (top == b).any(1))
    total = probabilities[eligible, a] + probabilities[eligible, b]
    result[eligible, a] = (1 - weight) * probabilities[eligible, a] + weight * total * specialist[eligible]
    result[eligible, b] = total - result[eligible, a]
    return result


def combine(p, binary, pairs, weights):
    result = p.copy()
    for i, pair in enumerate(pairs):
        step = choose_pair(p, binary[i], pair, weights[i])
        result[:, pair] = step[:, pair]
    return result


def blocks_for_seed(library, e, i, g, y, centers, bouts, seed):
    rng = np.random.default_rng(seed)
    draw = np.array([rng.choice(idx) for idx in bouts.values()])
    return [(idx, dict(library.features(e[idx], i[idx], g[idx], 'ch'), y=y[idx],
                       g=g[idx], batch=np.char.add(g[idx].astype(str), f'_{n}')))
            for n, idx in enumerate((centers, draw))]


def fit_split(lib, blocks, groups, target, extra, train_groups, held, seed, specialists=True,
              embedding_provider=None):
    validation = blocks[0][1]
    train = {key: np.concatenate([d[key][np.isin(d['g'], train_groups)] for _, d in blocks])
             for key in validation}
    p, base = fit_predict(lib, train, lib.subset(validation, held))
    if not specialists:
        return p, None, (base, [])
    from catboost import CatBoostClassifier

    indices = np.concatenate([idx[np.isin(groups[idx], train_groups)] for idx, _ in blocks])
    held_indices = blocks[0][0][held]
    x = np.c_[lib.matrix(train, base[0]), extra[indices]]
    val = np.c_[lib.matrix(lib.subset(validation, held), base[0]), extra[held_indices]]
    if embedding_provider is not None:
        fit_representation, val_representation = embedding_provider(train_groups, indices, held_indices, seed)
        x, val = np.c_[x, fit_representation], np.c_[val, val_representation]
    binary, models = [], []
    for a, b in PAIRS:
        first, second = lib.CLASSES.index(a), lib.CLASSES.index(b)
        keep = np.isin(target[indices], [first, second])
        model = CatBoostClassifier(iterations=350, depth=5, learning_rate=.04,
                                   auto_class_weights='Balanced', random_seed=seed,
                                   thread_count=2, verbose=False, allow_writing_files=False)
        model.fit(x[keep], (target[indices][keep] == first).astype(int))
        binary.append(model.predict_proba(val)[:, 1])
        models.append(model)
    return p, np.asarray(binary), (base, models)


def scores_for_seed(lib, blocks, g, y, folds, extra, seed, specialists, order, embedding_provider=None):
    center = blocks[0][0]
    target = np.array([CLASSES.index(lib.CLASSES[c]) for c in y[center]])
    pairs = [tuple(CLASSES.index(c) for c in pair) for pair in PAIRS]
    predictions = {key: np.zeros((len(center), 6)) for key in
                   (('reference', 'pinch_rest', 'point_thumb', 'both') if specialists else ('reference',))}
    bundles = []
    for fold in sorted(set(folds)):
        held = folds[center] == fold
        outside = np.flatnonzero(~held)
        if specialists:
            oof = np.empty((len(outside), 6))
            bins = np.empty((2, len(outside)))
            for _, val in GroupKFold(3).split(outside, groups=g[center[outside]]):
                inner = np.isin(np.arange(len(center)), outside[val])
                groups = np.setdiff1d(g[center[outside]], g[center[inner]])
                p, b, _ = fit_split(lib, blocks, g, y, extra, groups, inner, seed,
                                    embedding_provider=embedding_provider)
                oof[val], bins[:, val] = p[:, order], b
            weights = [max(GRID, key=lambda w: (score(target[outside], choose_pair(
                oof, bins[i], pairs[i], w).argmax(1)), -w)) for i in range(2)]
        else:
            weights = (0., 0.)
        p, b, models = fit_split(lib, blocks, g, y, extra, np.unique(g[center[outside]]),
                                 held, seed, specialists, embedding_provider)
        predictions['reference'][held] = p[:, order]
        if specialists:
            for key, betas in (('pinch_rest', (weights[0], 0.)), ('point_thumb', (0., weights[1])),
                               ('both', weights)):
                predictions[key][held] = combine(p[:, order], b, pairs, betas)
        bundles.append((models, weights))
        print(f'Seed {seed} fold {fold}: reference {score(target[held], p[:, order].argmax(1)):.4f}, '
              f'weights {weights}', flush=True)
    return target, predictions, bundles


def raw_inputs(data, meta, io):
    e, i = materialize(data, meta, io)
    aux = []
    for emg, imu in zip(e, i):
        # Same signal transforms are used for training, test and artifact replay.
        aux.append(specialist_features(emg, imu))
    return e, i, np.stack(aux)


def specialist_features(emg, imu):
    from scipy.ndimage import uniform_filter1d
    parts = []
    for n in (9, 18, 37):
        envelope = uniform_filter1d(np.abs(emg), n, axis=0)
        power = np.mean(envelope ** 2, axis=0)
        parts.extend([np.log1p(envelope.max(axis=0)), np.log1p(envelope.std(axis=0)),
                      power / max(power.sum(), 1e-12)])
    for k in (imu, np.diff(imu, axis=0)):
        parts.extend(np.quantile(k, [.1, .5, .9], axis=0))
        parts.append(np.log1p(np.max(np.abs(k), axis=0)))
    return np.concatenate(parts)


def epn_finetuned_provider(meta, waveform_cache, weights_path):
    import torch
    from sklearn.preprocessing import StandardScaler
    from v4_transfer import fit, normalize

    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with np.load(waveform_cache) as cache:
        x = torch.from_numpy(normalize(cache['emg']))
        auxiliary = cache['aux']
    if len(x) != len(meta):
        raise ValueError('Waveform cache differs from the frozen manifest')
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    y = meta.gesture.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(int)

    def provide(groups, train, validation, seed):
        # Refit the encoder inside each inner and outer recording split.
        fit_rows = np.flatnonzero(meta.recording.isin(groups).to_numpy() & ~meta.center.to_numpy())
        side = torch.from_numpy(StandardScaler().fit(auxiliary[fit_rows]).transform(auxiliary).astype('float32'))
        model, _, _ = fit(x, side, y, fit_rows, None, device, seed, 8, pretrained=state)
        model.eval()
        with torch.inference_mode():
            def embed(indices):
                return np.concatenate([model.encoder(b.to(device)).cpu().numpy()
                                       for b in x[indices].split(128)])
            return embed(train), embed(validation)
    return provide


def replay_candidate(root, out, io, lib, models, name, order, reversed_files=False):
    actions = {}
    for path in sorted(root.glob('test/*.xlsx'), reverse=reversed_files):
        for ident, group in read_workbook(path).groupby('action_id', sort=False):
            if ident in actions:
                raise ValueError('Duplicate action ID')
            e, i = transform(io, group)
            actions[ident] = (e, i, path.stem)
    ids = sorted(actions)
    sample = pd.read_csv(root / 'sample_submission.csv')
    if len(ids) != 348 or sorted(sample.action_id) != ids:
        raise ValueError('Test IDs differ from sample')
    e, i, groups = zip(*(actions[key] for key in ids))
    files = np.array(groups)
    blocks = dict(lib.features(np.stack(e), np.stack(i), files, 'ch'), g=files)
    extra = np.stack([specialist_features(a, b) for a, b in zip(e, i)])
    pairs = [tuple(CLASSES.index(c) for c in pair) for pair in PAIRS]
    all_p = []
    for ((base, specialists), weights) in models:
        p = predict(lib, base, blocks)[:, order]
        x = np.c_[lib.matrix(blocks, base[0]), extra]
        binary = [m.predict_proba(x)[:, 1] for m in specialists]
        weights = {'pinch_rest': (weights[0], 0.), 'point_thumb': (0., weights[1]),
                   'both': weights}[name]
        all_p.append(combine(p, binary, pairs, weights))
    return pd.DataFrame(np.mean(all_p, axis=0), index=ids).loc[sample.action_id]


def run(args):
    root, output = Path(args.data), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    revision, io, lib = load_reference(Path(args.source))
    meta = pd.read_csv(args.baseline).reset_index(drop=True)
    if meta.recording.eq('train_23').any() or meta.groupby('recording').fold.nunique().max() != 1:
        raise ValueError('Invalid recording folds or excluded recording present')
    order = [lib.CLASSES.index(c) for c in CLASSES]
    g, f, center_flag = (meta[k].to_numpy() for k in ('recording', 'fold', 'center'))
    centered = np.flatnonzero(center_flag)
    old = meta.loc[center_flag, CLASSES].to_numpy().argmax(1)
    y = meta.gesture.map({c: i for i, c in enumerate(lib.CLASSES)}).to_numpy(int)
    bouts = meta.groupby(['recording', 'bout'], sort=True).indices
    e, i, extra = raw_inputs(root, meta, io)
    if args.embeddings:
        with np.load(args.embeddings) as cached:
            expected = hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest()
            if str(cached['manifest_sha256'].item()) != expected:
                raise ValueError('Embedding cache does not match the frozen manifest')
            representation = cached['embeddings']
            if len(representation) != len(meta) or not np.isfinite(representation).all():
                raise ValueError('Invalid embedding rows')
            extra = np.c_[extra, representation]
    provider = None
    if args.epn_weights:
        provider = epn_finetuned_provider(meta, args.waveform_cache, args.epn_weights)
    if args.ablation:
        result = {}
        for view in ('single_action', 'amplitude', 'alignment', 'reference'):
            feature_library = feature_view(lib, view)
            blocks = blocks_for_seed(feature_library, e, i, g, y, centered, bouts, 42)
            target, candidates, _ = scores_for_seed(feature_library, blocks, g, y, f,
                                                      extra, 42, False, order)
            p = candidates['reference']
            result[view] = measures(target, p, p.argmax(1), g[centered], old)
            (output / 'metrics.json').write_text(json.dumps(result, indent=2))
        return
    reports = {}
    for seed in args.seeds:
        blocks = blocks_for_seed(lib, e, i, g, y, centered, bouts, seed)
        target, candidates, bundles = scores_for_seed(lib, blocks, g, y, f, extra, seed,
                                                      not args.confirm_only, order, provider)
        reference = candidates['reference'].argmax(1)
        reports[str(seed)] = {}
        for name, p in candidates.items():
            frame = meta.loc[center_flag, ['recording', 'bout', 'gesture', 'start', 'fold']].reset_index(drop=True)
            frame.join(pd.DataFrame(p, columns=CLASSES)).to_csv(output / f'oof_{seed}_{name}.csv', index=False)
            reports[str(seed)][name] = measures(target, p, p.argmax(1), g[centered],
                                                old if name == 'reference' else reference)
        if not args.confirm_only and not (args.embeddings or args.epn_weights):
            joblib.dump(bundles, output / f'bundle_{seed}.joblib', compress=1)
        (output / 'metrics.json').write_text(json.dumps(dict(revision=revision, seeds=reports), indent=2))
    names = next(iter(reports.values()))
    summary = {name: {k: float(np.mean([s[name][k] for s in reports.values()]))
                      for k in ('macro_f1', 'median_recording_f1')} for name in names}
    for name in names:
        class_scores = []
        for seed_scores in reports.values():
            recall = seed_scores[name]['class_recall']['pinch']
            precision = seed_scores[name]['class_precision']['pinch']
            class_scores.append(2 * recall * precision / max(recall + precision, 1e-12))
        summary[name]['pinch_f1'] = float(np.mean(class_scores))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if args.confirm_only or args.embeddings or args.epn_weights:
        return
    qualified = [n for n in summary if n != 'reference' and len(set(args.seeds)) >= 3
                 and summary[n]['macro_f1'] >= summary['reference']['macro_f1'] + .01
                 and summary[n]['median_recording_f1'] > summary['reference']['median_recording_f1']
                 and (n == 'point_thumb' or summary[n]['pinch_f1'] > summary['reference']['pinch_f1'])]
    if qualified:
        winner = max(qualified, key=lambda name: summary[name]['macro_f1'])
        models = [fold for seed in args.seeds for fold in joblib.load(output / f'bundle_{seed}.joblib')]
        first = replay_candidate(root, output, io, lib, models, winner, order)
        second = replay_candidate(root, output, io, lib, models, winner, order, reversed_files=True)
        np.testing.assert_allclose(first, second, atol=1e-5, rtol=0)
        decision = first.to_numpy().argmax(1)
        np.testing.assert_array_equal(decision, second.to_numpy().argmax(1))
        submission = output / 'verified_submission.csv'
        pd.DataFrame({'action_id': first.index, 'gesture': np.array(CLASSES)[decision]}).to_csv(submission, index=False)
        (output / 'verification.json').write_text(json.dumps(dict(
            candidate=winner, rows=348, sha256=hashlib.sha256(submission.read_bytes()).hexdigest())))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data')
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--baseline', default='runs/aura-recording-held-out-experiments-v3/experiment/oof_baseline.csv')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--confirm-only', action='store_true')
    p.add_argument('--ablation', action='store_true')
    p.add_argument('--embeddings', help='Research-only frozen representation cache in manifest row order')
    p.add_argument('--epn-weights', help='Independent EPN encoder to fine-tune inside each split')
    p.add_argument('--waveform-cache', help='Aura input.npz produced by v4_transfer.py')
    args = p.parse_args()
    if args.epn_weights and (not args.waveform_cache or args.embeddings):
        p.error('--epn-weights requires --waveform-cache and is a separate comparison from --embeddings')
    run(args)
