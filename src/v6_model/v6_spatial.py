"""Recording-held-out EMG experiments and reproducible spatial inference."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import uniform_filter1d

from v4_features import CLASSES
from v4_reference import load_reference, materialize, test_predictions
from v4_train import measures
from v5_specialists import blocks_for_seed, feature_view, scores_for_seed

SEEDS = (42, 43, 44)
KEYS = ['recording', 'bout', 'gesture', 'start', 'fold']
FS = 256 / 1.4
BASELINE = 'runs/aura-recording-held-out-experiments-v3/experiment/oof_baseline.csv'
VIEWS = ('alignment', 'partial', 'single_action', 'envelope', 'geometry',
         'detrend', 'subbands', 'emg_only', 'imu_only')


def activation(e):
    result = []
    for seconds in (.05, .1, .2):
        rms = np.sqrt(np.maximum(uniform_filter1d(e.astype('float64') ** 2,
                                                  round(seconds * FS), axis=1), 0))
        energy = np.mean(rms ** 2, axis=1)
        result.extend((np.log1p(rms.max(1)), np.log1p(np.median(rms, axis=1)),
                       np.log((rms.max(1) + 1e-6) / (np.median(rms, axis=1) + 1e-6)),
                       energy / np.maximum(energy.sum(1, keepdims=True), 1e-12)))
    result.append(np.log1p(np.abs(np.diff(e, axis=1)).mean(1)))
    return np.column_stack(result)


def covariance(z):
    return np.einsum('nti,ntj->nij', z, z) / z.shape[1]


def trace_normalize(s):
    return s / np.maximum(np.trace(s, axis1=1, axis2=2)[:, None, None], 1e-12)


def whiten(s, groups, strength, inv):
    result = np.empty_like(s)
    for group in np.unique(groups):
        keep = groups == group
        reference = s[keep].mean(0)
        neutral = np.eye(s.shape[1]) * np.trace(reference) / s.shape[1]
        w = inv(strength * reference + (1 - strength) * neutral)
        result[keep] = w @ s[keep] @ w.T
    return result


def spatial_library(lib, view):
    base = feature_view(lib, view if view == 'single_action' else 'alignment')
    if view in ('alignment', 'single_action'):
        return base
    cf = lib.cf

    def features(e, i, g, mode):
        if view == 'imu_only':
            from v4_features import describe
            return {'H': np.stack([describe(x) for x in i])}
        if view == 'emg_only':
            i = np.zeros_like(i)
        if view == 'detrend':
            e = signal.detrend(e, axis=1)
        if view not in ('partial', 'subbands'):
            result = base.features(e, i, g, mode)
            if view == 'envelope':
                result['H'] = np.c_[result['H'], activation(e), activation(cf.scale_tc(e, g))]
            if view == 'geometry':
                scaled = cf.scale_tc(e, g)
                s = trace_normalize(covariance(scaled))
                shrunk = .9 * s + .1 * np.eye(e.shape[-1]) / e.shape[-1]
                relative = np.diagonal(s, axis1=1, axis2=2)
                adjacent = np.roll(scaled, 1, axis=2) - scaled
                result['H'] = np.c_[result['H'], cf._vec(cf._logm(shrunk)), relative,
                                     np.log1p(np.mean(adjacent ** 2, axis=1))]
            return result
        scaled = cf.scale_tc(e, g)
        bands = cf.BANDS if view == 'partial' else [(15, 40), (40, 75)]
        strength = .5 if view == 'partial' else 1.
        r = cf.cov_feats(scaled, g, bands=bands, recentre=False, trace_norm=False).to_numpy()
        _, raw = cf.cov_feats(scaled, g, bands=bands, recentre=False, trace_norm=False,
                              return_covs=True)
        full = []
        for s in raw.values():
            full.extend((np.log(np.trace(s, axis1=1, axis2=2) + 1e-12)[:, None],
                         cf._vec(cf._logm(whiten(s, g, strength, cf._sqm_inv)))))
        sub, csp = [], []
        for band, z in lib.cs.band_signals(scaled, bands).items():
            s = covariance(z)
            unit = trace_normalize(s)
            csp.append(whiten(unit, g, strength, cf._sqm_inv) *
                       np.maximum(np.trace(s, axis1=1, axis2=2), 1e-12)[:, None, None])
            if band in lib.cov_ms.BANDS or view == 'subbands':
                for splits in (2, 3):
                    size = z.shape[1] // splits
                    for j in range(splits):
                        s = trace_normalize(covariance(z[:, j * size:(j + 1) * size]))
                        sub.append(cf._vec(cf._logm(whiten(s, g, strength, cf._sqm_inv))))
        return dict(H=lib.feats3.build(e, i).to_numpy('float32'), R=np.c_[r, *full],
                    M=np.column_stack(sub), C=np.stack(csp, axis=1))

    if view == 'imu_only':
        return SimpleNamespace(features=features, matrix=lambda d, _: d['H'],
                               fit_csp_cov=lambda *_: None, CLASSES=lib.CLASSES,
                               subset=lib.subset)
    return SimpleNamespace(**{**vars(base), 'features': features})


def manifest(path):
    meta = pd.read_csv(path).reset_index(drop=True)
    if (meta.recording.eq('train_23').any() or
            meta.groupby('recording').fold.nunique().max() != 1 or
            meta.groupby(['recording', 'bout']).center.sum().ne(1).any()):
        raise ValueError('Manifest violates recording or bout isolation')
    return meta


def audit_errors(out, frame, e, i, p):
    """Compare low-intensity errors within each recording, using only held-out labels."""
    result = frame.copy()
    result['prediction'] = np.asarray(CLASSES)[p.argmax(1)]
    rms = np.sqrt(np.mean(e.astype('float64') ** 2, axis=1))
    energy = rms ** 2
    relative = energy / np.maximum(energy.sum(1, keepdims=True), 1e-12)
    result['emg_rms'] = np.median(rms, axis=1)
    result['dominant_channel_fraction'] = relative.max(1)
    result['imu_gyro_rms'] = np.sqrt(np.mean(i[:, :, 3:] ** 2, axis=(1, 2)))
    result['envelope_peak_ratio'] = np.exp(activation(e)[:, 16:24]).mean(1)
    result['covariance_largest_fraction'] = np.linalg.eigvalsh(trace_normalize(covariance(e)))[:, -1]
    for channel in range(8):
        result[f'channel_{channel + 1}_energy_fraction'] = relative[:, channel]
    result['peak_time_fraction'] = uniform_filter1d(np.mean(e ** 2, axis=2), 18, axis=1).argmax(1) / e.shape[1]
    result['recording_relative_emg_rms'] = result.emg_rms / result.groupby('recording').emg_rms.transform('median').clip(lower=1e-12)
    result.to_csv(out / 'action_errors.csv', index=False)

    masks = {'pinch_correct': result.gesture.eq('pinch') & result.prediction.eq('pinch'),
             'pinch_to_rest': result.gesture.eq('pinch') & result.prediction.eq('rest'),
             'rest_correct': result.gesture.eq('rest') & result.prediction.eq('rest')}
    columns = list(result.columns[6:])
    rows = []
    for group in ['all', *sorted(result.recording.unique())]:
        for condition, mask in masks.items():
            selected = result[mask & (True if group == 'all' else result.recording.eq(group))]
            rows.append(dict(recording=group, condition=condition, actions=len(selected),
                             **selected[columns].median().to_dict()))
    pd.DataFrame(rows).to_csv(out / 'error_summary.csv', index=False)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    selected_groups = ('train_13', 'train_5', 'train_24', 'train_9')
    fig, axes = plt.subplots(len(selected_groups), len(masks), figsize=(11, 9), sharex=True)
    for row, group in enumerate(selected_groups):
        keep = result.recording.eq(group)
        norm = max(np.median(rms[keep]), 1e-12)
        for col, (condition, mask) in enumerate(masks.items()):
            axis = axes[row, col]
            selected = (keep & mask).to_numpy()
            if selected.any():
                envelopes = np.sqrt(np.maximum(uniform_filter1d(e[selected].astype('float64') ** 2, 18, axis=1), 0))
                axis.plot(np.arange(e.shape[1]) / FS, np.median(envelopes, axis=0) / norm,
                          linewidth=.85)
            axis.set_title(f'{group} · {condition.replace("_", " ")} ({selected.sum()})', fontsize=9)
    fig.supxlabel('Seconds within action')
    fig.supylabel('Channel RMS envelope / recording median RMS')
    fig.tight_layout()
    fig.savefig(out / 'pinch_rest_envelopes.png', dpi=160)
    plt.close(fig)


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    revision, io, lib = load_reference(Path(args.source))
    meta = manifest(args.baseline)
    fields = meta.loc[meta.center, KEYS].reset_index(drop=True)
    groups, folds = meta.recording.to_numpy(), meta.fold.to_numpy()
    centers = np.flatnonzero(meta.center)
    bouts = meta.groupby(['recording', 'bout'], sort=True).indices
    labels = meta.gesture.map({label: n for n, label in enumerate(lib.CLASSES)}).to_numpy(int)
    order = [lib.CLASSES.index(label) for label in CLASSES]
    cache = out / 'waveforms.npz'
    key = hashlib.sha256(Path(args.baseline).read_bytes() + revision.encode()).hexdigest()
    if cache.exists():
        with np.load(cache) as saved:
            if saved['key'].item() != key:
                raise ValueError('Cache manifest or source revision changed')
            e, i = saved['emg'], saved['imu']
    else:
        e, i = materialize(Path(args.data), meta, io)
        np.savez_compressed(cache, key=key, emg=e, imu=i)
    views = args.views
    metrics_path = out / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if args.resume and metrics_path.exists() else {}
    candidates = {}
    for view in views:
        prior = metrics.get(view, {})
        if args.resume and set(prior) == {str(seed) for seed in args.seeds}:
            gain = np.mean([r['macro_f1'] - r['reference_macro_f1'] for r in prior.values()])
            median = np.mean([r['median_recording_f1'] - r['reference_median_recording_f1'] for r in prior.values()])
            needs_bundle = view == 'single_action' or (gain >= .010 and median > 0)
            if not needs_bundle or (out / f'{view}.joblib').exists():
                continue
        feature_lib = spatial_library(lib, view)
        metrics[view], candidates[view] = {}, []
        for seed in args.seeds:
            reference = pd.read_csv(Path(args.reference) / f'oof_{seed}_reference.csv')
            pd.testing.assert_frame_equal(reference[KEYS], fields, check_exact=False)
            reference_p = reference[CLASSES].to_numpy()
            reference_guess = reference_p.argmax(1)
            y, predictions, bundles = scores_for_seed(
                feature_lib, blocks_for_seed(feature_lib, e, i, groups, labels, centers, bouts, seed),
                groups, labels, folds, None, seed, False, order)
            p = predictions['reference']
            candidates[view].extend(model for ((model, _), _) in bundles)
            fields.join(pd.DataFrame(p, columns=CLASSES)).to_csv(out / f'oof_{seed}_{view}.csv', index=False)
            report = measures(y, p, p.argmax(1), groups[centers], reference_guess)
            control = measures(y, reference_p, reference_guess, groups[centers], reference_guess)
            report['reference_macro_f1'] = control['macro_f1']
            report['reference_median_recording_f1'] = control['median_recording_f1']
            report['recording_delta'] = {g: v - control['recording_f1'][g] for g, v in report['recording_f1'].items()}
            metrics[view][seed] = report
            print(view, seed, report['macro_f1'], report['median_recording_f1'], flush=True)
            (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
            if view == 'alignment' and seed == 42:
                audit_errors(out, fields, e[centers], i[centers], p)
        models = candidates.pop(view)
        gain = np.mean([r['macro_f1'] - r['reference_macro_f1'] for r in metrics[view].values()])
        median_gain = np.mean([r['median_recording_f1'] - r['reference_median_recording_f1']
                               for r in metrics[view].values()])
        if view == 'single_action' or (gain >= .010 and median_gain > 0):
            path = out / f'{view}.joblib'
            tmp = path.with_suffix('.joblib.partial')
            joblib.dump(dict(view=view, revision=revision, models=models, classes=CLASSES),
                        tmp, compress=1)
            tmp.replace(path)
    summary = {}
    for view, reports in metrics.items():
        avg = lambda key: float(np.mean([report[key] for report in reports.values()]))
        summary[view] = dict(macro_f1=avg('macro_f1'), gain=avg('macro_f1') - avg('reference_macro_f1'),
                             median_gain=avg('median_recording_f1') - avg('reference_median_recording_f1'),
                             worst_recording_f1=avg('worst_recording_f1'))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))


def verify(args):
    out = Path(args.output)
    bundle = joblib.load(out / f'{args.verify}.joblib')
    revision, io, lib = load_reference(Path(args.source))
    if bundle['revision'] != revision or bundle['classes'] != CLASSES:
        raise ValueError('Bundle source or classes differ')
    feature_lib = spatial_library(lib, bundle['view'])
    order = [lib.CLASSES.index(label) for label in CLASSES]
    frames = [test_predictions(Path(args.data), io, feature_lib, bundle['models'], order, reverse=rev)
              for rev in (False, True)]
    p, replay = frames[0], frames[1].loc[frames[0].index]
    np.testing.assert_allclose(p, replay, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(p.to_numpy().argmax(1), replay.to_numpy().argmax(1))
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    path = out / f'verified_{args.verify}.csv'
    pd.DataFrame({'action_id': p.index, 'gesture': np.asarray(CLASSES)[p.to_numpy().argmax(1)]}).to_csv(path, index=False)
    (out / f'verification_{args.verify}.json').write_text(json.dumps(dict(
        rows=len(p), source=revision, view=args.verify, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        max_replay_delta=float(np.abs(p - replay).to_numpy().max())), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data')
    parser.add_argument('--source', required=True)
    parser.add_argument('--baseline', default=BASELINE)
    parser.add_argument('--reference', default='runs/v5_confirmation/confirmation')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', type=int, choices=SEEDS, nargs='+', default=SEEDS)
    parser.add_argument('--views', nargs='+', choices=VIEWS, default=VIEWS)
    parser.add_argument('--verify', choices=VIEWS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    (verify if args.verify else run)(args)
