"""Multi-scale (sub-window) spatial covariance features.

For each band the window is split in halves / thirds; a trace-normalised spatial covariance is
computed per sub-window, then mapped to the tangent space at a per-file reference (mean covariance
of the same sub-window position over that file's windows, Euclidean alignment).  This adds
within-window temporal structure that the full-window covariance averages away.
"""
import numpy as np, pandas as pd
import cov_feats as cf

BANDS = [(15, 35), (35, 60), (60, 85)]
SPLITS = (2, 3)


def _tangent(S, ref):
    """S (n,C,C) whitened by ref (C,C) then matrix log (tangent vector)."""
    W = cf._sqm_inv(ref)[None]
    Sn = W @ S @ W.transpose(0, 2, 1)
    return cf._vec(cf._logm(Sn))


def build(X, files, bands=BANDS, splits=SPLITS, prefix='ms'):
    """X (n,T,C) channel-scaled EMG -> DataFrame of sub-window tangent features."""
    out = {}
    n, T, C = X.shape
    for lo, hi in bands:
        Z = cf.bandpass(X, lo, hi)
        for k in splits:
            L = T // k
            for j in range(k):
                seg = Z[:, j * L:(j + 1) * L]
                S = np.einsum('nti,ntj->nij', seg, seg) / seg.shape[1]
                tr = np.trace(S, axis1=1, axis2=2)
                Sn = S / (tr[:, None, None] + 1e-12)
                V = np.zeros((n, C * (C + 1) // 2), np.float64)
                for f in np.unique(files):
                    m = files == f
                    ref = Sn[m].mean(0)
                    V[m] = _tangent(Sn[m], ref)
                tag = f'{prefix}{lo}_{hi}_k{k}_{j}'
                for c in range(V.shape[1]):
                    out[f'{tag}_t{c}'] = V[:, c]
    df = pd.DataFrame(out).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


if __name__ == '__main__':
    import time
    t0 = time.time()
    tr = np.load('/workspace/train_windows.npz', allow_pickle=True)
    te = np.load('/workspace/test_windows.npz', allow_pickle=True)
    Etr = cf.scale_tc(tr['emg'], tr['subj'])
    Ete = cf.scale_tc(te['emg'], te['files'])
    Ftr = build(Etr, tr['subj'])
    Fte = build(Ete, te['files'])
    print('ms', Ftr.shape, Fte.shape, round(time.time() - t0), flush=True)
    Ftr.to_parquet('/workspace/ms_train.parquet')
    Fte.to_parquet('/workspace/ms_test.parquet')