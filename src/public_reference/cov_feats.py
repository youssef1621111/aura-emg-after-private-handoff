"""Riemannian covariance features with an explicit, asserted channel-scaling contract.

All arrays are (n, T, C).  `scale_tc` divides each file's channels by that channel's median window
standard deviation, which removes per-participant electrode-gain differences (up to 2400x between
test files) while preserving within-file amplitude differences (rest vs. contraction).
"""
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt

FS = 256 / 1.4


def scale_tc(X, files, robust=True, clip=8.0):
    """X (n,T,C) -> per-file, per-channel scaled copy (unit median window std per channel)."""
    assert X.ndim == 3
    n, T, C = X.shape
    out = X.astype(np.float32, copy=True)
    for f in np.unique(files):
        m = files == f
        wstd = X[m].std(1)                        # (n_f, C) window std per channel
        s = (np.median(wstd, axis=0) if robust else wstd.mean(0)) + 1e-6
        out[m] = X[m] / s[None, None, :]
    np.clip(out, -clip, clip, out=out)
    return out


def _sqm_inv(M):
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-12, None)
    return np.einsum('...ij,...j,...kj->...ik', V, 1 / np.sqrt(w), V)


def _logm(M):
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-12, None)
    return np.einsum('...ij,...j,...kj->...ik', V, np.log(w), V)


def _vec(S):
    n, C, _ = S.shape
    iu = np.triu_indices(C)
    out = S[:, iu[0], iu[1]].copy()
    out[:, iu[0] != iu[1]] *= np.sqrt(2)
    return out


def bandpass(X, lo, hi, order=4):
    sos = butter(order, [lo / (FS / 2), min(hi / (FS / 2), 0.99)], btype='band', output='sos')
    return sosfiltfilt(sos, X, axis=1)


BANDS = [(15, 35), (35, 60), (60, 85), (15, 85)]


def cov_feats(X, files, bands=None, recentre=True, trace_norm=True, extra_lf=True,
              prefix='', return_covs=False):
    """X (n,T,C) already channel-scaled.  Returns DataFrame of tangent-space features."""
    bands = bands or BANDS
    out, covs = {}, {}
    blocks = [(b, X, '') for b in bands]
    if extra_lf:
        A = np.abs(X)
        k = 16
        ker = np.ones(k) / k
        A = np.apply_along_axis(lambda v: np.convolve(v, ker, mode='same'), 1, A)
        blocks.append(((0.1, 6.0), A, 'env'))
    for (lo, hi), Zs, pf in blocks:
        Z = bandpass(Zs, lo, hi)
        n, T, C = Z.shape
        S = np.einsum('nti,ntj->nij', Z, Z) / T
        tr = np.trace(S, axis1=1, axis2=2)
        tag = f'{prefix}{pf}{lo:g}_{hi:g}'
        out[f'{tag}_logtr'] = np.log(tr + 1e-12)
        Sn = S / (tr[:, None, None] + 1e-12) if trace_norm else S
        if recentre:
            for f in np.unique(files):
                m = files == f
                W = _sqm_inv(Sn[m].mean(0))[None]
                Sn[m] = W @ Sn[m] @ W.transpose(0, 2, 1)
        L = _logm(Sn)
        V = _vec(L)
        for k in range(V.shape[1]):
            out[f'{tag}_t{k}'] = V[:, k]
        if return_covs:
            covs[tag] = Sn
    df = pd.DataFrame(out).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return (df, covs) if return_covs else df


def build_both(X, files, bands=None, extra_lf=True, trace_norm=True):
    """Concatenate global-reference and per-file-recentred tangent blocks."""
    Fg = cov_feats(X, files, bands, recentre=False, trace_norm=trace_norm, extra_lf=extra_lf)
    Frc = cov_feats(X, files, bands, recentre=True, trace_norm=trace_norm, extra_lf=extra_lf)
    Frc.columns = [c + '_rc' for c in Frc.columns]
    return pd.concat([Fg, Frc], axis=1)
