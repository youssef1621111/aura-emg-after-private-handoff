"""Fold-safe one-vs-rest CSP (supervised spatial filter) log-variance features.

Contract
--------
Input ``X`` is always ``(n, T, C)`` EMG already scaled per file / per channel by
``cov_feats.scale_tc`` (unsupervised, test-available).  Every CSP filter is fitted *inside* a
training fold only, using class-mean spatial covariances of the per-file Euclidean-aligned
band-passed signals.  Features for a window are ``log`` band power of each filter output.

Per-file Euclidean alignment (``W_f = M_f^{-1/2}``, ``M_f`` = mean trace-normalised spatial
covariance of that file's windows) is unsupervised and uses only that file's own windows, so it is
legal batch processing at inference time for a new participant.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt

FS = 256 / 1.4
BANDS = [(15, 35), (35, 60), (60, 85), (15, 85)]


def bandpass(X, lo, hi, order=4):
    sos = butter(order, [lo / (FS / 2), min(hi / (FS / 2), 0.99)], btype='band', output='sos')
    return sosfiltfilt(sos, X, axis=1)


def sqm_inv(M):
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-12, None)
    return np.einsum('...ij,...j,...kj->...ik', V, 1 / np.sqrt(w), V)


def band_signals(X, bands=BANDS):
    """dict band -> (n,T,C) band-passed (float32)."""
    return {b: bandpass(X, *b).astype(np.float32) for b in bands}


def file_align(Z, files):
    """Euclidean alignment of each file's band-passed signals.  Z (n,T,C) -> (n,T,C)."""
    out = Z.copy()
    for f in np.unique(files):
        m = files == f
        S = np.einsum('nti,ntj->nij', Z[m], Z[m]) / Z.shape[1]
        S = S / (np.trace(S, axis1=1, axis2=2)[:, None, None] + 1e-12)
        W = sqm_inv(S.mean(0))
        out[m] = Z[m] @ W
    return out


def logvar(Z, filters):
    """Z (n,T,C), filters (C, k) -> (n, k) log mean-square filter output."""
    V = np.einsum('ntc,ck->ntk', Z, filters)          # (n,T,k)
    return np.log((V ** 2).mean(1) + 1e-12)


def fit_csp(Z, y, n_top=2, n_bot=1, classes=(0, 1, 2, 3, 4, 5)):
    """Return (C, k) filter matrix from OVR-CSP on aligned band-passed signals."""
    T = Z.shape[1]
    S = np.einsum('nti,ntj->nij', Z, Z) / T
    S = S / (np.trace(S, axis1=1, axis2=2)[:, None, None] + 1e-12)
    covs = {}
    for c in classes:
        m = y == c
        if m.sum() < 5:
            continue
        covs[c] = S[m].mean(0)
    reg = 1e-3 * np.trace(S.mean(0)) / S.shape[1]
    filters = []
    for c, Rc in covs.items():
        others = [covs[k] for k in covs if k != c]
        Ro = np.mean(others, 0) + reg * np.eye(S.shape[1])
        Rc = Rc + reg * np.eye(S.shape[1])
        w, V = eigh(Rc, Ro)
        order = np.argsort(w)[::-1]
        V = V[:, order]
        for k in range(n_top):
            filters.append(V[:, k])
        for k in range(n_bot):
            filters.append(V[:, -(k + 1)])
    W = np.stack(filters, 1)
    # unit-norm columns (scale is absorbed by the logvar, but keeps numerics sane)
    W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
    return W


def build_band_matrix(Bt, files, bands=BANDS, align=True):
    """Return dict band -> aligned band signals for all windows (aligned per file)."""
    out = {}
    for b in bands:
        Z = Bt[b]
        out[b] = file_align(Z, files) if align else Z
    return out


if __name__ == '__main__':
    # smoke test
    X = np.random.randn(50, 256, 8).astype(np.float32)
    f = np.zeros(50, int)
    Z = band_signals(X, [(15, 35)])[(15, 35)]
    Za = file_align(Z, f)
    W = fit_csp(Za, np.arange(50) % 6)
    print(logvar(Za, W).shape)