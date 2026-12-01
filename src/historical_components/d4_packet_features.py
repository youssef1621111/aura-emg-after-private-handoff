"""D4 wavelet-packet features for centered (n, 256, 14) sensor windows.

Channels should be ordered as eight EMG channels followed by six IMU channels.
The caller is responsible for any permitted sensor-only normalization.
"""
from __future__ import annotations

import numpy as np

LOW = np.asarray(
    [0.2303778133088964, 0.7148465705529154, 0.6308807679298587,
     -0.0279837694168599, -0.1870348117188811, 0.0308413818355607,
     0.0328830116668852, -0.0105974017850690],
    dtype=np.float32,
)
HIGH = ((-1.0) ** np.arange(len(LOW))) * LOW[::-1]


def _split_packet(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = x.shape[1]
    if t % 2:
        raise ValueError("Wavelet packet input lengths must be even at every level")
    padded = np.pad(x, ((0, 0), (3, 4), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 8, axis=1)[:, ::2]
    windows = windows[:, : t // 2]
    lo = np.einsum("ntck,k->ntc", windows, LOW, optimize=True)
    hi = np.einsum("ntck,k->ntc", windows, HIGH, optimize=True)
    return lo, hi


def d4_packet_features(signals: np.ndarray, levels: int = 4) -> np.ndarray:
    """Return 2,016 D4 packet features for each 256-sample, 14-channel window."""
    x = np.asarray(signals, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (256, 14):
        raise ValueError("signals must have shape (n, 256, 14)")
    if levels != 4:
        raise ValueError("This implementation and documented feature count use four levels")
    nodes = {"": x}
    blocks: list[np.ndarray] = []
    for depth in range(1, levels + 1):
        nxt: dict[str, np.ndarray] = {}
        for path, z in nodes.items():
            lo, hi = _split_packet(z)
            nxt[path + "L"] = lo
            nxt[path + "H"] = hi
        nodes = nxt
        vals = list(nodes.values())
        energy = np.stack([np.mean(z.astype(np.float64) ** 2, axis=1) for z in vals], axis=1)
        absmean = np.stack([np.log1p(np.mean(np.abs(z), axis=1)) for z in vals], axis=1)
        relative = energy / (energy.sum(axis=1, keepdims=True) + 1e-10)
        entropy = []
        temporal = []
        for z in vals:
            power = z.astype(np.float64) ** 2
            mass = power / (power.sum(axis=1, keepdims=True) + 1e-12)
            entropy.append(-np.sum(mass * np.log(mass + 1e-12), axis=1)
                           / np.log(max(z.shape[1], 2)))
            cut = max(1, z.shape[1] // 2)
            early = np.mean(power[:, :cut], axis=1)
            late = np.mean(power[:, cut:], axis=1)
            temporal.append(np.log((early + 1e-10) / (late + 1e-10)))
        ent = np.stack(entropy, axis=1)
        blocks.extend([np.log1p(energy).reshape(len(x), -1),
                       absmean.reshape(len(x), -1),
                       relative.reshape(len(x), -1),
                       ent.reshape(len(x), -1)])
        if depth >= 3:
            blocks.append(np.stack(temporal, axis=1).reshape(len(x), -1))
    features = np.concatenate(blocks, axis=1).astype(np.float32)
    if features.shape[1] != 2016:
        raise RuntimeError(f"Expected 2,016 features, got {features.shape[1]}")
    return features
