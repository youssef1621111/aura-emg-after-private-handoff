"""Sensor-only representations used by Aura v4 training and inference."""
import numpy as np
import pandas as pd
from scipy import signal

EMG = [f'ch{i}' for i in range(1, 9)]
IMU = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
CLASSES = ['fist', 'open', 'pinch', 'point', 'rest', 'thumb-up']
RATE = 256 / 1.4


def read_workbook(path):
    try:
        return pd.read_excel(path, engine='calamine')
    except ImportError:
        return pd.read_excel(path)


def resample_modality(frame, columns, flag):
    fresh = frame.loc[frame[flag].eq(1), columns]
    if len(fresh) < 2:
        return np.zeros((256, len(columns)))
    array = fresh.replace([np.inf, -np.inf], np.nan).interpolate(
        limit_direction='both').fillna(0).to_numpy(dtype=float)
    return signal.resample(array - array.mean(axis=0), 256, axis=0)


def covariance(array):
    centered = array - array.mean(axis=0)
    cov = centered.T @ centered / len(array)
    trace = np.trace(cov)
    if trace > 0:
        cov /= trace
    else:
        cov = np.eye(cov.shape[0]) / cov.shape[0]
    return .9 * cov + .1 * np.eye(cov.shape[0]) / cov.shape[0]


def matrix_log_features(cov):
    eig, basis = np.linalg.eigh(cov)
    log = (basis * np.log(np.maximum(eig, 1e-12))) @ basis.T
    row, col = np.triu_indices(len(cov))
    return log[row, col] * np.where(row == col, 1, np.sqrt(2))


def describe(array):
    rms = np.sqrt(np.mean(array**2, axis=0))
    fraction = rms**2 / max(np.sum(rms**2), 1e-12)
    return np.concatenate((np.log1p(rms), fraction, np.sort(fraction),
                           np.log1p(np.abs(np.diff(array, axis=0)).mean(axis=0))))


def action_features(frame):
    e = resample_modality(frame, EMG, 'emg_new')
    m = resample_modality(frame, IMU, 'imu_new')
    imu = np.column_stack((m, np.linalg.norm(m[:, :3], axis=1), np.linalg.norm(m[:, 3:], axis=1)))
    base = [describe(e), describe(imu)]
    where, power = signal.welch(e, fs=RATE, nperseg=128, axis=0)
    total = power.sum(axis=0)
    for lo, hi in ((0, 20), (20, 45), (45, 55), (55, 75), (75, RATE / 2 + 1)):
        base.append(power[(where >= lo) & (where < hi)].sum(axis=0) / np.maximum(total, 1e-12))
    for duration in (.05, .1, .2):
        width = round(RATE * duration)
        envelope = signal.convolve(np.abs(e), np.ones((width, 1)) / width, mode='valid')
        base.extend((np.log1p(envelope.max(axis=0)), np.log1p(envelope.std(axis=0))))
    for block in np.array_split(imu, 4):
        base.append(describe(block))
    matrices = [covariance(a) for s in (e, m) for a in (s, s[:128], s[128:])]
    return (np.concatenate(base), np.concatenate([matrix_log_features(c) for c in matrices]),
            matrices[0])
