"""Portable sensor-only cache and window I/O. Original code, Apache-2.0."""
from pathlib import Path
import numpy as np
import pandas as pd
EMG=[f'ch{i}' for i in range(1,9)]
IMU=['ax','ay','az','gx','gy','gz']
CLASSES=['rest','fist','open','point','pinch','thumb-up']

def resample_rows(x,n):
    T=x.shape[0]
    if T==n:return x.astype(np.float32)
    idx=np.linspace(0,T-1,n);lo=np.floor(idx).astype(int);hi=np.minimum(lo+1,T-1);w=(idx-lo)[:,None]
    return ((1-w)*x[lo]+w*x[hi]).astype(np.float32)

def emg_from_block(b):return resample_rows(b[EMG].to_numpy(np.float32),256)

def imu_from_block(b):
    sub=b[b.imu_new==1]
    if len(sub)<6:sub=b
    x=sub[IMU].to_numpy(np.float32);t=sub.t.to_numpy(np.float64)
    if t[-1]<=t[0]:t=t[0]+np.arange(len(t))*1e-3
    grid=np.linspace(t[0],t[-1],64)
    return np.stack([np.interp(grid,t,x[:,c]) for c in range(x.shape[1])],1).astype(np.float32)

def centre(x):return x-x.mean(0,keepdims=True)

def prepare(data):
    data=Path(data);Path('cache').mkdir(exist_ok=True)
    for split in ['train','test']:
        for f in sorted((data/split).glob('*.xlsx')):
            if split == 'train' and f.stem == 'train_23':
                continue
            dest=Path('cache')/(f.stem+'.parquet')
            if not dest.exists():
                # Do not cache camera features or other unavailable predictors.
                cols=['t','imu_new']+EMG+IMU+(['label','label_source'] if split=='train' else ['action_id'])
                pd.read_excel(f,usecols=cols).to_parquet(dest)
    ids,E,I,F=[],[],[],[]
    for f in sorted(Path('cache').glob('test_*.parquet')):
        d=pd.read_parquet(f)
        for aid,b in d.groupby('action_id',sort=True):
            ids.append(aid);F.append(f.stem)
            E.append(centre(emg_from_block(b)));I.append(centre(imu_from_block(b)))
    np.savez_compressed('test_windows.npz',ids=np.array(ids),files=np.array(F),emg=np.stack(E),imu=np.stack(I))
    return data/'sample_submission.csv'
