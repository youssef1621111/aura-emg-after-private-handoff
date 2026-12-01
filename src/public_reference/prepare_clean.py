"""Contiguous guided-only 1.4 s training windows; no annotation as an input feature."""
from pathlib import Path
import numpy as np
import pandas as pd
import aura_io as prep3

def build():
    E,I,Y,G,R,O=[],[],[],[],[],[]
    for path in sorted(Path('cache').glob('train_*.parquet')):
        if path.stem == 'train_23':
            continue
        g=int(path.stem.split('_')[1]); d=pd.read_parquet(path)
        # Boundaries BEFORE filtering: never join across optical/unlabelled transitions.
        boundary=(d.label.ne(d.label.shift()) | d.label_source.ne(d.label_source.shift()))
        runs=boundary.cumsum()
        for rid,b in d.groupby(runs,sort=False):
            if b.label_source.iloc[0]!='guided' or b.label.iloc[0] not in prep3.CLASSES:
                continue
            t=b.t.to_numpy(); dur=t[-1]-t[0]
            if dur < 1.38: continue
            # Include endpoints and middle; start locations only organize augmentation.
            offsets=np.linspace(0,max(0,dur-1.4),max(1,int((dur-1.4)/.35)+2))
            if dur<1.6: offsets=np.array([max(0,(dur-1.4)/2)])
            for off in offsets:
                bb=b[(b.t>=t[0]+off)&(b.t<t[0]+off+1.4)]
                if len(bb)<40 or bb.t.max()-bb.t.min()<1.3: continue
                E.append(prep3.centre(prep3.emg_from_block(bb)))
                I.append(prep3.centre(prep3.imu_from_block(bb)))
                Y.append(prep3.CLASSES.index(b.label.iloc[0]));G.append(g);R.append(rid);O.append(off)
    out=dict(emg=np.stack(E),imu=np.stack(I),y=np.array(Y),subj=np.array(G),run=np.array(R),off=np.array(O))
    print('clean',out['emg'].shape,'classes',np.bincount(out['y']))
    print('unique runs',len(set(zip(G,R))))
    return out

if __name__=='__main__':
    np.savez_compressed('clean2_windows.npz',**build())
