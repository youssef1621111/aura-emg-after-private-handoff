"""Distribution-matched, recording-disjoint covariance/CSP EMG ensemble.

Copyright 2026. Original code, Apache-2.0.
Uses no external datasets, hidden labels, IDs as features or protocol reconstruction.
Run after prepare_clean.py; see --help. Reuses our original covariance/handcrafted modules.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,norm
from scipy.special import softmax
from scipy.linalg import eigh
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import f1_score
import joblib
import feats3, cov_feats as cf, cov_ms, csp_feats as cs

VERSION='batch-csp-2026-11-20-v2'
PREFIX='b2'
CLASSES=['rest','fist','open','point','pinch','thumb-up']

def ranknorm(X, groups):
    X=np.nan_to_num(X).astype('float32');out=np.zeros_like(X)
    for g in np.unique(groups):
        m=groups==g;out[m]=norm.ppf(rankdata(X[m],axis=0)/(m.sum()+1))
    return out

def draw_indices(z,seed):
    rng=np.random.RandomState(seed)
    keys=np.stack([z['subj'],z['run']],1)
    _,iv=np.unique(keys,axis=0,return_inverse=True)
    return np.array([rng.choice(np.flatnonzero(iv==i)) for i in range(iv.max()+1)])

def scaled(E,G,view):
    if view=='ch':return cf.scale_tc(E,G)
    out=E.copy()
    for g in np.unique(G):
        m=G==g;out[m]/=(np.median(E[m].std(2),axis=0)[None,:,None]+1e-6)
    return out

def features(E,I,G,view):
    H=feats3.build(E,I).to_numpy('float32')
    Z=scaled(E,G,view)
    R=cf.build_both(Z,G,trace_norm=(view=='tn')).to_numpy('float32')
    M=cov_ms.build(Z,G).to_numpy('float32')
    cov=[]
    for b in cs.BANDS:
        B=cs.file_align(cs.band_signals(Z,[b])[b],G)
        cov.append(np.einsum('nti,ntj->nij',B,B)/B.shape[1])
    return dict(H=ranknorm(H,G),R=ranknorm(R,G),M=ranknorm(M,G),C=np.stack(cov,1))

def make_cache(ndraw=3):
    z=np.load('clean2_windows.npz');te=np.load('test_windows.npz')
    for v in ['ch','tn']:
        blocks=[]
        for seed in range(ndraw):
            p=Path(f'{PREFIX}_{v}_{seed}.npz')
            if not p.exists():
                ix=draw_indices(z,100+seed)
                F=features(z['emg'][ix],z['imu'][ix],z['subj'][ix],v)
                np.savez_compressed(p,**F,y=z['y'][ix],g=z['subj'][ix],idx=ix)
                print(p,'created',flush=True)
        p=Path(f'{PREFIX}_{v}_test.npz')
        if not p.exists():
            F=features(te['emg'],te['imu'],te['files'],v)
            np.savez_compressed(p,**F,g=te['files'],ids=te['ids'])
    # Completely independent crop seed for strict held-out batches.
    for v in ['ch','tn']:
        for seed in [777,888]:
            p=Path(f'{PREFIX}_{v}_val{seed}.npz')
            if p.exists():continue
            ix=draw_indices(z,seed)
            F=features(z['emg'][ix],z['imu'][ix],z['subj'][ix],v)
            np.savez_compressed(p,**F,y=z['y'][ix],g=z['subj'][ix],idx=ix)

def loadtrain(view,ndraw):
    a=[dict(np.load(f'{PREFIX}_{view}_{j}.npz')) for j in range(ndraw)]
    out={k:np.concatenate([x[k] for x in a]) for k in a[0]}
    out['batch']=np.concatenate([x['g']+j*100 for j,x in enumerate(a)])
    return out

def fit_csp_cov(C,y):
    # Only outer-training labels enter here. Covariance is already file-aligned.
    C=C/(np.trace(C,axis1=-2,axis2=-1)[...,None,None]+1e-12)
    W=[]
    for b in range(C.shape[1]):
        cc=[C[y==c,b].mean(0) for c in range(6)]
        reg=1e-3*np.trace(C[:,b].mean(0))/8
        ws=[]
        for c in range(6):
            _,vec=eigh(cc[c]+reg*np.eye(8),np.mean([cc[k] for k in range(6) if k!=c],0)+reg*np.eye(8))
            vec=vec[:,[-1,-2,0]];vec/=np.linalg.norm(vec,axis=0)
            ws.append(vec)
        W.append(np.concatenate(ws,1))
    return W

def csp_transform(C,W,G):
    F=np.concatenate([np.log(np.einsum('ik,nij,jk->nk',w,C[:,b],w)+1e-12) for b,w in enumerate(W)],1)
    return ranknorm(F,G)

def matrix(d,W,ms=True,csp=True):
    blocks=[d['H'],d['R']]
    if csp:blocks.append(csp_transform(d['C'],W,d.get('batch',d['g'])))
    if ms:blocks.append(d['M'])
    return np.concatenate(blocks,1)

def model(name):
    if name.startswith('svc'):
        calibrated=name.endswith('p')
        c=float(name[3:-1] if calibrated else name[3:])
        return make_pipeline(StandardScaler(),SVC(C=c,cache_size=1000,probability=calibrated,random_state=42))
    if name=='lda':return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage=.05))
    if name=='lgb':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=350,learning_rate=.05,num_leaves=15,min_child_samples=30,
            colsample_bytree=.35,subsample=.8,subsample_freq=1,reg_lambda=2,random_state=42,verbose=-1,n_jobs=4)
    raise ValueError(name)

def prob(m,X):
    return m.predict_proba(X) if hasattr(m,'predict_proba') else softmax(m.decision_function(X),axis=1)

def subset(d,idx):return {k:v[idx] for k,v in d.items()}

def validate(ndraw=3,seed=777,nfold=7,configs=None):
    configs=configs or [('ch','svc4',True,True),('tn','svc4',True,True),('ch','lda',True,True),('ch','lgb',True,True),('ch','svc4',True,False)]
    for view,name,ms,csp in configs:
        tag=f'{PREFIX}_{view}_{name}_m{int(ms)}_c{int(csp)}_d{ndraw}_s{seed}_f{nfold}'
        dest=Path(f'cv_{tag}.npz')
        if dest.exists():continue
        d=loadtrain(view,ndraw);val=dict(np.load(f'{PREFIX}_{view}_val{seed}.npz'))
        P=np.zeros((len(val['y']),6));t=time.time()
        for fold,(it,iv) in enumerate(GroupKFold(nfold).split(val['y'],val['y'],val['g'])):
            held=np.unique(val['g'][iv]); tr=~np.isin(d['g'],held)
            dt=subset(d,tr);dv=subset(val,iv)
            assert not set(dt['g']) & set(dv['g'])
            W=fit_csp_cov(dt['C'],dt['y']) if csp else None
            X=matrix(dt,W,ms,csp);Xt=matrix(dv,W,ms,csp)
            m=model(name);m.fit(X,dt['y']);P[iv]=prob(m,Xt)
            print(tag,fold,round(f1_score(dv['y'],P[iv].argmax(1),average='macro'),4),round(time.time()-t),flush=True)
        score=f1_score(val['y'],P.argmax(1),average='macro')
        print('RESULT',tag,score,flush=True)
        np.savez_compressed(dest,P=P,y=val['y'],g=val['g'],score=score)

def predict(ndraw=3,configs=None):
    configs=configs or [('ch','svc4',True,True),('tn','svc4',True,True),('ch','lda',True,True),('ch','lgb',True,True)]
    for view,name,ms,csp in configs:
        tag=f'{PREFIX}_{view}_{name}_m{int(ms)}_c{int(csp)}_d{ndraw}'
        dest=Path(f'pred_{tag}.npz')
        if dest.exists():continue
        d=loadtrain(view,ndraw);te=dict(np.load(f'{PREFIX}_{view}_test.npz'))
        W=fit_csp_cov(d['C'],d['y']) if csp else None
        X=matrix(d,W,ms,csp);Xt=matrix(te,W,ms,csp)
        m=model(name);m.fit(X,d['y']);P=prob(m,Xt)
        joblib.dump(dict(version=VERSION,model=m,csp=W,config=(view,name,ms,csp),ndraw=ndraw),f'model_{tag}.joblib',compress=3)
        np.savez_compressed(dest,P=P,ids=te['ids'])
        print('fit',tag,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cache','cv','predict']);p.add_argument('--draws',type=int,default=3)
    p.add_argument('--seed',type=int,default=777);p.add_argument('--folds',type=int,default=7)
    a=p.parse_args()
    if a.mode=='cache':make_cache(a.draws)
    elif a.mode=='cv':validate(a.draws,a.seed,a.folds)
    else:predict(a.draws)
