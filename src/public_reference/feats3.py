"""Feature extraction v3: HP/LF EMG decomposition, Hudgins TD, spectral, spatial-harmonic, IMU."""
import numpy as np, pandas as pd

N_EMG=256; N_IMU=64; DUR=1.4
FS_E=N_EMG/DUR; FS_I=N_IMU/DUR

def _pack(name, arr):
    a=arr
    while a.ndim>2: a=a.reshape(a.shape[0],-1)
    if a.ndim==1: a=a[:,None]
    return {f'{name}^{k}': a[:,k].astype(np.float32) for k in range(a.shape[1])}

def _movavg(x, w):
    """centred moving average along axis 1 with edge padding."""
    if w<3: return x.copy()
    pad=w//2
    xp=np.pad(x, ((0,0),(pad,pad),(0,0)), mode='edge')
    k=np.ones(w, dtype=np.float32)/w
    out=np.empty_like(x)
    for c in range(x.shape[2]):
        out[:,:,c]=np.apply_along_axis(lambda v: np.convolve(v, k, mode='valid'), 1, xp[:,:,c])
    return out

def _stats(x):
    rms=np.sqrt((x**2).mean(1))+1e-9
    mav=np.abs(x).mean(1)+1e-9
    wl=np.abs(np.diff(x,axis=1)).sum(1)+1e-9
    zc=(np.diff(np.signbit(x),axis=1)!=0).mean(1)
    d1=np.diff(x,axis=1)
    ssc=(np.diff(np.sign(d1),axis=1)!=0).mean(1)
    m2=(x**2).mean(1); m4=(x**4).mean(1)
    kurt=m4/(m2**2+1e-15)
    sd=np.sqrt(m2)+1e-12
    skew=(x**3).mean(1)/sd**3
    crest=np.abs(x).max(1)/rms
    wamp=(np.abs(d1)>0.5*mav[:,None,:]).mean(1)
    return dict(logrms=np.log(rms), zc=zc, ssc=ssc, kurt=kurt, skew=skew, crest=crest,
                wl_rms=wl/rms, wamp=wamp, logmav=np.log(mav))

def _spec(x, fs, bands, nfft=256):
    n,T,C=x.shape
    w=np.hanning(T)[None,:,None]
    X=np.fft.rfft(x*w, n=nfft, axis=1)
    P=(np.abs(X)**2)/T
    freqs=np.fft.rfftfreq(nfft, 1/fs)
    tot=P.sum(1)+1e-12
    bps=[]
    for lo,hi in bands:
        m=(freqs>=lo)&(freqs<hi)
        bps.append(P[:,m,:].sum(1)+1e-9)
    bp=np.stack(bps,1)
    pn=P/tot[:,None,:]
    cum=np.cumsum(pn,axis=1)
    med=freqs[np.argmax(cum>=0.5,axis=1)]
    cen=(pn*freqs[None,:,None]).sum(1)
    spread=np.sqrt((pn*(freqs[None,:,None]-cen[:,None,:])**2).sum(1))
    ent=-(pn*np.log(pn+1e-12)).sum(1)/np.log(len(freqs))
    peak=freqs[np.argmax(P,axis=1)]
    return dict(logbp=np.log(bp), relbp=np.log(bp/(tot[:,None,:]+1e-12)), medf=med, cen=cen,
                spread=spread, ent=ent, peak=peak), freqs, P

def _corr(x):
    n,T,C=x.shape
    z=(x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-9)
    Cm=np.einsum('nti,ntj->nij', z, z)/T
    out=[Cm[:,i,j] for i in range(C) for j in range(i+1,C)]
    return np.stack(out,1), Cm

def _spatial(rms):
    """rotation-invariant spatial harmonics of the 8-channel activation pattern."""
    z=np.log(rms+1e-9); z=z-z.mean(1,keepdims=True)
    F=np.fft.rfft(z, axis=1)          # (n,5)
    return np.abs(F)[:,1:5]

def emg_feats(X):
    """X (n,256,8) mean-centred per channel per window."""
    out={}
    w=int(round(0.15*FS_E))|1
    lf=_movavg(X, w)
    hp=X-lf
    for tag, Z in [('hp',hp)]:
        st=_stats(Z)
        for k,v in st.items(): out.update(_pack(f'e_{tag}_{k}', v))
        sp,_,_=_spec(Z, FS_E, [(5,15),(15,30),(30,50),(50,90)])
        for k,v in sp.items(): out.update(_pack(f'e_{tag}_{k}', v))
        rms=np.sqrt((Z**2).mean(1))+1e-9
        out.update(_pack(f'e_{tag}_relrms', np.log(rms/(rms.mean(1,keepdims=True)+1e-9)+1e-6)))
        out.update(_pack(f'e_{tag}_sph', _spatial(rms)))
        out[f'e_{tag}_rms_mean']=np.log(rms.mean(1))
        # quartile envelope
        q=4; L=Z.shape[1]//q
        r=np.stack([np.sqrt((Z[:,k*L:(k+1)*L]**2).mean(1)) for k in range(q)],1)
        out.update(_pack(f'e_{tag}_qrel', np.log(r/(r.mean(1,keepdims=True)+1e-9)+1e-6)))
        out.update(_pack(f'e_{tag}_sust', np.log((r[:,1:3].mean(1)+1e-9)/(r[:,0]+1e-9))))
        # envelope correlation
        env=np.stack([np.sqrt((Z[:,k*16:(k+1)*16]**2).mean(1)) for k in range(Z.shape[1]//16)],1)
        ec,_=_corr(env); out.update(_pack(f'e_{tag}_envcorr', ec))
        cor,_=_corr(Z); out.update(_pack(f'e_{tag}_corr', cor))
    # low-frequency part
    st=_stats(lf)
    for k in ['logrms','kurt','skew']: out.update(_pack(f'e_lf_{k}', st[k]))
    rmsl=np.sqrt((lf**2).mean(1))+1e-9
    out.update(_pack('e_lf_relrms', np.log(rmsl/(rmsl.mean(1,keepdims=True)+1e-9)+1e-6)))
    out.update(_pack('e_lf_sph', _spatial(rmsl)))
    out['e_lf_rms_mean']=np.log(rmsl.mean(1))
    # drift shape: smoothed to 8 points, normalised by own std
    n=lf.shape[1]; idx=np.linspace(0,n-1,8).astype(int)
    shape=lf[:,idx,:]
    shape=shape/(shape.std(1,keepdims=True)+1e-9)
    out.update(_pack('e_lf_shape', shape))
    # linear slope normalised by std
    tt=np.linspace(-1,1,n)[None,:,None]
    slope=(lf*tt).mean(1)/(lf.std(1)+1e-9)
    out.update(_pack('e_lf_slope', slope))
    out.update(_pack('e_hf_lf', np.log((np.sqrt((hp**2).mean(1))+1e-9)/(rmsl+1e-9))))
    corl,_=_corr(lf); out.update(_pack('e_lf_corr', corl))
    return out

def imu_feats(X):
    out={}
    st=_stats(X)
    for k,v in st.items(): out.update(_pack(f'i_{k}', v))
    sp,_,_=_spec(X, FS_I, [(0.5,2),(2,4),(4,7),(7,12),(12,25)])
    for k,v in sp.items(): out.update(_pack(f'i_{k}', v))
    rms=np.sqrt((X**2).mean(1))+1e-9
    out.update(_pack('i_relrms', np.log(rms/(rms.mean(1,keepdims=True)+1e-9)+1e-6)))
    acc=np.sqrt((X[:,:,:3]**2).mean((1,2))); gyr=np.sqrt((X[:,:,3:]**2).mean((1,2)))
    out['i_logacc']=np.log(acc+1e-9); out['i_loggyr']=np.log(gyr+1e-9)
    out['i_acc_gyr']=np.log((acc+1e-9)/(gyr+1e-9))
    out.update(_pack('i_sph', _spatial(np.c_[np.sqrt((X[:,:,:3]**2).mean(1)), np.sqrt((X[:,:,3:]**2).mean(1))])))
    cor,_=_corr(X); out.update(_pack('i_corr', cor))
    q=4; L=X.shape[1]//q
    r=np.stack([np.sqrt((X[:,k*L:(k+1)*L]**2).mean(1)) for k in range(q)],1)
    out.update(_pack('i_qrel', np.log(r/(r.mean(1,keepdims=True)+1e-9)+1e-6)))
    d=np.diff(X,axis=1)
    out['i_jerk']=np.log(np.sqrt((d**2).mean((1,2)))+1e-9)
    out['i_jerk_ratio']=out['i_jerk']-np.log(rms.mean(1)+1e-9)
    return out

def build(Xe, Xi):
    d={}
    d.update(emg_feats(Xe)); d.update(imu_feats(Xi))
    df=pd.DataFrame(d)
    df=df.replace([np.inf,-np.inf], np.nan).fillna(0.0)
    return df

if __name__=='__main__':
    tr=np.load('train_windows.npz', allow_pickle=True); te=np.load('test_windows.npz', allow_pickle=True)
    Ft=build(te['emg'], te['imu']); print('test', Ft.shape, flush=True)
    F=build(tr['emg'], tr['imu']); print('train', F.shape, flush=True)
    F.to_parquet('feat_train.parquet'); Ft[F.columns].to_parquet('feat_test.parquet')
    print('nan', F.isna().sum().sum(), Ft[F.columns].isna().sum().sum())
