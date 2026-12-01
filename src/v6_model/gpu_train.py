"""Competition-specific, independent-window training on Kaggle GPU."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import json, random, warnings, time
import numpy as np
import pandas as pd
from scipy.signal import resample
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
from sklearn.ensemble import ExtraTreesClassifier
from catboost import CatBoostClassifier
import joblib
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from pipeline import features

warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')
CLASSES = ['fist','open','pinch','point','rest','thumb-up']
COLS = [f'ch{i}' for i in range(1,9)] + ['ax','ay','az','gx','gy','gz']
OUT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('runs/gpu')
OUT.mkdir(parents=True,exist_ok=True)


def encode(d):
    # Time/IDs organize windows only. Each modality uses fresh samples inside this window.
    arrays=[]
    for cols,flag in [(COLS[:8],'emg_new'),(COLS[8:],'imu_new')]:
        q=d.loc[d[flag].eq(1),cols].apply(pd.to_numeric,errors='coerce')
        if len(q)<2: q=d[cols].apply(pd.to_numeric,errors='coerce')
        a=q.interpolate(limit_direction='both').fillna(0).to_numpy(dtype=float, copy=True)
        a-=a.mean(0)
        a=resample(a,256,axis=0)
        arrays.append(a)
    a=np.concatenate(arrays,axis=1)
    f=features(pd.DataFrame(a,columns=COLS),256/1.4,'both')
    # Add channel-order-invariant amplitude summaries and covariance.
    scale=np.sqrt(np.mean(a*a,axis=0))+1e-6
    for k,v in enumerate(np.sort(np.log(scale[:8]))):f[f'sorted_emg_scale_{k}']=v
    corr=np.corrcoef(a.T)
    for i in range(14):
        for j in range(i):f[f'crosscorr_{i}_{j}']=np.nan_to_num(corr[i,j])
    seq=a.copy()
    seq[:,:8]/=max(np.median(scale[:8]),1e-6)
    seq[:,8:11]/=max(np.median(scale[8:11]),1e-6)
    seq[:,11:]/=max(np.median(scale[11:]),1e-6)
    return np.arcsinh(seq).T.astype('float32'),f


def prepare(root):
    xs=[]; fs=[]; ys=[]; groups=[]; tx=[];tf=[];ids=[]
    for p in sorted((root/'train').glob('*.xlsx')):
        if p.stem=='train_23':
            print('Exclude train_23: reported train/test overlap',flush=True);continue
        d=pd.read_excel(p)
        lab=d['label'].fillna('').astype(str)
        guided=d.label_source.eq('guided') & lab.isin(CLASSES)
        runs=((lab!=lab.shift()) | (guided!=guided.shift())).cumsum()
        for _,q in d.groupby(runs,sort=False):
            if not guided.loc[q.index].all():continue
            times=q.t.to_numpy(float)
            # Use time boundaries before crop extraction; do not join disjoint guided runs.
            for start in np.arange(times[0], times[-1]-1.4+1e-6,.7):
                crop=q.loc[(q.t>=start)&(q.t<start+1.4)]
                if len(crop)<32:continue
                x,f=encode(crop);xs.append(x);fs.append(f)
                ys.append(CLASSES.index(str(q.label.iloc[0])));groups.append(p.stem)
        print(p.name,'windows so far',len(ys),flush=True)
    for p in sorted((root/'test').glob('*.xlsx')):
        d=pd.read_excel(p)
        for aid,q in d.groupby('action_id',sort=False):
            x,f=encode(q);tx.append(x);tf.append(f);ids.append(aid)
        print(p.name,'test actions so far',len(ids),flush=True)
    F=pd.DataFrame(fs).replace([np.inf,-np.inf],0).fillna(0)
    T=pd.DataFrame(tf).reindex(columns=F.columns).replace([np.inf,-np.inf],0).fillna(0)
    np.savez_compressed(OUT/'prepared.npz',x=np.array(xs),f=F.to_numpy('float32'),y=ys,g=groups,tx=np.array(tx),tf=T.to_numpy('float32'),ids=ids)
    (OUT/'feature_names.json').write_text(json.dumps(list(F.columns)))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv1d(14,48,9,padding=4),nn.GroupNorm(6,48),nn.GELU(),nn.AvgPool1d(4),
            nn.Conv1d(48,96,7,padding=3),nn.GroupNorm(8,96),nn.GELU(),nn.AvgPool1d(4),
            nn.Conv1d(96,128,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(128,6))
    def forward(self,x):return self.layers(x)


def cnn_fit(x,y,v,vy,test,fold):
    torch.manual_seed(42+fold)
    model=Net().cuda(); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loader=DataLoader(TensorDataset(torch.tensor(x),torch.tensor(y,dtype=torch.long)),batch_size=128,shuffle=True)
    weights=len(y)/(6*np.maximum(np.bincount(y,minlength=6),1))
    lossfn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device='cuda'))
    best=-1; saved=None
    def pred(a):
        model.eval()
        with torch.no_grad():return np.concatenate([model(torch.tensor(b,device='cuda')).softmax(1).cpu().numpy() for b in np.array_split(a,max(1,int(np.ceil(len(a)/256))))])
    for epoch in range(30):
        model.train()
        for a,b in loader:
            a=a.cuda();b=b.cuda()
            # Gain and channel dropout simulate imperfect electrode contact.
            gain=torch.exp(torch.randn((len(a),14,1),device='cuda')*.15)
            mask=(torch.rand((len(a),14,1),device='cuda')>.05)
            opt.zero_grad();loss=lossfn(model(a*gain*mask),b);loss.backward();opt.step()
        pv=pred(v);score=f1_score(vy,pv.argmax(1),average='macro')
        if score>best:
            best=score;saved={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
    model.load_state_dict(saved);torch.save(saved,OUT/f'cnn_fold{fold}.pt')
    return pred(v),pred(test)


def main():
    assert torch.cuda.is_available(),'GPU required; launch Kaggle with enable_gpu=true'
    torch.set_num_threads(2)
    print('GPU:',torch.cuda.get_device_name(),flush=True)
    root=Path(os.environ['AURA_DATA']) if 'AURA_DATA' in os.environ else next(p.parent for p in Path('/kaggle/input').rglob('sample_submission.csv') if 'vr-calibration-free-emg-challenge-pieeg' in str(p))
    if not (OUT/'prepared.npz').exists():prepare(root)
    z=np.load(OUT/'prepared.npz');x,f,y,g,tx,tf,ids=[z[k] for k in ['x','f','y','g','tx','tf','ids']]
    print('Training shape:',x.shape,f.shape,'groups',len(np.unique(g)),flush=True)
    oof={k:np.zeros((len(y),6)) for k in ['catboost','extra_trees','cnn']}
    test={k:[] for k in oof};metrics={}
    for fold,(tr,va) in enumerate(GroupKFold(5).split(f,y,g)):
        cb=CatBoostClassifier(iterations=1200,depth=6,learning_rate=.04,loss_function='MultiClass',task_type='GPU',devices='0',random_seed=42+fold,verbose=False,allow_writing_files=False,auto_class_weights='Balanced')
        cb.fit(f[tr],y[tr],eval_set=(f[va],y[va]),early_stopping_rounds=100)
        oof['catboost'][va]=cb.predict_proba(f[va]);test['catboost'].append(cb.predict_proba(tf));cb.save_model(str(OUT/f'catboost_fold{fold}.cbm'))
        et=ExtraTreesClassifier(n_estimators=500,min_samples_leaf=3,max_features=.7,class_weight='balanced',n_jobs=2,random_state=42+fold).fit(f[tr],y[tr])
        oof['extra_trees'][va]=et.predict_proba(f[va]);test['extra_trees'].append(et.predict_proba(tf));joblib.dump(et,OUT/f'extra_trees_fold{fold}.joblib')
        a,b=cnn_fit(x[tr],y[tr],x[va],y[va],tx,fold);oof['cnn'][va]=a;test['cnn'].append(b)
        print('Fold',fold,{k:round(f1_score(y[va],p[va].argmax(1),average='macro'),5) for k,p in oof.items()},flush=True)
    # Predetermined blend. Individual candidates are also exported for comparison.
    oof['blend']=.45*oof['catboost']+.35*oof['extra_trees']+.2*oof['cnn']
    test={k:np.mean(v,axis=0) for k,v in test.items()}
    test['blend']=.45*test['catboost']+.35*test['extra_trees']+.2*test['cnn']
    sample=pd.read_csv(root/'sample_submission.csv')
    assert len(ids)==len(set(ids)) and set(ids)==set(sample.action_id)
    for name,p in oof.items():
        metrics[name]={'macro_f1':float(f1_score(y,p.argmax(1),average='macro')),
            'recording_f1':{str(v):float(f1_score(y[g==v],p[g==v].argmax(1),labels=np.arange(6),average='macro',zero_division=0)) for v in np.unique(g)}}
        pd.DataFrame(p,columns=CLASSES).assign(truth=np.array(CLASSES)[y],recording=g).to_csv(OUT/f'oof_{name}.csv',index=False)
        pred=pd.DataFrame({'action_id':ids,'gesture':np.array(CLASSES)[test[name].argmax(1)]})
        sub=sample[['action_id']].merge(pred,on='action_id',how='left',validate='one_to_one',sort=False)
        assert sub.gesture.notna().all()
        sub.to_csv(OUT/f'submission_{name}.csv',index=False)
        pd.DataFrame(test[name],columns=CLASSES).assign(action_id=ids).to_csv(OUT/f'probabilities_{name}.csv',index=False)
    # Choose family using OOF; selection score is optimistic and not a new holdout result.
    chosen=max(metrics,key=lambda k:metrics[k]['macro_f1'])
    (OUT/'submission.csv').write_bytes((OUT/f'submission_{chosen}.csv').read_bytes())
    (OUT/'metrics.json').write_text(json.dumps({'scores':metrics,'chosen':chosen,'validation':'Recording grouped; participant IDs unavailable. Overlapping crops stay in one fold.'},indent=2))
    print('Selected',chosen,{k:v['macro_f1'] for k,v in metrics.items()},flush=True)

if __name__=='__main__':main()
