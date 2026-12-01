"""Portable reproduction of submission 58588374 (B2). Original Apache-2.0 code.

python run_solution.py --data /task/data --out ./reproduce_b2 --validate
No network requests; competition inputs must already be present and authorized.
"""
import os,argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import aura_io,prepare_clean,batch_solution as b

def run(data,out,validate=False):
    data=Path(data).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    os.chdir(out)
    sample=aura_io.prepare(data)
    if not Path('clean2_windows.npz').exists():np.savez_compressed('clean2_windows.npz',**prepare_clean.build())
    b.make_cache(3)
    if validate:
        cfg=[('ch','svc4',True,True),('tn','svc4',True,True),('ch','lda',True,True),('ch','lgb',True,True)]
        for s in [777,888]:b.validate(3,s,7,cfg)
    b.predict(3)
    tags=['ch_svc4','tn_svc4','ch_lda','ch_lgb'];weights=[3,2,1,1]
    a=[np.load(f'pred_b2_{t}_m1_c1_d3.npz') for t in tags]
    p=sum(w*z['P'] for w,z in zip(weights,a))/sum(weights)
    ss=pd.read_csv(sample)
    sub=pd.DataFrame({'action_id':a[0]['ids'],'gesture':np.array(b.CLASSES)[p.argmax(1)]})
    sub=ss[['action_id']].merge(sub,on='action_id',how='left',validate='one_to_one')
    assert len(sub)==len(ss) and sub.gesture.notna().all() and sub.action_id.is_unique
    sub.to_csv('submission.csv',index=False)
    digest=hashlib.sha256(Path('submission.csv').read_bytes()).hexdigest()
    print('submission sha256',digest,flush=True)
    assert digest=='19be5954108686e2502f7f407039302e2181d45dd52d810d372cb9e278f8cc35','Reproduction differs: inspect dependency versions before submission'
    # Delete competition-derived intermediary files ONLY when explicitly requested by publisher.
    return digest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--validate',action='store_true');a=p.parse_args();run(a.data,a.out,a.validate)
