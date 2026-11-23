"""Autonomous, sequential MPS experiments on sparse prefix-quota cohorts.

No existing submission is overwritten. Stop only when a new candidate passes
development and reserved confirmation checks, or all declared trials finish.
The already public-rejected seed ensemble is diagnostic only.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import GroupShuffleSplit

import model_prediction_folder.multitask_prefix_transformer_validation as mtl
import model_prediction_folder.transductive_prefix_transformer_validation as tr
import model_prediction_folder.submit_exact_base_mtl_point_blends as submit
from model_prediction_folder.structural_point_residual_experiment import stage_probability, score, bootstrap_matches
from model_prediction_folder.test_matched_validation_cohorts import make_sparse_matched_virtual_data

ROOT=Path('outputs/matched_context_v1')
DEVELOPMENT=[123,42,2026]
TRIALS=[('prefix_sqrt',271828),('known4',1618033),('prefix_sqrt_known4',1732051)]
SEEDS=[42,123,2026]
DEVICE=torch.device('mps')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(name,data):
    (ROOT/name).write_text(json.dumps(data,indent=2))


def read_npz(path):
    with np.load(path) as z:return {k:z[k].copy() for k in z.files}


def bucket(length):
    return np.select([length==1,length==2,length<=4],[0,1,2],default=3).astype(int)


def arrays(train,visible,examples,known,query,av,pv):
    maps=tr.build_category_maps(train,known)
    mean=train[tr.NUMERIC_COLUMNS].astype(float).mean().to_numpy(np.float32)
    std=np.maximum(train[tr.NUMERIC_COLUMNS].astype(float).std().to_numpy(np.float32),1e-3)
    train_lookup,train_pos=tr.build_lookup(train)
    visible_lookup,visible_pos=tr.build_lookup(visible)
    a=tr.build_arrays(examples,train_lookup,train_pos,maps,mean,std)
    b=tr.build_arrays(known,visible_lookup,visible_pos,maps,mean,std)
    c=tr.build_arrays(query,visible_lookup,visible_pos,maps,mean,std)
    result={f'train_{name}':np.concatenate([a[i],b[i]]) for i,name in enumerate(['cat','num','len'])}
    result.update({f'query_{name}':c[i] for i,name in enumerate(['cat','num','len'])})
    result.update(action=np.r_[examples.target_actionId,known.target_actionId].astype(int),
        point=np.r_[examples.target_pointId,known.target_pointId].astype(int),
        known=np.r_[np.zeros(len(examples),bool),np.ones(len(known),bool)],
        sizes=np.array([len(maps[col]) for col in tr.TOKEN_COLUMNS]),av=np.array(av),pv=np.array(pv))
    return result


def dataset(a,av,pv):
    return mtl.MultiTaskDataset(a['train_cat'],a['train_num'],a['train_len'],
        a['action'],a['point'],np.full(len(a['action']),-1),
        {v:i for i,v in enumerate(av)},{v:i for i,v in enumerate(pv)})


class Indexed(Dataset):
    def __init__(self,base):self.base=base
    def __len__(self):return len(self.base)
    def __getitem__(self,index):return (*self.base[index],index)


def fit(a,variant,seed,test_proportions):
    train=dataset(a,a['av'],a['pv'])
    n=len(a['query_len'])
    query=mtl.MultiTaskDataset(a['query_cat'],a['query_num'],a['query_len'],
        np.full(n,a['av'][0]),np.full(n,a['pv'][0]),np.full(n,-1),
        {v:i for i,v in enumerate(a['av'])},{v:i for i,v in enumerate(a['pv'])})
    tr.set_seed(seed)
    model=mtl.MultiTaskPrefixTransformer(a['sizes'].tolist(),len(a['av']),len(a['pv'])).to(DEVICE)
    if variant=='baseline':
        _,p,_=mtl.train_and_predict(model,train,query,a['av'],a['pv'],(1.,1.,0.),seed,
            f'matched baseline seed={seed}',DEVICE)
        return p
    sw=np.ones(len(train),dtype=np.float32)
    if variant.startswith('prefix_sqrt'):
        buckets=bucket(a['train_len'])
        proportions=np.bincount(buckets,minlength=4)/len(buckets)
        ratio=np.sqrt(test_proportions/np.maximum(proportions,1e-8))
        sw*=ratio[buckets].astype(np.float32)
    if 'known4' in variant:sw[a['known']]*=4.
    sw/=sw.mean()
    print(f'{variant} sample weights range={sw.min():.4f}..{sw.max():.4f}; known share={sw[a["known"]].sum()/sw.sum():.4f}',flush=True)
    sw=torch.from_numpy(sw).to(DEVICE)
    wa=mtl.class_weights(train.action,len(a['av'])).to(DEVICE)
    wp=mtl.class_weights(train.point,len(a['pv'])).to(DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=tr.LEARNING_RATE,weight_decay=1e-4)
    tr.set_seed(seed)
    loader=DataLoader(Indexed(train),batch_size=tr.BATCH_SIZE,shuffle=True)
    for epoch in range(1,mtl.EPOCHS+1):
        model.train();total=0.
        for cat,num,length,action,point,outcome,index in loader:
            cat,num,length=cat.to(DEVICE),num.to(DEVICE),length.to(DEVICE)
            action,point=action.to(DEVICE),point.to(DEVICE)
            weight=sw[index.to(DEVICE)]
            optimizer.zero_grad(set_to_none=True)
            al,pl,_=model(cat,num,length)
            # Match weighted CE's class-normalized denominator, adding the
            # same covariate weight to both supervised tasks.
            la=nn.functional.cross_entropy(al,action,weight=wa,reduction='none')
            lp=nn.functional.cross_entropy(pl,point,weight=wp,reduction='none')
            loss=(la*weight).sum()/(wa[action]*weight).sum()+(lp*weight).sum()/(wp[point]*weight).sum()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();total+=float(loss.item())*len(action)
        if epoch in [1,5,mtl.EPOCHS]:print(f'{variant} seed={seed} epoch {epoch}/{mtl.EPOCHS} loss={total/len(train):.5f}',flush=True)
    _,p,_=mtl.predict(model,query,DEVICE)
    return p


def probability(a,cohort,variant,seed,proportions):
    path=ROOT/f'{cohort}_{variant}_seed{seed}.npz'
    if path.exists():p=read_npz(path)['point']
    else:
        print(f'TRAIN {cohort} {variant} seed={seed}',flush=True)
        p=fit(a,variant,seed,proportions)
        np.savez_compressed(path,point=p)
    assert p.shape==(len(a['query_len']),len(a['pv'])) and np.isfinite(p).all()
    assert p.min()>=0 and np.allclose(p.sum(1),1,atol=1e-5)
    return p


def prepare(raw,test,examples,av,pv,seed):
    name=f'split{seed}'
    meta=ROOT/f'{name}_queries.csv';tensor=ROOT/f'{name}_arrays.npz';stagepath=ROOT/f'{name}_stage.npz'
    splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
    ti,vi=next(splitter.split(examples,groups=examples.match))
    e=examples.iloc[ti].copy();train=raw[raw.match.isin(e.match.unique())].copy()
    valid=raw[raw.match.isin(examples.iloc[vi].match.unique())].copy()
    assert set(train.match).isdisjoint(valid.match)
    visible,known,q=make_sparse_matched_virtual_data(valid,test.groupby('rally_uid').size().to_numpy(),seed)
    if meta.exists():
        old=pd.read_csv(meta)
        assert np.array_equal(old.rally_uid,q.rally_uid) and np.array_equal(old.target_pointId,q.target_pointId)
    else:q.to_csv(meta,index=False)
    if tensor.exists():a=read_npz(tensor)
    else:
        a=arrays(train,visible,e,known,q,av,pv);np.savez_compressed(tensor,**a)
    if stagepath.exists():stage=read_npz(stagepath)['point']
    else:
        stage=stage_probability(e,train,visible,q,pv,10_000+seed)
        np.savez_compressed(stagepath,point=stage)
    print(f'COHORT {seed}: queries={len(q)} known={len(known)} length_mean={len(visible)/len(q):.4f}',flush=True)
    return a,stage,q


def compare(name,bp,cp,q,pv):
    a=score(bp,q.target_pointId,pv);b=score(cp,q.target_pointId,pv)
    r=dict(name=name,queries=len(q),baseline_f1=a,candidate_f1=b,delta=b-a,
        changed=int((bp.argmax(1)!=cp.argmax(1)).sum()),
        bootstrap_95=bootstrap_matches(bp,cp,q,pv,20261115))
    rows=[]
    lengths=q.strikeNumber.to_numpy()
    for label,mask in [('1',lengths==1),('2',lengths==2),('3-4',(lengths>=3)&(lengths<=4)),('5+',lengths>=5)]:
        rows.append(dict(bucket=label,n=int(mask.sum()),baseline=score(bp[mask],q.target_pointId.to_numpy()[mask],pv),
            candidate=score(cp[mask],q.target_pointId.to_numpy()[mask],pv)))
    r['length_strata']=rows
    print(json.dumps(r),flush=True)
    return r


def gate(results):
    d=[r['delta'] for r in results]
    return np.mean(d)>=.003 and sum(x>0 for x in d)>=2 and min(d)>=-.005


def full_candidate(raw,test,examples,av,pv,variant,proportions):
    old=read_npz(Path('outputs/structural_point_v1/test_mps_probabilities.npz'))
    safe=pd.read_csv(submit.SAFE_PATH)
    best=pd.read_csv('outputs/submission_exactbase_mtl_point086_actionSAFE.csv')
    q=test.groupby('rally_uid').tail(1).reset_index(drop=True)
    assert np.array_equal(old['ids'],q.rally_uid)
    original=best.set_index('rally_uid').loc[q.rally_uid].pointId.to_numpy()
    assert np.array_equal(np.asarray(pv)[old['base'].argmax(1)],original)
    tensor=ROOT/'test_arrays.npz'
    if tensor.exists():a=read_npz(tensor)
    else:
        known=submit.public_known_multitask_transitions(test)
        dummy=q.copy();dummy['target_actionId']=av[0];dummy['target_pointId']=pv[0]
        a=arrays(raw,test,examples,known,dummy,av,pv);np.savez_compressed(tensor,**a)
    p=probability(a,'test',variant,42,proportions)
    blended=.14*old['stage']+.86*p
    prediction=np.asarray(pv)[blended.argmax(1)]
    out=safe.copy();out['pointId']=out.rally_uid.map(pd.Series(prediction,index=q.rally_uid)).astype(int)
    sample=pd.read_csv('data/sample_submission.csv')
    assert len(out)==len(sample) and out.columns.tolist()==sample.columns.tolist()
    assert set(out.rally_uid)==set(sample.rally_uid) and out.rally_uid.is_unique
    assert not out.isna().any().any() and np.isfinite(out.select_dtypes('number')).all().all()
    assert out.pointId.isin(pv).all() and out.serverGetPoint.between(0,1).all()
    assert out[['actionId','serverGetPoint']].equals(safe[['actionId','serverGetPoint']])
    path=Path(f'outputs/submission_matched_{variant}_point086_actionSAFE_v1.csv')
    with path.open('x') as f:out.to_csv(f,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path),out,check_exact=False,rtol=1e-14,atol=1e-14)
    np.savez_compressed(ROOT/f'test_{variant}_blend.npz',probability=blended,ids=q.rally_uid,pv=pv)
    checks=dict(path=str(path),sha256=sha(path),rows=len(out),
        changed_vs086=int((prediction!=original).sum()),action_outcome_unchanged=True)
    dump('candidate.json',checks);print('CANDIDATE '+json.dumps(checks),flush=True)


def main():
    ROOT.mkdir(exist_ok=True)
    assert torch.backends.mps.is_available(),'MPS required; CPU fallback prohibited'
    protocol=dict(development=DEVELOPMENT,trials=TRIALS,model_seeds=SEEDS,
        minimum_mean_delta=.003,worst_split_floor=-.005,confirmation_min_delta=0.,
        source_sha256=sha(__file__),sampler_sha256=sha('test_matched_validation_cohorts.py'),
        torch=torch.__version__,inputs={p:sha(p) for p in ['data/train.csv','data/test.csv',str(submit.SAFE_PATH)]})
    # JSON normalizes trial tuples to lists.
    protocol=json.loads(json.dumps(protocol))
    if (ROOT/'protocol.json').exists():assert json.loads((ROOT/'protocol.json').read_text())==protocol
    else:dump('protocol.json',protocol)
    manifest={str(p):sha(p) for p in Path('outputs').glob('*.csv')}
    if not (ROOT/'original_submissions.json').exists():dump('original_submissions.json',manifest)
    raw,test=pd.read_csv('data/train.csv'),pd.read_csv('data/test.csv')
    for d in [raw,test]:d['_source_row_id']=d.index.to_numpy()
    raw=raw.sort_values(['rally_uid','strikeNumber']).copy();test=test.sort_values(['rally_uid','strikeNumber']).copy()
    examples=mtl.make_examples(raw)
    av,pv=sorted(examples.target_actionId.unique()),sorted(examples.target_pointId.unique())
    lengths=test.groupby('rally_uid').size().to_numpy()
    proportions=np.bincount(bucket(lengths),minlength=4)/len(lengths)
    data={};baseline={};diagnostic=[];decisions=[]
    try:
        for split in DEVELOPMENT:
            a,stage,q=prepare(raw,test,examples,av,pv,split);data[split]=(a,stage,q)
            ps=[probability(a,f'split{split}','baseline',seed,proportions) for seed in SEEDS]
            bp=.14*stage+.86*ps[0];baseline[split]=bp
            diagnostic.append(compare(f'ensemble_diagnostic_{split}',bp,.14*stage+.86*np.mean(ps,axis=0),q,pv))
            dump('ensemble_recheck.json',diagnostic)
        for variant,confirm in TRIALS:
            results=[]
            for split in DEVELOPMENT:
                a,stage,q=data[split]
                p=probability(a,f'split{split}',variant,42,proportions)
                results.append(compare(f'{variant}_{split}',baseline[split],.14*stage+.86*p,q,pv))
                dump(f'{variant}_development.json',results)
            passed=bool(gate(results))
            decision=dict(variant=variant,development_passed=passed,
                mean_delta=float(np.mean([r['delta'] for r in results])),confirmation_split=confirm)
            if passed:
                a,stage,q=prepare(raw,test,examples,av,pv,confirm)
                bp=.14*stage+.86*probability(a,f'split{confirm}','baseline',42,proportions)
                cp=.14*stage+.86*probability(a,f'split{confirm}',variant,42,proportions)
                r=compare(f'{variant}_confirmation_{confirm}',bp,cp,q,pv)
                dump(f'{variant}_confirmation.json',r)
                passed=r['delta']>0
                decision['confirmation_delta']=r['delta']
            decision['passed']=bool(passed);decisions.append(decision);dump('decisions.json',decisions)
            if passed:
                full_candidate(raw,test,examples,av,pv,variant,proportions)
                return
            print('REJECTED; NEXT TRIAL '+variant,flush=True)
        print('DECLARED TRIALS EXHAUSTED: inspect diagnostics and design next structural experiment.',flush=True)
    finally:
        assert all(Path(p).exists() and sha(p)==h for p,h in manifest.items())
        dump('preservation.json',dict(existing_submission_csv_unchanged=len(manifest),safe_sha256=sha(submit.SAFE_PATH)))


if __name__=='__main__':main()
