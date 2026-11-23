"""Fixed population-emphasis tests; require stable >=.02 component gain.

No seed/output-weight search. No submission is written by this validation
driver; a strong result must be inspected/confirmed before candidate creation.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
import model_prediction_folder.matched_context_experiment as mc
import model_prediction_folder.multitask_prefix_transformer_validation as mtl
import model_prediction_folder.transductive_prefix_transformer_validation as tr
import model_prediction_folder.population_structure_audit as audit

ROOT=Path('outputs/population_structure_validation_v1')
TRIALS=[('population_density',151617),('match_expert_half',181920)]


def dump(name,data):(ROOT/name).write_text(json.dumps(data,indent=2))


def select_population(a,source,target,variant):
    assert len(source)==int((~a['known']).sum())
    mask=np.ones(len(a['action']),bool);weights=np.ones(len(mask),np.float32)
    extra={}
    if variant=='population_density':
        weights[~a['known']]=audit.population_weights(audit.features(source),audit.features(target))
        extra.update(weight_min=float(weights.min()),weight_max=float(weights.max()),
            effective_n=float(weights.sum()**2/(weights@weights)))
    elif variant=='match_expert_half':
        rank=audit.match_rank(audit.features(source),audit.features(target))
        keep=rank.head(int(np.ceil(len(rank)/2))).match
        mask[~a['known']]=source.match.isin(keep).to_numpy()
        extra.update(selected_matches=keep.astype(int).tolist(),distance_median=float(rank.head(len(keep)).distance.median()))
    data=a.copy()
    for k in ['train_cat','train_num','train_len','action','point','known']:data[k]=a[k][mask]
    extra['training_rows']=int(mask.sum());extra['known_rows']=int(a['known'].sum())
    return data,weights[mask],extra


def fit(a,weights,label):
    ds=mc.dataset(a,a['av'],a['pv']);n=len(a['query_len'])
    qs=mtl.MultiTaskDataset(a['query_cat'],a['query_num'],a['query_len'],
        np.full(n,a['av'][0]),np.full(n,a['pv'][0]),np.full(n,-1),
        {v:i for i,v in enumerate(a['av'])},{v:i for i,v in enumerate(a['pv'])})
    tr.set_seed(42)
    model=mtl.MultiTaskPrefixTransformer(a['sizes'].tolist(),len(a['av']),len(a['pv'])).to(mc.DEVICE)
    if np.all(weights==weights[0]):
        ap,pp,_=mtl.train_and_predict(model,ds,qs,a['av'],a['pv'],(1.,1.,0.),42,label,mc.DEVICE)
        return ap,pp
    wa=mtl.class_weights(ds.action,len(a['av'])).to(mc.DEVICE)
    wp=mtl.class_weights(ds.point,len(a['pv'])).to(mc.DEVICE)
    weights=torch.from_numpy(weights).to(mc.DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=tr.LEARNING_RATE,weight_decay=1e-4)
    tr.set_seed(42);loader=DataLoader(mc.Indexed(ds),batch_size=tr.BATCH_SIZE,shuffle=True)
    for epoch in range(1,mtl.EPOCHS+1):
        model.train();total=0.
        for cat,num,length,action,point,outcome,index in loader:
            optimizer.zero_grad(set_to_none=True)
            action,point=action.to(mc.DEVICE),point.to(mc.DEVICE)
            al,pl,_=model(cat.to(mc.DEVICE),num.to(mc.DEVICE),length.to(mc.DEVICE))
            w=weights[index.to(mc.DEVICE)]
            la=nn.functional.cross_entropy(al,action,weight=wa,reduction='none')
            lp=nn.functional.cross_entropy(pl,point,weight=wp,reduction='none')
            loss=(la*w).sum()/(wa[action]*w).sum()+(lp*w).sum()/(wp[point]*w).sum()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.item())*len(index)
        if epoch in [1,5,mtl.EPOCHS]:print(f'{label} epoch {epoch} loss={total/len(ds):.5f}',flush=True)
    ap,pp,_=mtl.predict(model,qs,mc.DEVICE)
    return ap,pp


def probability(a,source,target,split,variant):
    file=ROOT/f'split{split}_{variant}.npz'
    if file.exists():
        z=mc.read_npz(file);return z['action'],z['point']
    data,weights,selection=select_population(a,source,target,variant)
    dump(f'split{split}_{variant}_selection.json',selection)
    print(f'TRAIN split={split} variant={variant} rows={len(data["action"])}',flush=True)
    ap,pp=fit(data,weights,variant)
    assert np.isfinite(ap).all() and np.isfinite(pp).all()
    assert np.allclose(ap.sum(1),1,atol=1e-5) and np.allclose(pp.sum(1),1,atol=1e-5)
    np.savez_compressed(file,action=ap,point=pp)
    return ap,pp


def source_for_split(examples,split):
    ti,vi=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=split).split(examples,groups=examples.match))
    return examples.iloc[ti].copy()


def compare(ba,bp,ca,cp,stage,q,av,pv,split,variant,target):
    pa=.14*stage+.86*bp;pb=.14*stage+.86*cp
    result=dict(split=split,variant=variant,n=len(q),
        baseline_action_f1=mc.score(ba,q.target_actionId,av),action_f1=mc.score(ca,q.target_actionId,av),
        baseline_point_f1=mc.score(pa,q.target_pointId,pv),point_f1=mc.score(pb,q.target_pointId,pv))
    result['action_delta']=result['action_f1']-result['baseline_action_f1']
    result['point_delta']=result['point_f1']-result['baseline_point_f1']
    result['point_bootstrap_95']=mc.bootstrap_matches(pa,pb,q,pv,split)
    action_query=q.copy();action_query['target_pointId']=q.target_actionId
    result['action_bootstrap_95']=mc.bootstrap_matches(ba,ca,action_query,av,split)
    qf=audit.features(q);tf=audit.features(target)
    strata=[]
    for name,mask in [('test_target_player',qf.target_player.isin(set(tf.target_player))),
        ('test_pair',qf.pair.isin(set(tf.pair))),('test_score_state',qf.score_state.isin(set(tf.score_state))),
        ('prefix_5plus',q.strikeNumber.ge(5))]:
        m=mask.to_numpy()
        if not m.any():continue
        strata.append(dict(name=name,n=int(m.sum()),
            action_delta=mc.score(ca[m],q.target_actionId.to_numpy()[m],av)-mc.score(ba[m],q.target_actionId.to_numpy()[m],av),
            point_delta=mc.score(pb[m],q.target_pointId.to_numpy()[m],pv)-mc.score(pa[m],q.target_pointId.to_numpy()[m],pv)))
    result['strata']=strata
    print(json.dumps(result),flush=True)
    return result


def main():
    ROOT.mkdir(exist_ok=True);assert torch.backends.mps.is_available()
    protocol=dict(trials=TRIALS,development=mc.DEVELOPMENT,component_threshold=.02,
        stable_gate='same component >=.02 in all 3 splits and >=.02 confirmation',
        model_seed=42,source_sha=mc.sha(__file__),audit_source_sha=mc.sha('population_structure_audit.py'),
        inputs={p:mc.sha(p) for p in ['data/train.csv','data/test.csv']})
    protocol=json.loads(json.dumps(protocol))
    if (ROOT/'protocol.json').exists():assert json.loads((ROOT/'protocol.json').read_text())==protocol
    else:dump('protocol.json',protocol)
    manifest={str(p):mc.sha(p) for p in Path('outputs').glob('*.csv')};dump('original_submissions.json',manifest)
    raw,test=pd.read_csv('data/train.csv'),pd.read_csv('data/test.csv')
    for d in [raw,test]:d['_source_row_id']=d.index.to_numpy()
    raw=raw.sort_values(['rally_uid','strikeNumber']);test=test.sort_values(['rally_uid','strikeNumber'])
    e=mtl.make_examples(raw);target=test.groupby('rally_uid').tail(1).reset_index(drop=True)
    av,pv=sorted(e.target_actionId.unique()),sorted(e.target_pointId.unique())
    data={};decisions=[]
    try:
        for split in mc.DEVELOPMENT:
            a,stage,q=mc.prepare(raw,test,e,av,pv,split)
            source=source_for_split(e,split)
            ba,bp=probability(a,source,target,split,'baseline')
            # A reproduced point reference prevents quietly changing the
            # action/point baseline when exposing the action head for audit.
            old=mc.read_npz(mc.ROOT/f'split{split}_baseline_seed42.npz')['point']
            assert np.array_equal(bp.argmax(1),old.argmax(1))
            data[split]=(a,stage,q,source,ba,bp)
        for variant,confirm in TRIALS:
            results=[]
            for split in mc.DEVELOPMENT:
                a,stage,q,source,ba,bp=data[split]
                ca,cp=probability(a,source,target,split,variant)
                results.append(compare(ba,bp,ca,cp,stage,q,av,pv,split,variant,target))
                dump(f'{variant}_development.json',results)
            strong=[c for c in ['action','point'] if all(r[f'{c}_delta']>=.02 for r in results)]
            decision=dict(variant=variant,strong_components=strong,
                mean_action_delta=float(np.mean([r['action_delta'] for r in results])),
                mean_point_delta=float(np.mean([r['point_delta'] for r in results])),
                stable_development_passed=bool(strong))
            if strong:
                a,stage,q=mc.prepare(raw,test,e,av,pv,confirm);source=source_for_split(e,confirm)
                ba,bp=probability(a,source,target,confirm,'baseline')
                ca,cp=probability(a,source,target,confirm,variant)
                r=compare(ba,bp,ca,cp,stage,q,av,pv,confirm,variant,target)
                dump(f'{variant}_confirmation.json',r)
                decision['confirmed_components']=[c for c in strong if r[f'{c}_delta']>=.02]
                decision['requires_public_stack_check']=bool(decision['confirmed_components'])
            decisions.append(decision);dump('decisions.json',decisions)
        print('POPULATION TESTS COMPLETE '+json.dumps(decisions),flush=True)
    finally:
        assert all(Path(p).exists() and mc.sha(p)==h for p,h in manifest.items())
        dump('preservation.json',dict(existing_csv_unchanged=len(manifest),new_submission_csv=False))


if __name__=='__main__':main()
