"""Deadline-only validation. Five fixed weights; at most two new CSVs.

Evaluation is cached-probability only. --generate may fit ONLY the previously
specified TerminalRegimeMTL on full source data when its test cache is absent.
No unrelated model, extra weight, new split, or exploratory audit is run.
"""
from pathlib import Path
import csv
import hashlib
import io
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT=Path('outputs/final_terminal_softblend_v1')
WEIGHTS=[0.,.25,.50,.75,1.]
SPLITS=[123,42,2026]
MIN_MEAN_GAIN=.005
WORST_FLOOR=-.005


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(name,data):(ROOT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False))


def load(p):
    with np.load(p) as z:return {k:z[k].copy() for k in z.files}


def score(p,y,pv):
    return float(f1_score(y,np.asarray(pv)[p.argmax(1)],labels=pv,average='macro',zero_division=0))


def valid(p,n,k):
    assert p.shape==(n,k) and np.isfinite(p).all() and p.min()>=0
    assert np.allclose(p.sum(1),1,atol=1e-5)


def reference():
    matches=sorted(p for p in Path('outputs').glob('*point086_actionSAFE*.csv')
        if 'exactbase_mtl' in p.name or 'exact_base_mtl' in p.name)
    if len(matches)!=1:raise RuntimeError(f'Ambiguous/missing reference CSV: {[str(p) for p in matches]}')
    p=matches[0];d=pd.read_csv(p);sample=pd.read_csv('data/sample_submission.csv')
    assert d.columns.tolist()==sample.columns.tolist() and len(d)==len(sample)
    assert d.rally_uid.is_unique and set(d.rally_uid)==set(sample.rally_uid) and not d.isna().any().any()
    return p,d


def evaluate():
    ROOT.mkdir(exist_ok=True)
    ref,basecsv=reference()
    inputs={}
    historical={r['split']:r for r in json.loads(Path('outputs/terminal_regime_v1/development.json').read_text())}
    probabilities={};pv=None
    for split in SPLITS:
        paths=dict(arrays=Path(f'outputs/matched_context_v1/split{split}_arrays.npz'),
            query=Path(f'outputs/matched_context_v1/split{split}_queries.csv'),
            stage=Path(f'outputs/matched_context_v1/split{split}_stage.npz'),
            baseline=Path(f'outputs/population_structure_validation_v1/split{split}_baseline.npz'),
            terminal=Path(f'outputs/terminal_regime_v1/split{split}.npz'))
        inputs.update({str(p):sha(p) for p in paths.values()})
        with np.load(paths['arrays']) as z:values=z['pv'].copy()
        if pv is None:pv=values
        assert np.array_equal(values,pv)
        q=pd.read_csv(paths['query']);st=load(paths['stage'])['point']
        mp=load(paths['baseline'])['point'];term=load(paths['terminal'])
        bp=.14*st+.86*mp;tp=term['point'];y=q.target_pointId.to_numpy()
        for p in [st,mp,bp,tp]:valid(p,len(q),len(pv))
        assert np.allclose(tp[:,0],term['zero'],atol=1e-7)
        # These independent cached-score identities guard split/order/class alignment.
        assert len(q)==historical[split]['n']
        assert abs(score(bp,y,pv)-historical[split]['baseline_point_f1'])<1e-12
        assert abs(score(.14*st+.86*tp,y,pv)-historical[split]['point_f1'])<1e-12
        probabilities[split]=(bp,tp,y)
    rows=[]
    for weight in WEIGHTS:
        row=dict(weight=weight);deltas=[];scores=[]
        for split in SPLITS:
            bp,tp,y=probabilities[split]
            p=(1.-weight)*bp+weight*tp
            value=score(p,y,pv);delta=value-score(bp,y,pv)
            row[f'split_{split}_f1']=value;row[f'split_{split}_delta']=delta
            scores.append(value);deltas.append(delta)
        row.update(mean_f1=float(np.mean(scores)),mean_gain=float(np.mean(deltas)),
            worst_split_gain=float(np.min(deltas)),gain_std=float(np.std(deltas)),
            eligible=bool(weight>0 and np.mean(deltas)>=MIN_MEAN_GAIN and np.min(deltas)>=WORST_FLOOR))
        rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/'validation_results.csv',index=False)
    eligible=[r for r in rows if r['eligible']]
    selected=[];stable=None
    if eligible:
        stable=max(eligible,key=lambda r:(r['worst_split_gain'],-r['gain_std'],r['mean_gain'],-r['weight']))['weight']
        selected.append(stable)
        if any(r['weight']==.5 for r in eligible) and .5 not in selected:selected.append(.5)
    assert len(selected)<=2
    decision=dict(reference=str(ref),reference_sha256=sha(ref),reference_public_score=.42736,
        formula='(1-w)*(.14*stage + .86*baseline_MTL) + w*raw_terminal_regime_probability',
        weights=WEIGHTS,splits=SPLITS,minimum_mean_gain=MIN_MEAN_GAIN,worst_split_floor=WORST_FLOOR,
        stability_order=['maximize worst-split gain','minimize gain std','maximize mean gain','lower weight'],
        stable_weight=stable,selected_weights=selected,passed=bool(selected),
        zero_new_validation_training=True,inputs=inputs)
    if (ROOT/'decision.json').exists():assert json.loads((ROOT/'decision.json').read_text())==decision
    else:dump('decision.json',decision)
    dump('validation_results.json',rows)
    print(table.to_string(index=False),flush=True)
    print('DECISION '+json.dumps({k:decision[k] for k in ['reference','stable_weight','selected_weights','passed']}),flush=True)


def generate():
    decision=json.loads((ROOT/'decision.json').read_text())
    assert decision['passed'] and 0<len(decision['selected_weights'])<=2
    assert all(sha(p)==h for p,h in decision['inputs'].items())
    ref,basecsv=reference();assert str(ref)==decision['reference'] and sha(ref)==decision['reference_sha256']
    old=load('outputs/structural_point_v1/test_mps_probabilities.npz')
    ids,pv=old['ids'],old['point_values'];bp=old['base']
    assert np.array_equal(np.asarray(pv)[bp.argmax(1)],basecsv.set_index('rally_uid').loc[ids].pointId)
    cache=Path('outputs/terminal_regime_v1/test.npz')
    reused=cache.exists()
    if reused:tp=load(cache)['point']
    else:
        import torch
        import model_prediction_folder.terminal_regime_experiment as terminal
        import model_prediction_folder.matched_context_experiment as mc
        import model_prediction_folder.multitask_prefix_transformer_validation as mtl
        import model_prediction_folder.submit_exact_base_mtl_point_blends as submit
        assert torch.backends.mps.is_available(),'MPS required for the same terminal model full-data fit'
        raw,test=pd.read_csv('data/train.csv'),pd.read_csv('data/test.csv')
        for d in [raw,test]:d['_source_row_id']=d.index.to_numpy()
        raw=raw.sort_values(['rally_uid','strikeNumber']);test=test.sort_values(['rally_uid','strikeNumber'])
        e=mtl.make_examples(raw);av=sorted(e.target_actionId.unique())
        q=test.groupby('rally_uid').tail(1).reset_index(drop=True)
        assert np.array_equal(q.rally_uid,ids) and np.array_equal(sorted(e.target_pointId.unique()),pv)
        tensor=mc.ROOT/'test_arrays.npz'
        if tensor.exists():a=mc.read_npz(tensor)
        else:
            known=submit.public_known_multitask_transitions(test)
            dummy=q.copy();dummy['target_actionId']=av[0];dummy['target_pointId']=pv[0]
            a=mc.arrays(raw,test,e,known,dummy,av,pv);np.savez_compressed(tensor,**a)
        _,tp,_=terminal.probability(a,'test')
    valid(bp,len(ids),len(pv));valid(tp,len(ids),len(pv))
    # Preserve reference field text, avoiding float serialization differences.
    with ref.open(newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;source=list(reader)
    checks=[]
    for weight in decision['selected_weights']:
        assert weight in WEIGHTS and weight>0
        probability=(1.-weight)*bp+weight*tp
        valid(probability,len(ids),len(pv))
        prediction=dict(zip(ids,np.asarray(pv)[probability.argmax(1)]))
        rows=[dict(r,pointId=str(int(prediction[int(r['rally_uid'])]))) for r in source]
        assert all(r['actionId']==s['actionId'] and r['serverGetPoint']==s['serverGetPoint'] for r,s in zip(rows,source))
        buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(rows);text=buffer.getvalue()
        out=pd.read_csv(io.StringIO(text))
        assert out.columns.tolist()==basecsv.columns.tolist() and out.rally_uid.equals(basecsv.rally_uid)
        assert out[['actionId','serverGetPoint']].equals(basecsv[['actionId','serverGetPoint']])
        assert len(out)==len(basecsv) and out.rally_uid.is_unique and not out.isna().any().any()
        assert out.pointId.isin(pv).all() and np.isfinite(out.select_dtypes('number')).all().all()
        path=Path(f'outputs/submission_FINAL_terminal_softblend_w{int(weight*100):03d}_base086.csv')
        with path.open('x',newline='') as f:f.write(text)
        reread=pd.read_csv(path)
        assert reread.equals(out)
        check=dict(path=str(path),weight=weight,rows=len(out),sha256=sha(path),
            actionId_changes=int((reread.actionId!=basecsv.actionId).sum()),
            serverGetPoint_changes=int((reread.serverGetPoint!=basecsv.serverGetPoint).sum()),
            pointId_changes=int((reread.pointId!=basecsv.pointId).sum()),
            reference_field_text_preserved=True,terminal_test_cache_reused=reused)
        assert check['actionId_changes']==check['serverGetPoint_changes']==0
        checks.append(check)
        np.savez_compressed(ROOT/f'test_blend_w{int(weight*100):03d}.npz',point=probability,ids=ids,pv=pv)
    dump('submission_checks.json',checks)
    print('CSV_CHECKS '+json.dumps(checks),flush=True)


def main():
    ROOT.mkdir(exist_ok=True)
    manifest={str(p):sha(p) for p in Path('outputs').glob('*.csv')}
    if not (ROOT/'original_submissions.json').exists():dump('original_submissions.json',manifest)
    try:
        if '--generate' in sys.argv:generate()
        else:evaluate()
    finally:
        assert all(Path(p).exists() and sha(p)==h for p,h in manifest.items())
        dump('preservation.json',dict(existing_csv_unchanged=len(manifest),safe_sha256=sha('outputs/submission_SAFE_041591.csv')))


if __name__=='__main__':main()
