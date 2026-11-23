"""Fixed-weight point experiment. Never overwrite any submission.

Protocol: match-disjoint splits 123/42/2026; fixed 15% structural branch
against 14% stage + 86% MTL. Require positive mean and >=2 wins, then a
previously unused split 777 must also improve. Only then fit test candidates.
Hidden validation suffixes are never passed to feature/tensor builders.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score

import model_prediction_folder.multitask_current_best_hybrid_validation as hybrid
import model_prediction_folder.multitask_prefix_transformer_validation as mtl
import model_prediction_folder.transductive_prefix_transformer_validation as tr
import model_prediction_folder.submit_exact_base_mtl_point_blends as submit
import model_prediction_folder.match_local_point_validation as local
from model_prediction_folder.stage_local_point_validation import build_stage_point_profiles, add_stage_features

ROOT = Path('outputs/structural_point_v1')
WEIGHT = 0.15
SEEDS = [123, 42, 2026]


def features(raw):
    """All shifts are backward within rally; select target player's history."""
    d = raw.sort_values(['rally_uid', 'strikeNumber'], kind='stable').copy()
    fields = ['gamePlayerId', 'pointId', 'actionId', 'positionId', 'spinId', 'strikeId']
    for lag in [1, 2, 3, 4]:
        for c in fields:
            d[f'lag{lag}_{c}'] = d.groupby('rally_uid')[c].shift(lag)
    cols = list(tr.TOKEN_COLUMNS) + list(tr.NUMERIC_COLUMNS)
    x = d[cols].copy()
    for rank, lags in [(1, [1, 2]), (2, [3, 4])]:
        for c in fields[1:]:
            name = f'target_previous{rank}_{c}'
            x[name] = np.nan
            # Choose by actual identity instead of assuming perfect alternation.
            for lag in reversed(lags):
                mask = d[f'lag{lag}_gamePlayerId'].eq(d.gamePlayerOtherId)
                x.loc[mask, name] = d.loc[mask, f'lag{lag}_{c}']
    x['target_stage'] = np.minimum(d.strikeNumber + 1, 5)
    x['target_score_diff'] = d.scoreOther - d.scoreSelf
    categorical = [c for c in x if c not in tr.NUMERIC_COLUMNS + ['target_score_diff']]
    for c in categorical:
        x[c] = x[c].astype('string').fillna('MISSING').astype(str)
    for name, cs in {
        'point_exchange': ['target_previous1_pointId', 'pointId'],
        'action_exchange': ['target_previous1_actionId', 'actionId'],
        'target_point_history': ['target_previous2_pointId', 'target_previous1_pointId'],
        'target_point_stage': ['target_previous1_pointId', 'target_stage'],
    }.items():
        x[name] = x[cs].agg('|'.join, axis=1)
        categorical.append(name)
    x.index = d._source_row_id.to_numpy()
    return x, categorical


def structural_probability(train_raw, visible, examples, known, query, values):
    a, cats = features(train_raw)
    b, _ = features(visible)
    x = pd.concat([a.loc[examples._source_row_id], b.loc[known._source_row_id]], ignore_index=True)
    y = np.concatenate([examples.target_pointId, known.target_pointId]).astype(int)
    model = CatBoostClassifier(iterations=300, depth=6, learning_rate=.1,
        loss_function='MultiClass', auto_class_weights='SqrtBalanced',
        random_seed=42, thread_count=8, verbose=100, allow_writing_files=False)
    model.fit(x, y, cat_features=cats,
        sample_weight=np.r_[np.ones(len(examples)), np.full(len(known), 4.)])
    return local.aligned_probabilities(model, b.loc[query._source_row_id], values)


def stage_probability(examples, train_raw, visible, query, values, seed):
    sparse = submit.sample_visible_rows(train_raw, submit.SPARSE_CONTEXT_RATE, seed=seed)
    def make(rows, source):
        p = local.build_safe_point_profiles(rows, source, values)
        st = build_stage_point_profiles(rows, source, values, p)
        return add_stage_features(local.make_X(rows, p, use_match_profile=True), st)
    x, q = make(examples, sparse), make(query, visible)
    model = local.train_point_model(x, examples.target_pointId, 'exact 300-iteration stage point')
    return local.aligned_probabilities(model, q, values)


def score(p, y, values):
    return float(f1_score(y, np.asarray(values)[p.argmax(1)], labels=values,
        average='macro', zero_division=0))


def bootstrap_matches(p, q, query, values, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(query.match.to_numpy() == m) for m in query.match.unique()]
    y = query.target_pointId.to_numpy()
    deltas = []
    for _ in range(500):
        ix = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        deltas.append(score(q[ix], y[ix], values) - score(p[ix], y[ix], values))
    return np.quantile(deltas, [.025, .975]).tolist()


def evaluate(raw, test, examples, av, pv, seed, device):
    cache = ROOT / f'validation_{seed}.npz'
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
    ti, vi = next(splitter.split(examples, groups=examples.match))
    e = examples.iloc[ti].copy()
    train_raw = raw[raw.match.isin(e.match.unique())].copy()
    valid_raw = raw[raw.match.isin(examples.iloc[vi].match.unique())].copy()
    assert set(train_raw.match).isdisjoint(valid_raw.match)
    visible, known, query = hybrid.make_virtual_data(valid_raw,
        test.groupby('rally_uid').size().to_numpy(), 30_000 + seed)
    assert not set(query._source_row_id).intersection(set(known._source_row_id))
    print(f'\nSPLIT {seed}: train={len(e)} known={len(known)} query={len(query)}', flush=True)
    if cache.exists():
        with np.load(cache) as z:
            assert np.array_equal(z['ids'], query.rally_uid)
            base, branch = z['base'], z['branch']
    else:
        stage = stage_probability(e, train_raw, visible, query, pv, 10_000 + seed)
        # Only visible prefixes reach the tensor builder, never valid_raw suffixes.
        _, mp = hybrid.build_joint_mtl_probability(raw, e, train_raw, visible,
            known, query, av, pv, seed, device)
        base = .14 * stage + .86 * mp
        branch = structural_probability(train_raw, visible, e, known, query, pv)
        np.savez_compressed(cache, base=base, branch=branch, ids=query.rally_uid,
            truth=query.target_pointId, match=query.match, stage=stage, mtl=mp)
    candidate = (1-WEIGHT)*base + WEIGHT*branch
    result = dict(seed=seed, queries=len(query), matches=int(query.match.nunique()),
        baseline_f1=score(base, query.target_pointId, pv),
        branch_f1=score(branch, query.target_pointId, pv),
        candidate_f1=score(candidate, query.target_pointId, pv),
        changed=int((base.argmax(1)!=candidate.argmax(1)).sum()))
    result['delta'] = result['candidate_f1'] - result['baseline_f1']
    result['match_bootstrap_95'] = bootstrap_matches(base, candidate, query, pv, seed)
    print(json.dumps(result), flush=True)
    return result


def generate(raw, test, examples, av, pv, device):
    safe_path = submit.SAFE_PATH
    before = hashlib.sha256(safe_path.read_bytes()).hexdigest()
    safe = pd.read_csv(safe_path)
    best = pd.read_csv('outputs/submission_exactbase_mtl_point086_actionSAFE.csv')
    query = test.groupby('rally_uid', sort=False).tail(1).reset_index(drop=True)
    stage = stage_probability(examples, raw, test, query, pv, 20261109)
    stage_labels = np.asarray(pv)[stage.argmax(1)]
    assert np.array_equal(stage_labels, safe.set_index('rally_uid').loc[query.rally_uid].pointId)
    mp = submit.joint_mtl_point_probability(raw, test, query, av, pv, device)
    base = .14*stage + .86*mp
    # Hardware differences must not silently change the established baseline.
    base_labels = np.asarray(pv)[base.argmax(1)]
    agreement = float(np.mean(base_labels == best.set_index('rally_uid').loc[query.rally_uid].pointId))
    print(f'Existing 086 reproduction agreement: {agreement:.6f}', flush=True)
    known = submit.public_known_multitask_transitions(test)
    branch = structural_probability(raw, test, examples, known, query, pv)
    np.savez_compressed(ROOT/'test_probabilities.npz', base=base, branch=branch,
        stage=stage, mtl=mp, ids=query.rally_uid, point_values=pv)
    if agreement != 1.:
        raise RuntimeError('Existing 086 not reproduced exactly; probabilities saved, no submission written.')
    pred = np.asarray(pv)[((1-WEIGHT)*base + WEIGHT*branch).argmax(1)]
    point = pd.Series(pred, index=query.rally_uid)
    output = safe.copy()
    output['pointId'] = output.rally_uid.map(point).astype(int)
    sample = pd.read_csv('data/sample_submission.csv')
    assert output.columns.tolist() == sample.columns.tolist()
    assert len(output)==len(sample) and output.rally_uid.is_unique
    assert set(output.rally_uid)==set(sample.rally_uid)
    assert not output.isna().any().any()
    assert output[['actionId','serverGetPoint']].equals(safe[['actionId','serverGetPoint']])
    assert output.pointId.isin(pv).all() and output.serverGetPoint.between(0,1).all()
    path = Path('outputs/submission_structural_point_v1_w015_base086.csv')
    with path.open('x') as f:
        output.to_csv(f, index=False)
    assert hashlib.sha256(safe_path.read_bytes()).hexdigest()==before
    print(f'CREATED {path}; changed vs086={(output.pointId!=best.pointId).sum()}', flush=True)


def mps_recheck(raw, test, examples, av, pv):
    """Reuse CPU CatBoost caches; recheck actual original MPS MTL backend."""
    import torch
    assert torch.backends.mps.is_available(), 'MPS access required'
    device = torch.device('mps')
    with np.load(ROOT/'test_probabilities.npz') as z:
        stage, branch, ids = z['stage'], z['branch'], z['ids']
    query = test.groupby('rally_uid', sort=False).tail(1).reset_index(drop=True)
    assert np.array_equal(ids, query.rally_uid)
    mp = submit.joint_mtl_point_probability(raw, test, query, av, pv, device)
    base = .14*stage + .86*mp
    best = pd.read_csv('outputs/submission_exactbase_mtl_point086_actionSAFE.csv')
    agreement = float(np.mean(np.asarray(pv)[base.argmax(1)] ==
        best.set_index('rally_uid').loc[ids].pointId.to_numpy()))
    np.savez_compressed(ROOT/'test_mps_probabilities.npz', base=base, branch=branch,
        mtl=mp, stage=stage, ids=ids, point_values=pv)
    print(f'MPS original 086 agreement: {agreement:.6f}', flush=True)
    if agreement != 1.:
        raise RuntimeError('MPS also failed exact reproduction; no CSV')
    results = []
    for seed in SEEDS + [777]:
        split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
        ti, vi = next(split.split(examples, groups=examples.match))
        e = examples.iloc[ti].copy()
        train_raw = raw[raw.match.isin(e.match.unique())].copy()
        valid = raw[raw.match.isin(examples.iloc[vi].match.unique())].copy()
        visible, known, q = hybrid.make_virtual_data(valid,
            test.groupby('rally_uid').size().to_numpy(), 30_000+seed)
        with np.load(ROOT/f'validation_{seed}.npz') as z:
            st, br = z['stage'], z['branch']
            assert np.array_equal(z['ids'], q.rally_uid)
        _, mt = hybrid.build_joint_mtl_probability(raw, e, train_raw, visible,
            known, q, av, pv, seed, device)
        bp = .14*st + .86*mt
        cp = .85*bp + .15*br
        np.savez_compressed(ROOT/f'validation_mps_{seed}.npz', base=bp,
            branch=br, ids=q.rally_uid, truth=q.target_pointId, match=q.match)
        r = dict(seed=seed, baseline_f1=score(bp,q.target_pointId,pv),
            candidate_f1=score(cp,q.target_pointId,pv),
            changed=int((bp.argmax(1)!=cp.argmax(1)).sum()))
        r['delta'] = r['candidate_f1']-r['baseline_f1']
        r['match_bootstrap_95'] = bootstrap_matches(bp,cp,q,pv,seed)
        results.append(r)
        (ROOT/'metrics_mps.json').write_text(json.dumps(results,indent=2))
        print(json.dumps(r),flush=True)
    passed = (np.mean([r['delta'] for r in results[:3]])>0 and
        sum(r['delta']>0 for r in results[:3])>=2 and results[-1]['delta']>0)
    if not passed:
        print('MPS validation gate failed; no CSV.',flush=True)
        return
    safe = pd.read_csv(submit.SAFE_PATH)
    before = hashlib.sha256(submit.SAFE_PATH.read_bytes()).hexdigest()
    output = safe.copy()
    output['pointId'] = output.rally_uid.map(pd.Series(
        np.asarray(pv)[(.85*base+.15*branch).argmax(1)],index=ids)).astype(int)
    assert not output.isna().any().any()
    assert output[['actionId','serverGetPoint']].equals(safe[['actionId','serverGetPoint']])
    path = Path('outputs/submission_structural_point_v1_w015_base086.csv')
    with path.open('x') as f:
        output.to_csv(f,index=False)
    assert hashlib.sha256(submit.SAFE_PATH.read_bytes()).hexdigest()==before
    print(f'CREATED {path}; changed vs086={(output.pointId!=best.pointId).sum()}',flush=True)


def main():
    ROOT.mkdir(exist_ok=True)
    raw, test = pd.read_csv('data/train.csv'), pd.read_csv('data/test.csv')
    for d in [raw, test]:
        d['_source_row_id'] = d.index.to_numpy(copy=True)
        d.sort_values(['rally_uid','strikeNumber'], inplace=True)
    examples = mtl.make_examples(raw)
    av, pv = sorted(examples.target_actionId.unique()), sorted(examples.target_pointId.unique())
    if '--mps-recheck' in sys.argv:
        mps_recheck(raw,test,examples,av,pv)
        return
    device = tr.get_device()
    print(f'Device={device}; fixed branch weight={WEIGHT}', flush=True)
    results = []
    for seed in SEEDS:
        results.append(evaluate(raw, test, examples, av, pv, seed, device))
        (ROOT/'metrics.json').write_text(json.dumps(results, indent=2))
    passed = np.mean([r['delta'] for r in results]) > 0 and sum(r['delta']>0 for r in results)>=2
    if passed:
        results.append(evaluate(raw, test, examples, av, pv, 777, device))
        passed = results[-1]['delta'] > 0
    (ROOT/'metrics.json').write_text(json.dumps(results, indent=2))
    if passed:
        generate(raw, test, examples, av, pv, device)
    else:
        print('REJECTED: validation gate failed; no submission generated.', flush=True)


if __name__ == '__main__':
    main()
