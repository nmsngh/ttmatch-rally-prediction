"""Deterministic sparse validation cohorts with explicit prefix quotas.

Targets never influence sampling. Full rally length is used only to check
that a requested prefix has an observed next row. Assign longest requests
first to uniformly sampled eligible rallies. Unlike per-rally truncation,
this preserves global length quotas or fails explicitly on infeasibility.
"""
import numpy as np
import pandas as pd
from model_prediction_folder.history_profile_selection_validation import select_one_third_of_rallies


def make_sparse_matched_virtual_data(valid_raw, observed_lengths, seed):
    selected=select_one_third_of_rallies(valid_raw,70_000+seed)
    rallies={uid:g.sort_values('strikeNumber').reset_index(drop=True)
        for uid,g in selected.groupby('rally_uid',sort=False) if len(g)>=2}
    keys=list(rallies)
    capacities=np.array([len(rallies[k])-1 for k in keys])
    target=np.sort(np.asarray(observed_lengths,dtype=int))
    requested=target[np.linspace(0,len(target)-1,len(keys)).round().astype(int)]
    rng=np.random.default_rng(90_000+seed)
    available=np.ones(len(keys),dtype=bool)
    assignments=[]
    for length in sorted(requested,reverse=True):
        eligible=np.flatnonzero(available & (capacities>=length))
        if not len(eligible):
            raise ValueError(f'Infeasible prefix quota {length}; no silent shortening allowed')
        i=int(rng.choice(eligible));available[i]=False
        assignments.append((keys[i],int(length)))
    visible_parts=[];known_parts=[];queries=[]
    for uid,length in assignments:
        rally=rallies[uid]
        visible=rally.iloc[:length].copy()
        query=visible.tail(1).copy()
        query['target_actionId']=int(rally.iloc[length].actionId)
        query['target_pointId']=int(rally.iloc[length].pointId)
        visible_parts.append(visible);queries.append(query)
        if length>1:
            known=visible.iloc[:-1].copy()
            known['target_actionId']=visible.actionId.shift(-1).iloc[:-1].to_numpy()
            known['target_pointId']=visible.pointId.shift(-1).iloc[:-1].to_numpy()
            known_parts.append(known)
    visible=pd.concat(visible_parts,ignore_index=True)
    known=pd.concat(known_parts,ignore_index=True)
    query=pd.concat(queries,ignore_index=True).sort_values('rally_uid').reset_index(drop=True)
    for d in [known,query]:
        d['target_actionId']=d.target_actionId.astype(int)
        d['target_pointId']=d.target_pointId.astype(int)
    assert np.array_equal(np.sort(visible.groupby('rally_uid').size()),requested)
    assert set(query._source_row_id).isdisjoint(known._source_row_id)
    return visible,known,query
