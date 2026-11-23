"""Visible-only match/player/pair/score/stage/prefix population audit."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import model_prediction_folder.multitask_prefix_transformer_validation as mtl

ROOT=Path('outputs/population_structure_v1')
DIMENSIONS=['target_player','current_player','pair','score_state','score_pressure','stage','prefix_bucket']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def features(d):
    x=d.copy()
    x['target_player']=x.gamePlayerOtherId.astype(str)
    x['current_player']=x.gamePlayerId.astype(str)
    lo=x[['scoreSelf','scoreOther']].min(axis=1).astype(int)
    hi=x[['scoreSelf','scoreOther']].max(axis=1).astype(int)
    x['score_state']=lo.astype(str)+':'+hi.astype(str)
    x['score_pressure']=np.select([lo.ge(10),hi.ge(10),hi.ge(7)],['deuce','game_point_zone','late'],default='early_mid')
    pa=x[['gamePlayerId','gamePlayerOtherId']].min(axis=1).astype(int)
    pb=x[['gamePlayerId','gamePlayerOtherId']].max(axis=1).astype(int)
    x['pair']=pa.astype(str)+':'+pb.astype(str)
    x['stage']=np.select([x.strikeNumber.eq(1),x.strikeNumber.eq(2)],['return','third'],default='four_plus')
    x['prefix_bucket']=np.select([x.strikeNumber.eq(1),x.strikeNumber.eq(2),x.strikeNumber.le(4),x.strikeNumber.le(8)],['1','2','3-4','5-8'],default='9+')
    x['player_score_stage']=x.target_player+'|'+x.score_state+'|'+x.stage
    x['pair_score_stage']=x.pair+'|'+x.score_state+'|'+x.stage
    return x


def population_weights(source,target):
    """Fixed geometric mean density ratio; no labels or model scores used."""
    # Player is averaged over both roles; stage/prefix each get half the
    # feature-block contribution to avoid counting early-shot state twice.
    logs=[];powers=[]
    for col,power in [('target_player',.5),('current_player',.5),('pair',1.),
        ('score_state',1.),('stage',.5),('prefix_bucket',.5)]:
        a=source[col].value_counts();b=target[col].value_counts()
        prior=source[col].map(a).to_numpy(float)/len(source)
        tc=source[col].map(b).fillna(0).to_numpy(float)
        smoothed=(tc+50.*prior)/(len(target)+50.)
        ratio=np.clip(smoothed/np.maximum(prior,1e-12),.25,4.)
        logs.append(np.log(ratio));powers.append(power)
    w=np.exp(np.average(logs,axis=0,weights=powers)).astype(np.float32)
    w/=w.mean()
    return w


def match_rank(source,target):
    """Fixed nearest-test-match descriptor distance, using visible covariates."""
    def profiles(frame):
        out=[]
        for match,d in frame.groupby('match'):
            out.append(dict(match=int(match),sex=int(d.sex.mode().iloc[0]),
                players=set(d.gamePlayerId)|set(d.gamePlayerOtherId),
                score=d.score_pressure.value_counts(normalize=True).to_dict(),
                stage=d.stage.value_counts(normalize=True).to_dict(),
                prefix=d.prefix_bucket.value_counts(normalize=True).to_dict(),n=len(d)))
        return out
    def tv(a,b):return .5*sum(abs(a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))
    targets=profiles(target);rows=[]
    for a in profiles(source):
        distances=[]
        for b in targets:
            j=len(a['players']&b['players'])/len(a['players']|b['players'])
            distance=float(a['sex']!=b['sex'])+.5*(1-j)+.25*tv(a['score'],b['score'])+.125*tv(a['stage'],b['stage'])+.125*tv(a['prefix'],b['prefix'])
            distances.append((distance,b['match'],j))
        distance,nearest,j=min(distances)
        rows.append(dict(match=a['match'],nearest_test_match=nearest,distance=distance,
            player_jaccard=j,source_examples=a['n']))
    return pd.DataFrame(rows).sort_values(['distance','match']).reset_index(drop=True)


def main():
    ROOT.mkdir(exist_ok=True)
    manifest={str(p):sha(p) for p in Path('outputs').glob('*.csv')}
    raw,test=pd.read_csv('data/train.csv'),pd.read_csv('data/test.csv')
    raw=raw.sort_values(['rally_uid','strikeNumber']);test=test.sort_values(['rally_uid','strikeNumber'])
    e=features(mtl.make_examples(raw));q=features(test.groupby('rally_uid').tail(1).reset_index(drop=True))
    tables=[];summary=[]
    for col in DIMENSIONS+['player_score_stage','pair_score_stage']:
        a=e[col].value_counts();b=q[col].value_counts();levels=sorted(set(a.index)|set(b.index))
        tv=.5*sum(abs(a.get(k,0)/len(e)-b.get(k,0)/len(q)) for k in levels)
        support=q[col].map(a).fillna(0)
        summary.append(dict(dimension=col,train_groups=len(a),test_groups=len(b),total_variation=tv,
            test_row_seen_share=float(support.gt(0).mean()),test_row_support20_share=float(support.ge(20).mean()),
            test_row_support50_share=float(support.ge(50).mean()),test_support_median=float(support.median())))
        for key in levels:
            tables.append(dict(dimension=col,group=key,train_count=int(a.get(key,0)),test_count=int(b.get(key,0)),
                train_share=a.get(key,0)/len(e),test_share=b.get(key,0)/len(q)))
    pd.DataFrame(tables).to_csv(ROOT/'population_groups.csv',index=False)
    pd.DataFrame(summary).to_csv(ROOT/'coverage_and_shift.csv',index=False)
    rank=match_rank(e,q);rank.to_csv(ROOT/'nearest_test_match.csv',index=False)
    w=population_weights(e,q)
    pd.DataFrame(dict(rally_uid=e.rally_uid,match=e.match,strikeNumber=e.strikeNumber,weight=w)).to_csv(ROOT/'example_population_weights.csv',index=False)
    # Match and player counts compare complete train with visible test;
    # explicitly label this sampling distinction.
    matches=[]
    for name,d in [('complete_train',raw),('visible_test',test)]:
        for match,g in d.groupby('match'):
            matches.append(dict(source=name,match=match,sex=g.sex.iloc[0],rows=len(g),
                rallies=g.rally_uid.nunique(),games=g.numberGame.nunique(),
                players=':'.join(map(str,sorted(set(g.gamePlayerId)|set(g.gamePlayerOtherId)))),
                score_max=float(g[['scoreSelf','scoreOther']].max().max())))
    pd.DataFrame(matches).to_csv(ROOT/'match_inventory.csv',index=False)
    actual_players=set(q.gamePlayerId)|set(q.gamePlayerOtherId)
    shared_players=actual_players&(set(raw.gamePlayerId)|set(raw.gamePlayerOtherId))
    record=dict(train_examples=len(e),test_queries=len(q),train_matches=int(raw.match.nunique()),
        test_matches=int(test.match.nunique()),match_id_overlap=len(set(raw.match)&set(test.match)),
        test_players=len(actual_players),test_players_seen_in_train=len(shared_players),
        source_player_total=len(set(raw.gamePlayerId)|set(raw.gamePlayerOtherId)),
        population_weight_min=float(w.min()),population_weight_max=float(w.max()),
        population_weight_ess=float(w.sum()**2/(w@w)),
        top_half_train_match_count=int(np.ceil(len(rank)/2)),
        exact_player_pair_nearest_match_share=float(rank.player_jaccard.eq(1).mean()),
        median_nearest_match_distance=float(rank.distance.median()),
        existing_submission_csv_unchanged=len(manifest),hidden_test_targets_used=False)
    assert all(Path(p).exists() and sha(p)==h for p,h in manifest.items())
    (ROOT/'audit.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2));print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()
