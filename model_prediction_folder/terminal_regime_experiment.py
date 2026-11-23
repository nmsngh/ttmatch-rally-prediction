"""Hierarchical point-zero / nonzero structural head, fixed seed and recipe.

Point zero is a near-terminal proxy, NOT an exact observed termination flag.
Query suffix/final-rally labels are never input features. No seed/blend sweep.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import model_prediction_folder.matched_context_experiment as mc
import model_prediction_folder.population_structure_validation as population
import model_prediction_folder.multitask_prefix_transformer_validation as mtl
import model_prediction_folder.transductive_prefix_transformer_validation as tr

ROOT=Path('outputs/terminal_regime_v1')
CONFIRMATION=282842


def dump(name,data):(ROOT/name).write_text(json.dumps(data,indent=2))


class TerminalRegimeMTL(mtl.MultiTaskPrefixTransformer):
    def __init__(self,sizes,na,np_):
        super().__init__(sizes,na,np_)
        self.regime_head=nn.Sequential(nn.LayerNorm(tr.EMBED_DIM),
            nn.Linear(tr.EMBED_DIM,tr.EMBED_DIM),nn.GELU(),nn.Dropout(tr.DROPOUT),nn.Linear(tr.EMBED_DIM,2))

    def forward(self,cat,num,length):
        parts=[e(cat[:,:,i]) for i,e in enumerate(self.embeddings)]
        x=self.token_projection(torch.cat(parts,dim=-1))+self.numeric_projection(num)
        pos=torch.arange(tr.MAX_LEN,device=x.device).unsqueeze(0)
        x=x+self.position_embedding(pos)
        z=self.encoder(x,src_key_padding_mask=pos>=length.unsqueeze(1))
        state=z.gather(1,(length-1).view(-1,1,1).expand(-1,1,tr.EMBED_DIM)).squeeze(1)
        return self.action_head(state),self.point_head(state)[:,1:],self.regime_head(state)


def probability(a,name):
    path=ROOT/f'{name}.npz'
    if path.exists():
        z=mc.read_npz(path);return z['action'],z['point'],z['zero']
    assert a['pv'][0]==0 and np.array_equal(a['pv'],np.arange(len(a['pv'])))
    ds=mc.dataset(a,a['av'],a['pv']);zero=ds.point.eq(0).long();nonzero=ds.point.gt(0)
    tr.set_seed(42)
    model=TerminalRegimeMTL(a['sizes'].tolist(),len(a['av']),len(a['pv'])).to(mc.DEVICE)
    action_loss=nn.CrossEntropyLoss(weight=mtl.class_weights(ds.action,len(a['av'])).to(mc.DEVICE))
    point_loss=nn.CrossEntropyLoss(weight=mtl.class_weights(ds.point[nonzero]-1,len(a['pv'])-1).to(mc.DEVICE))
    zero_loss=nn.CrossEntropyLoss(weight=mtl.class_weights(zero,2).to(mc.DEVICE))
    opt=torch.optim.AdamW(model.parameters(),lr=tr.LEARNING_RATE,weight_decay=1e-4)
    tr.set_seed(42);loader=DataLoader(mc.Indexed(ds),batch_size=tr.BATCH_SIZE,shuffle=True)
    for epoch in range(1,mtl.EPOCHS+1):
        model.train();total=0.
        for cat,num,length,action,point,outcome,index in loader:
            opt.zero_grad(set_to_none=True)
            al,pl,zl=model(cat.to(mc.DEVICE),num.to(mc.DEVICE),length.to(mc.DEVICE))
            point=point.to(mc.DEVICE);mask=point.gt(0)
            loss=action_loss(al,action.to(mc.DEVICE))+zero_loss(zl,point.eq(0).long())
            if mask.any():loss=loss+point_loss(pl[mask],point[mask]-1)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            total+=float(loss.item())*len(index)
        if epoch in [1,5,mtl.EPOCHS]:print(f'{name} hierarchical epoch {epoch} loss={total/len(ds):.5f}',flush=True)
    model.eval();actions=[];points=[];zeros=[]
    with torch.no_grad():
        for start in range(0,len(a['query_len']),tr.BATCH_SIZE):
            ix=slice(start,start+tr.BATCH_SIZE)
            al,pl,zl=model(torch.from_numpy(a['query_cat'][ix]).to(mc.DEVICE),
                torch.from_numpy(a['query_num'][ix]).to(mc.DEVICE),torch.from_numpy(a['query_len'][ix]).to(mc.DEVICE))
            z=zl.softmax(1)[:,1:2];p=torch.cat([z,(1-z)*pl.softmax(1)],dim=1)
            actions.append(al.softmax(1).cpu().numpy());points.append(p.cpu().numpy());zeros.append(z.cpu().numpy()[:,0])
    ap,pp,zp=np.concatenate(actions),np.concatenate(points),np.concatenate(zeros)
    assert np.isfinite(pp).all() and pp.min()>=0 and np.allclose(pp.sum(1),1,atol=1e-5)
    np.savez_compressed(path,action=ap,point=pp,zero=zp)
    return ap,pp,zp


def evaluate(raw,test,e,av,pv,split):
    a,stage,q=mc.prepare(raw,test,e,av,pv,split)
    source=population.source_for_split(e,split);target=test.groupby('rally_uid').tail(1).reset_index(drop=True)
    ba,bp=population.probability(a,source,target,split,'baseline')
    ca,cp,zp=probability(a,f'split{split}')
    r=population.compare(ba,bp,ca,cp,stage,q,av,pv,split,'terminal_regime',target)
    r['point_zero_auc']=float(roc_auc_score(q.target_pointId.eq(0),zp))
    r['point_zero_true_share']=float(q.target_pointId.eq(0).mean())
    return r


def main():
    ROOT.mkdir(exist_ok=True);assert torch.backends.mps.is_available(),'MPS required'
    protocol=dict(source_sha=mc.sha(__file__),development=mc.DEVELOPMENT,confirmation=CONFIRMATION,
        losses='action CE + balanced zero CE + conditional nonzero CE',seed=42,
        threshold='same action/point component >=.02 in all development splits and confirmation',
        point_zero_is_proxy=True,output_blend='unchanged .14 stage + .86 model')
    if (ROOT/'protocol.json').exists():assert json.loads((ROOT/'protocol.json').read_text())==protocol
    else:dump('protocol.json',protocol)
    manifest={str(p):mc.sha(p) for p in Path('outputs').glob('*.csv')};dump('original_submissions.json',manifest)
    raw,test=pd.read_csv('data/train.csv'),pd.read_csv('data/test.csv')
    for d in [raw,test]:d['_source_row_id']=d.index.to_numpy()
    raw=raw.sort_values(['rally_uid','strikeNumber']);test=test.sort_values(['rally_uid','strikeNumber'])
    e=mtl.make_examples(raw);av,pv=sorted(e.target_actionId.unique()),sorted(e.target_pointId.unique())
    results=[]
    try:
        for split in mc.DEVELOPMENT:
            results.append(evaluate(raw,test,e,av,pv,split));dump('development.json',results)
        strong=[c for c in ['action','point'] if all(r[f'{c}_delta']>=.02 for r in results)]
        decision=dict(strong_components=strong,
            mean_action_delta=float(np.mean([r['action_delta'] for r in results])),
            mean_point_delta=float(np.mean([r['point_delta'] for r in results])),
            development_passed=bool(strong))
        if strong:
            r=evaluate(raw,test,e,av,pv,CONFIRMATION);dump('confirmation.json',r)
            decision['confirmed_components']=[c for c in strong if r[f'{c}_delta']>=.02]
        dump('decision.json',decision);print('DECISION '+json.dumps(decision),flush=True)
    finally:
        assert all(Path(p).exists() and mc.sha(p)==h for p,h in manifest.items())
        dump('preservation.json',dict(existing_csv_unchanged=len(manifest),new_csv=False))


if __name__=='__main__':main()
