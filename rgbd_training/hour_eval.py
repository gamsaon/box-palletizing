"""Recorded-zone comparison and independent diagnostic splits. No control interface."""
from collections import Counter
import numpy as np
import torch

import check_box_sizes as check
import train_catalog as base
from validate_catalog import summary, batches_archive, perturb
from hour_data import REAL, PREVIOUS, block_ids, read, scenes, zone_split
from hour_fit import atomic_npz, score


def reference():
    path=PREVIOUS/'long_3.npz'
    info=read(PREVIOUS/'progress.json')
    assert info['winner']=='long' and scenes.sha(PREVIOUS/'box_catalog.pt')==info['result']
    with np.load(path,allow_pickle=False) as saved:
        prior={k:saved[k] for k in ['prob','truth','direct','combined']}
    assert prior['prob'].shape==(REAL,13)
    assert np.array_equal(np.array(base.KEYS)[prior['prob'].argmax(1)],prior['direct'])
    assert (prior['direct']==prior['truth']).sum()==2916
    assert (prior['combined']==prior['truth']).sum()==3114
    return prior


def paired(rows,truth,before,after):
    """Cluster bootstrap of paired differences. 30 frames are one physical placement."""
    hit_a=(before==truth).reshape(len(rows),30).sum(1)
    hit_b=(after==truth).reshape(len(rows),30).sum(1)
    diff=hit_b-hit_a
    rng=np.random.default_rng(17291217)
    sims=diff[rng.integers(0,len(rows),(10000,len(rows)))].mean(axis=1)*100/30
    return dict(delta=int(diff.sum()),pp=100*float(diff.mean())/30,
                ci95_pp=np.percentile(sims,[2.5,97.5]).tolist(),
                improved=int((diff>0).sum()),tied=int((diff==0).sum()),worse=int((diff<0).sum()),
                gained_majority=int(((hit_a<=15)&(hit_b>15)).sum()),
                lost_majority=int(((hit_a>15)&(hit_b<=15)).sum()))


class Comparison:
    def __init__(self,t):
        self.t=t
        self.d=d=t.d
        self.root=d.root
        self.eval_dir=self.root/'evaluation'
        self.eval_dir.mkdir(exist_ok=True)
        self.prev=reference()
        assert np.array_equal(self.prev['truth'],d.truth)
        with np.load(check.ROOT/'replay.npz',allow_pickle=False) as aux, np.load(
                       base.OUT/'predictions.npz',allow_pickle=False) as cached:
            self.args=[cached['projection'],aux['zone_prob'],aux['rect'],aux['cost']]
        replay=check.merge(self.prev['direct'],*self.args)['combined']
        assert np.array_equal(self.prev['combined'],replay)
        self.baseline=self.assess('baseline',self.prev['prob'],{})
        # For each known exposure try all 13 possible CNN labels through the
        # frozen downstream rule. This is a diagnostic bound, never an input.
        oracle=check.merge(d.truth,*self.args)['combined']
        possible=np.zeros(REAL,dtype=bool)
        for key in base.KEYS:
            trial=check.merge(np.full(REAL,key),*self.args)['combined']
            possible|=(trial==d.truth)
        upper=dict(max_correct=int(possible.sum()),oracle_correct=int((oracle==d.truth).sum()),
                   trials=13*REAL,indices=np.flatnonzero(~possible).tolist(),
                   placements=dict(Counter(d.rows[i//30]['name'] for i in np.flatnonzero(~possible))),
                   scope='Existing fixed fusion and cached out-of-zone evidence only, not a measured score.')
        assert upper['max_correct']>=self.baseline['combined']
        scenes.write(self.eval_dir/'fusion_bound.json',upper)
        self.bound=upper

    def assess(self,tag,prob,members):
        d=self.d
        assert prob.shape==(REAL,13)
        direct=d.keys[prob.argmax(1)]
        merged=check.merge(direct,*self.args)['combined']
        detail=summary(d.rows,direct)
        combined=summary(d.rows,merged)
        stats=dict(name=tag,direct=detail['correct'],combined=combined['correct'],
                   majority=detail['majority'],full=detail['all'],macro=detail['macro'],
                   combined_majority=combined['majority'],nll=score(prob,d.target[:REAL,0])['nll'],
                   families={k:int(((direct==d.truth)&(d.family==k)).sum()) for k in 'BCH'},
                   qualified=bool(detail['correct']>2916 and combined['correct']>=3114),
                   delta=paired(d.rows,d.truth,self.prev['direct'],direct),
                   combined_delta=paired(d.rows,d.truth,self.prev['combined'],merged))
        failed=[]
        for i,r in enumerate(d.rows):
            p=slice(i*30,i*30+30)
            if detail['per_placement'][i]!=30 or combined['per_placement'][i]!=30:
                failed.append(dict(name=r['name'],key=r['key'],zone=r['zone'],color=r['color'],
                                   pose=r['pose'],direct=detail['per_placement'][i],
                                   combined=combined['per_placement'][i],
                                   miss=dict(Counter(k for k in direct[p].tolist() if k!=r['key']))))
        path=self.eval_dir/(tag+'.npz')
        atomic_npz(path,prob=prob,direct=direct,combined=merged,truth=d.truth)
        scenes.write(self.eval_dir/(tag+'.json'),
                     dict(summary=stats,models=members,direct=detail,combined=combined,missed=failed,
                          predictions_sha256=scenes.sha(path)))
        return stats

    def fit_models(self,label,profile,epochs,seeds,ids):
        if profile=='blend':
            assert isinstance(epochs,dict) and len(epochs)==2
            return [name for recipe,count in epochs.items()
                    for name in self.fit_models(label,recipe,count,seeds,ids)]
        names=[]
        for seed in seeds:
            name=f'{label}_{profile}_e{epochs}_{seed}'
            self.t.fit(name,profile,seed,ids,epochs=epochs,hold_sim=label in ('zone2','zone4'))
            names.append(name)
        return names

    def models(self,names,ids,test):
        assert set(ids).isdisjoint(test)
        for name in names:
            info=self.t.state(name)
            assert info['config']['train']==sorted(ids) and not info['config']['validation']
            reserve=len(self.d.sim_idx) if info['config']['hold_sim'] else 0
            assert info['summary']['score']['coverage']==self.d.n-REAL+30*len(ids)-reserve
        return [self.t.restore(n) for n in names]

    def predict(self,names,ids,test,transforms=((0.,False),)):
        nets=self.models(names,ids,test)
        idx=block_ids(test)
        gpu=torch.as_tensor(idx,device='cuda')
        p=base.probabilities(nets,*(x[gpu] for x in self.t.real),transforms=transforms)
        return idx,p

    def zones(self,tag,plan,seeds):
        all_p=np.zeros((REAL,13),'f')
        seen=np.zeros(REAL,'i')
        compiled={}
        for z in (2,4):
            training,test=zone_split(self.d.rows,z)
            profile,epochs=plan[z]
            names=self.fit_models('zone'+str(z),profile,epochs,seeds,training)
            idx,p=self.predict(names,training,test)
            assert (self.d.zone[idx]!=z).all()
            all_p[idx]=p
            seen[idx]+=1
            compiled[str(z)]=names
        assert (seen==1).all()
        result=self.assess(tag,all_p,compiled)
        return result,compiled

    def synthetic_check(self,by_zone):
        # Evaluate earlier and new zone models on the same random paired
        # scenes excluded from the inner and outer fits, before all-data refit.
        d=self.d
        gt=d.target[d.sim_idx,0]
        old=np.zeros((len(gt),13),'f')
        new=np.zeros_like(old)
        seen=np.zeros(len(gt),'i')
        real_prob={k:np.zeros((REAL,13),'f') for k in ('old_seen','old_test','new_seen','new_test')}
        for z in (2,4):
            train,test=zone_split(d.rows,z)
            earlier=[]
            for seed in base.SEEDS:
                file=PREVIOUS/'models'/f'long_{z}_{seed}.pt'
                params=torch.load(file,weights_only=True,map_location='cpu')
                meta=params['meta']
                assert meta['plan']==base.sha(PREVIOUS/'plan.json')
                assert [i for i in meta['ids'] if i<104]==train and meta['seed']==seed
                net=base.new_net('cuda')
                net.load_state_dict(params['params'])
                earlier.append(net.eval())
            members=by_zone[str(z)]
            assert all(self.t.state(n)['config']['hold_sim'] for n in members)
            current=self.models(members,train,test)
            # Compare previously seen and held-out real positions on the
            # exact same model in eval mode. No classifier updates here.
            for tag,networks in [('old',earlier),('new',current)]:
                for role,placements in [('seen',train),('test',test)]:
                    ri=block_ids(placements)
                    gi=torch.as_tensor(ri,device='cuda')
                    real_prob[tag+'_'+role][ri]=base.probabilities(networks,*(x[gi] for x in self.t.real))
            ids=np.flatnonzero(d.sim_zones!=z)
            gpu=torch.as_tensor(ids,device='cuda')
            tensors=[a[gpu] for a in self.t.synthetic]
            old[ids]=base.probabilities(earlier,*tensors)
            new[ids]=base.probabilities(current,*tensors)
            seen[ids]+=1
        assert (seen==1).all()
        gaps={}
        for tag in ('old','new'):
            own=score(real_prob[tag+'_seen'],d.target[:REAL,0])
            other=score(real_prob[tag+'_test'],d.target[:REAL,0])
            gaps[tag]=dict(train=own,held=other,gap_pp=(own['acc']-other['acc'])*100)
        assert np.array_equal(real_prob['old_test'].argmax(1),self.prev['prob'].argmax(1))
        scenes.write(self.eval_dir/'real_gap.json',gaps)
        atomic_npz(self.eval_dir/'real_gap.npz',**real_prob,truth=d.truth)
        buckets=(d.sim_angles//15).astype(int)
        def counts(prob,idx):
            return [int(((prob.argmax(1)==gt)&idx).sum()),int(idx.sum())]
        split={}
        for tag,prob in [('old',old),('new',new)]:
            split[tag]=dict(overall=score(prob,gt),
                            by_angle=[counts(prob,buckets==j) for j in range(24)],
                            by_key={key:counts(prob,gt==j) for j,key in enumerate(base.KEYS)})
        scenes.write(self.eval_dir/'synthetic.json',split)
        atomic_npz(self.eval_dir/'synthetic.npz',old=old,new=new,truth=gt,yaw=d.sim_angles,ids=d.sim_idx)
        return dict(before=split['old']['overall']['correct'],after=split['new']['overall']['correct'],n=len(gt)),gaps

    def colour_test(self,recipe,epochs,seeds):
        rows=self.d.rows
        all_p=np.zeros((REAL,13),'f')
        seen=np.zeros(REAL,'i')
        detail={}
        for col in ('white','black'):
            train=[i for i,r in enumerate(rows) if r['color']==col]
            test=[i for i,r in enumerate(rows) if r['color']!=col]
            assert len(train)==len(test)==52
            names=self.fit_models('color_'+col,recipe,epochs,seeds,train)
            ix,p=self.predict(names,train,test)
            all_p[ix]=p
            seen[ix]+=1
            detail[col]=dict(train=train,test=test,models=names,stats=score(p,self.d.target[ix,0]))
        assert (seen==1).all()
        info=summary(rows,self.d.keys[all_p.argmax(1)])
        scenes.write(self.eval_dir/'color.json',dict(folds=detail,direct=info))
        atomic_npz(self.eval_dir/'color.npz',prob=all_p,truth=self.d.truth)
        return dict(correct=info['correct'],n=info['n'],majority=info['majority'],split=info['subsets']['color'])

    def angle_test(self,recipe,epochs,seeds):
        # Earlier audit fixed these folds from the physical silhouettes.
        # Every real box within the five-degree exclusion gap is absent.
        source=base.BASE/'runs'/'angle_audit'/'plan.json'
        fixed=read(source)
        assert fixed['rows']==self.d.rows and fixed['reference']==base.sha(base.REF)
        seen=np.zeros(REAL,'i')
        probs=np.zeros((REAL,13),'f')
        detail={}
        for split in fixed['folds']:
            train,test=split['train'],split['test']
            assert split['gap']>=5.0 and set(train).isdisjoint(split['omitted'])
            assert all(self.d.rows[i]['key'].startswith('box') for i in test)
            names=self.fit_models(split['name'],recipe,epochs,seeds,train)
            ix,p=self.predict(names,train,test)
            probs[ix]=p
            seen[ix]+=1
            detail[split['name']]=dict(models=names,gap=split['gap'],train=train,test=test,
                    excluded=split['omitted'],stats=score(p,self.d.target[ix,0]))
        take=self.d.family=='B'
        assert (seen==take.astype('i')).all() and take.sum()==1920
        idx=np.flatnonzero(take)
        rows=[r for r in self.d.rows if r['key'].startswith('box')]
        info=summary(rows,self.d.keys[probs[take].argmax(1)])
        scenes.write(self.eval_dir/'angle.json',dict(source=scenes.sha(source),folds=detail,direct=info))
        atomic_npz(self.eval_dir/'angle.npz',prob=probs[take],truth=self.d.truth[take],indices=idx)
        return dict(correct=info['correct'],n=info['n'],majority=info['majority'],
                    split={k:[v['stats']['correct'],v['stats']['n']] for k,v in detail.items()})

    def perturbations(self,by_zone):
        # Same perturbation sequence as the previous replay, recomputing
        # foreground support from the perturbed frame. Don't use cached
        # geometry/box scores computed on unperturbed images here.
        seen=np.zeros(REAL,'i')
        report={}
        for z in (2,4):
            ids,test=zone_split(self.d.rows,z)
            names=by_zone[str(z)]
            nets=self.models(names,ids,test)
            ix=block_ids(test)
            seen[ix]+=1
            for c in ['rotate45','rotate90','depth_patch','depth_noise','depth_missing','dim','bright']:
                if c in ('rotate45','rotate90'):
                    q=torch.as_tensor(ix,device='cuda')
                    tensors=[x[q] for x in self.t.real]
                    angle=np.pi/(4 if c=='rotate45' else 2)
                    p=base.probabilities(nets,*tensors,transforms=((angle,False),))
                    ok=np.ones(len(ix),bool)
                else:
                    x,xy,ok=perturb(self.d.pixels[ix],self.d.zone[ix],c,20261217+z)
                    p=base.probabilities(nets,*base.tensor_data(x,xy))
                labels=np.where(ok,self.d.keys[p.argmax(1)],'-')
                report.setdefault(c,np.full(REAL,'-',dtype='<U8'))[ix]=labels
        assert (seen==1).all()
        results={k:summary(self.d.rows,v) for k,v in report.items()}
        scenes.write(self.eval_dir/'perturbations.json',results)
        atomic_npz(self.eval_dir/'perturbations.npz',**report,truth=self.d.truth)
        return {k:[v['correct'],v['n'],v['majority'],v['missing']] for k,v in results.items()}


def archive(nets):
    # Separate recordings provide blank/family labels only. Never count them
    # as extra known-size validation shots.
    out={}
    for name,family,frames in batches_archive():
        z=int(name[-1])
        pred=check.predict(nets,frames,[z]*len(frames),'cuda')
        out[name]=dict(truth_family=family,n=len(frames))
        for kind in ['direct','combined']:
            values=pred[kind].tolist()
            out[name][kind]=dict(correct=sum(base.FAMILIES.get(k,'-')==family for k in values),
                                 labels=dict(Counter(values)))
    assert sum(v['n'] for v in out.values())==350
    return out
