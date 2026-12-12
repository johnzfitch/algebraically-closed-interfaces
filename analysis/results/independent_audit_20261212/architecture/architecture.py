"""Exploratory diagnostics after the four-block audit. No Inkling main results read.
Compare full word log losses from raw teacher-forced token records, with matched
targets and held-out positions. Inkling inspection is limited to the final
Atomic and IID calibration array schema and answer headers.
"""
from common import *
from estimates import ci
from statistics import mean

def measure(d):
    digests={}; words=[]; seeds=[]; headers=[]; contrasts=[]; aggregates=[]
    def load(att,sp):
        p=att/'eval'/f"step_{read(att/'done.json')['steps']:06d}"/(sp+'.npz')
        digests[p.as_posix()]=sha(p)
        with np.load(p,allow_pickle=False) as f: return {k:f[k] for k in f.files}
    def word(z,row,idx):
        u,v=z['item_offsets'][row:row+2]
        ix=np.flatnonzero(z['word_index'][u:v]==idx)+u
        assert len(ix)>0 and (np.diff(ix)==1).all()
        return dict(ids=z['target_ids'][ix].tolist(),offset=int(ix[0]),loss=-sum(z['target_logprob'][ix].tolist()),
            greedy=bool(np.array_equal(z['argmax_ids'][ix],z['target_ids'][ix])))
    for m,n in NS.items():
        for s in range(n):
            src=seedroot(s)/'k2'
            paths={sp:src/('test_'+sp+'.jsonl') for sp in ['atomic','atomic_only','iid','pair']}
            digests.update(inputs(paths.values()))
            data={sp:list(lines(p)) for sp,p in paths.items()}
            arm={}; matched={}
            for a in ARMS:
                att=attempt(m,s,a); losses=defaultdict(list)
                if a in 'ULX':
                    basic=load(att,'atomic')
                    where=7 if a=='L' else 10
                    singleton={(x['prog'][0],x['phr'][0]):(x['id'],word(basic,i,where)) for i,x in enumerate(data['atomic'])}
                    assert len(singleton)==90
                for sp in ('iid','pair','atomic_only'):
                    if sp=='atomic_only' and a=='P': continue
                    z=load(att,sp)
                    assert z['gen_was_generated'].all()
                    for j,t in enumerate(data[sp]):
                        if sp=='atomic_only' and t['atomic_pos']!=[0]: continue
                        meta=dict(model=m,seed=s,arm=a,split=sp,id=t['id'],row=j+1)
                        pos=(1,2) if sp=='iid' else (t['heldout_pos'][0]+1,) if sp=='pair' else (1,)
                        for h in pos:
                            namepos=2*h if a=='P' else 9*h if a=='L' else 9*h-2
                            u=word(z,j,namepos)
                            key=(sp,j,h)
                            assert matched.setdefault(key,u['ids'])==u['ids']
                            losses[sp+'_name'].append(u['loss'])
                            losses[sp+'_name_wrong'].append(int(not u['greedy']))
                            words.append(dict(**meta,kind='primitive',step=h+1,**u))
                        if a=='P' or sp=='iid' or (sp=='pair' and t['heldout_pos']!=[0]): continue
                        at_id,ref=singleton[t['prog'][0],t['phr'][0]]
                        field=word(z,j,7 if a=='L' else 13)
                        assert field['ids']==ref['ids']
                        words.append(dict(**meta,kind='first_output_field',step=(1 if a=='L' else 2),
                               **field,atomic_id=at_id,atomic_offset=ref['offset'],atomic_loss=ref['loss'],
                               atomic_greedy=ref['greedy'],depth=t['depth']))
                        losses[sp+'_out'].append(field['loss'])
                        losses[sp+'_return'].append(ref['loss'])
                        losses[sp+'_transfer'].append(field['loss']-ref['loss'])
                        losses[sp+'_wrong'].append(int(not field['greedy']))
                        if t['depth']==3:losses[sp+'_transfer_d3'].append(field['loss']-ref['loss'])
                assert len(losses['iid_name'])==600 and len(losses['pair_name'])==300
                if a!='P': assert len(losses['pair_transfer'])==150 and len(losses['atomic_only_transfer'])==72
                score=arm[a]={k:mean(t) for k,t in losses.items()}
                score['name_gap']=score['pair_name']-score['iid_name']
                score['name_wrong_gap_pp']=100*(score['pair_name_wrong']-score['iid_name_wrong'])
                if a!='P':
                    score['field_gap']=score['atomic_only_transfer']-score['pair_transfer']
                    score['field_gap_d3']=score['atomic_only_transfer_d3']-score['pair_transfer_d3']
                seeds.append(dict(model=m,seed=s,arm=a,**score))
            contrast=dict(model=m,seed=s)
            for key in ['name_gap','name_wrong_gap_pp','field_gap','field_gap_d3']:
                pairs=['PU','XU','XL'] if key.startswith('name') else ['XU','XL']
                for i,j in pairs:contrast[key+'_'+i+j]=arm[i][key]-arm[j][key]
            contrasts.append(contrast)
    for m in [*MODELS,'Pretrained']:
        models=PRE if m=='Pretrained' else [m]
        for key in list(contrasts[0])[2:]:
            v=[mean(t[key] for t in contrasts if t['model'] in models and t['seed']==s)
                for s in range(20 if m=='Scratch' else 8)]
            aggregates.append(dict(model=m,metric=key,**ci(v)))
    for s in [901,902,903]:
        for a in ARMS:
            root=Path('runs/exp1/calib_n2000/inkling-2-mini/k2')/a/f'seed{s}'
            att,=[p for p in root.glob('attempt_*') if (p/'done.json').is_file()]
            for sp in ('atomic','iid'):
                z=load(att,sp)
                g=z['gen_ids']; go=z['gen_offsets']; o=z['item_offsets']
                hdr=[tuple(z['target_ids'][p:p+2].tolist()) for p in o[:-1]]
                actual=[tuple(g[p:min(p+2,q)].tolist()) for p,q in zip(go,go[1:])]
                assert len(set(hdr))==1 and z['gen_was_generated'].all()
                headers.append(dict(seed=s,arm=a,split=sp,n=len(hdr),expected=hdr[0],
                    different=sum(x!=y for x,y in zip(hdr,actual,strict=True)),observed=sorted(Counter(actual).items()),
                    topk_width=z['topk_ids'].shape[1],n_positions=len(z['target_ids']),
                    complete_topk_rows=int(np.isfinite(z['topk_logprobs']).all(axis=1).sum()),
                    target_finite=bool(np.isfinite(z['target_logprob']).all()),path=att))
    save(d/'inputs.json',digests)
    table(d/'items.csv',words);table(d/'seeds.csv',seeds);table(d/'contrasts.csv',contrasts)
    table(d/'summary.csv',aggregates);table(d/'calibration_headers.csv',headers)
    for row in aggregates:
        if row['metric'] in ['name_gap_PU','name_wrong_gap_pp_PU','field_gap_XL','field_gap_d3_XL']:
            print(row['model'],row['metric'],row['mean'],row['ci95'],row['n_pos'])
    print('headers',sum(r['n'] for r in headers),sum(r['different'] for r in headers),'complete top20',
       sum(r['complete_topk_rows'] for r in headers),sum(r['n_positions'] for r in headers))
if __name__=='__main__':launch(measure)
