"""Own recomputation of outcome metrics (independent of pilot_compare.py)."""
import numpy as np, json, sys
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/'
OFF=100
SEGS={'hold1':(30,59),'rise1':(60,104),'carry':(105,209),'hold2':(255,284),'rise2':(285,324)}
TMAX=10000
def episodes(d):
    eid=d['episode_id']; N=len(eid)
    b=np.flatnonzero(np.diff(eid)!=0)+1; starts=np.r_[0,b]; ends=np.r_[b,N]
    return starts, ends
out={}
for n in ['BASE','CAP','G1S','G1']:
    d=dict(np.load(S+'cache/'+n+'_scalars.npz'))
    st,en=episodes(d); last=en-1; L=en-st
    mts=d['motion_time_step']; gs=d['next_global_step']
    s0=mts[st]==0
    me=d['next_done_motion_ends'][last].astype(bool); bt=d['next_done_bad_tracking'][last].astype(bool)
    tr=d['truncations'][last].astype(bool)
    full=s0&me
    gs_start=gs[st]; gs_end=gs[last]
    # windows by episode start gstep
    res={}
    def ep_stats(mask):
        return dict(n_eps=int(mask.sum()), n_start0=int((mask&s0).sum()), n_full=int((mask&full).sum()),
                    full_rate_of_start0=float((mask&full).sum()/max((mask&s0).sum(),1)),
                    motion_end_rate=float(me[mask].mean()) if mask.any() else np.nan,
                    bad_rate=float(bt[mask].mean()) if mask.any() else np.nan,
                    mean_len=float(L[mask].mean()) if mask.any() else np.nan,
                    start0_mean_len=float(L[mask&s0].mean()) if (mask&s0).any() else np.nan,
                    # where start0 episodes fail (clip frame of last row)
                    )
    res['all']=ep_stats(np.ones(len(st),bool))
    res['late40_start']=ep_stats(gs_start>=6000)
    res['late40_end']=ep_stats(gs_end>=6000)
    dec=np.minimum((gs_start*10)//TMAX,9)
    res['deciles']=[ep_stats(dec==k) for k in range(10)]
    # row-level hazards per segment (pre-step clip frame), late 40% rows by row gstep
    clip=mts-OFF
    done_bt=d['next_done_bad_tracking'].astype(bool); dones=d['dones'].astype(bool)
    rew=d['rewards']
    def seg_stats(rowmask):
        o={}
        for s,(a,b) in SEGS.items():
            m=rowmask&(clip>=a)&(clip<=b)
            nd=m&~dones
            o[s]=dict(rows=int(m.sum()), bt=int(done_bt[m].sum()), haz=float(100*done_bt[m].sum()/max(m.sum(),1)),
                      rew=float(rew[m].mean()) if m.any() else np.nan,
                      rew_nd=float(rew[nd].mean()) if nd.any() else np.nan,
                      root_ori=float(d['next_err_root_ori'][nd].mean()) if nd.any() else np.nan,
                      body_max=float(d['next_err_body_pos_max'][nd].mean()) if nd.any() else np.nan,
                      body_max_p90=float(np.percentile(d['next_err_body_pos_max'][nd],90)) if nd.any() else np.nan,
                      root_pos=float(d['next_err_root_pos'][nd].mean()) if nd.any() else np.nan)
        return o
    res['seg_late40']=seg_stats(gs>=6000)
    res['seg_all']=seg_stats(np.ones(len(gs),bool))
    rdec=np.minimum((gs*10)//TMAX,9)
    res['seg_deciles']=[seg_stats(rdec==k) for k in range(10)]
    # hazard using post-step frame (mts+1 except frozen at 0)
    nxt=np.where(mts==0, 0, mts+1)  # approx: frozen 95% at 0
    clip2=nxt-OFF; o={}
    for s,(a,b) in SEGS.items():
        m=(gs>=6000)&(clip2>=a)&(clip2<=b)
        o[s]=float(100*done_bt[m].sum()/max(m.sum(),1))
    res['haz_late40_poststep']=o
    # where start0 episodes end (clip frame) in late window
    w=(gs_start>=6000)&s0
    ef=mts[last][w]-OFF
    res['start0_end_clipframe_pct']=np.percentile(ef,[10,25,50,75,90]).tolist()
    # survival of start0 episodes to clip landmarks (late40 by start)
    land={}
    for nm,f in [('clip0',0),('hold1_end',59),('rise1_end',104),('carry_end',209),('hold2_start',255),('rise2_end',324),('motion_end',522-OFF)]:
        land[nm]=float(np.mean(mts[last][w]-OFF>=f))
    res['start0_survival_late40']=land
    # same landmarks per decile
    res['start0_survival_dec']=[]
    for k in range(10):
        ww=(dec==k)&s0
        res['start0_survival_dec'].append({nm:float(np.mean((mts[last][ww]-OFF>=f)|(me[ww] if nm=='motion_end' else False))) for nm,f in [('rise1_end',104),('hold2_start',255),('motion_end',522-OFF)]})
    # timeouts
    res['n_trunc']=int(tr.sum())
    out[n]=res
json.dump(out, open(S+'outcomes.json','w'), indent=1)
# Print summary
def f(x,p=1): return f'{x:.{p}f}'
print('=== late 40% (episodes by start gstep>=6000) ===')
for n,r in out.items():
    a=r['late40_start']; e=r['late40_end']
    print(f"{n:5s} full {a['n_full']}/{a['n_start0']} ({100*a['full_rate_of_start0']:.1f}%) | end-window {e['n_full']}/{e['n_start0']} | motion-end {100*a['motion_end_rate']:.1f}% (endwin {100*e['motion_end_rate']:.1f}) | meanlen {a['mean_len']:.0f} (endwin {e['mean_len']:.0f}) | start0 meanlen {a['start0_mean_len']:.0f} | eps {a['n_eps']}")
print('=== all rows ===')
for n,r in out.items():
    a=r['all']
    print(f"{n:5s} full {a['n_full']}/{a['n_start0']} ({100*a['full_rate_of_start0']:.1f}%) motion-end {100*a['motion_end_rate']:.1f}% meanlen {a['mean_len']:.0f}")
print('=== hazard per 100 steps (late40 rows, pre-step frame) hold1/rise1/carry/hold2/rise2 ; post-step variant ===')
for n,r in out.items():
    s=r['seg_late40']; p=r['haz_late40_poststep']
    print(n, ' '.join(f"{s[k]['haz']:.2f}" for k in SEGS), ' | post:', ' '.join(f"{p[k]:.2f}" for k in SEGS), ' | rows', ' '.join(str(s[k]['rows']) for k in SEGS))
print('=== reward/step (all rows in seg | non-done rows) late40 ===')
for n,r in out.items():
    s=r['seg_late40']
    print(n, ' '.join(f"{k}:{s[k]['rew']:.3f}/{s[k]['rew_nd']:.3f}" for k in SEGS))
print('=== mean next_err_root_ori (rad) | next_err_body_pos_max (m) | root_pos, non-done rows, late40 ===')
for n,r in out.items():
    s=r['seg_late40']
    print(n, ' '.join(f"{k}:{s[k]['root_ori']:.3f}|{s[k]['body_max']:.3f}(p90 {s[k]['body_max_p90']:.3f})|{s[k]['root_pos']:.3f}" for k in SEGS))
print('=== deciles: full/start0, motion-end %, mean len ===')
for n,r in out.items():
    print(n)
    print('  full   ', ' '.join(f"{x['n_full']}/{x['n_start0']}" for x in r['deciles']))
    print('  fullpct', ' '.join(f"{100*x['full_rate_of_start0']:.0f}" for x in r['deciles']))
    print('  me%    ', ' '.join(f"{100*x['motion_end_rate']:.0f}" for x in r['deciles']))
    print('  len    ', ' '.join(f"{x['mean_len']:.0f}" for x in r['deciles']))
    for k in SEGS:
        print(f'  haz {k:5s}', ' '.join(f"{x[k]['haz']:.2f}" for x in r['seg_deciles']))
print('=== start0 survival landmarks late40 ===')
for n,r in out.items():
    print(n, r['start0_survival_late40'], 'end clipframe pct', r['start0_end_clipframe_pct'], 'trunc', r['n_trunc'])
