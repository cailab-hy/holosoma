import numpy as np, json
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/'
OFF=100
SEGS={'hold1':(30,59),'rise1':(60,104),'carry':(105,209),'hold2':(255,284),'rise2':(285,324)}
TERM=[3,6,10,13]; ARM=[9,10,12,13]
out={}
for n in ['BASE','CAP','G1S','G1']:
    d=dict(np.load(S+'cache/'+n+'_scalars.npz')); r=dict(np.load(S+'cache/recon_'+n+'.npz'))
    N=len(d['episode_id']); eid=d['episode_id']
    b=np.flatnonzero(np.diff(eid)!=0)+1; st=np.r_[0,b]; en=np.r_[b,N]; last=en-1; L=en-st
    epi=np.repeat(np.arange(len(st)),L); pos=np.arange(N)-st[epi]
    mts=d['motion_time_step']; clip=mts-OFF; gs=d['next_global_step']
    me=d['next_done_motion_ends'][last].astype(bool); bt_last=d['next_done_bad_tracking'][last].astype(bool)
    s0=mts[st]==0
    bodyT=r['body'][:,TERM].max(1)
    comp={'anchor':r['anchor']>0.5,'gz':r['gz']>0.8,'ankle':r['body'][:,[3,6]].max(1)>0.25,'wrist':r['body'][:,[10,13]].max(1)>0.25}
    sf=comp['anchor']|comp['gz']|comp['ankle']|comp['wrist']
    # first strict violation per episode
    BIG=10**9
    firstpos=np.full(len(st),BIG); idx=np.flatnonzero(sf)
    np.minimum.at(firstpos, epi[idx], pos[idx])
    has=firstpos<BIG
    Ls=np.where(has, firstpos+1, L)
    me_s=me&~has
    alive=pos<=np.where(has,firstpos,BIG)[epi]     # rows that exist under strict truncation
    event=has[epi]&(pos==firstpos[epi])
    res={}
    for wname,(epmask,rowmask) in {'late40_q60':(gs[st]>=np.quantile(gs,0.6), gs>=np.quantile(gs,0.6)),
                                   'late40_6000':(gs[st]>=6000, gs>=6000),
                                   'late40_6000_uncensored':((gs[st]>=6000)&(gs[st]<9400), (gs>=6000))}.items():
        e=epmask
        rr=dict(native_full=int((e&s0&me).sum()), start0=int((e&s0).sum()), native_me=float(me[e].mean()*100), native_len=float(L[e].mean()),
                strict_full=int((e&s0&me_s).sum()), strict_me=float(me_s[e].mean()*100), strict_len=float(Ls[e].mean()),
                n_eps=int(e.sum()))
        seg={}
        for s,(a,bb) in SEGS.items():
            m=rowmask&(clip>=a)&(clip<=bb)
            ma=m&alive
            seg[s]=dict(native_haz=float(100*d['next_done_bad_tracking'][m].sum()/max(m.sum(),1)),
                        strict_haz=float(100*event[ma].sum()/max(ma.sum(),1)),
                        strict_rows=int(ma.sum()),
                        prev=float(100*sf[m].mean()),   # % of observed rows violating strict
                        comp_first={k:int((event&ma&v).sum()) for k,v in comp.items()},
                        comp_prev={k:float(100*v[m].mean()) for k,v in comp.items()})
        rr['seg']=seg
        res[wname]=rr
    # strict full / start0 per decile (start gstep)
    dec=np.minimum(gs[st]*10//10000,9)
    res['dec']=[dict(full_native=int(((dec==k)&s0&me).sum()), full_strict=int(((dec==k)&s0&me_s).sum()), start0=int(((dec==k)&s0).sum())) for k in range(10)]
    # strict hazard per decile, G1S
    rdec=np.minimum(gs*10//10000,9)
    res['dec_strict_haz']={s:[float(100*event[(rdec==k)&alive&(clip>=a)&(clip<=bb)].sum()/max(((rdec==k)&alive&(clip>=a)&(clip<=bb)).sum(),1)) for k in range(10)] for s,(a,bb) in SEGS.items()}
    # check: native datasets - first strict violation is at the last row when bt
    res['check_first_eq_last_for_bt']=float(np.mean(firstpos[bt_last]==L[bt_last]-1))
    res['check_has_violation_but_not_bt']=int((has&~bt_last).sum())
    # lean (post-step torso tilt from vertical) and arm heights, late40 non-done rows, episodes started >=30 frames earlier
    lean=np.degrees(np.arccos(np.clip(r['gzrob'],-1,1)))
    leanref=np.degrees(np.arccos(np.clip(r['gzref'],-1,1)))
    nd=~d['dones'].astype(bool)
    startclip=(mts[st]-OFF)[epi]
    tpc=r['tp'].astype(int)-OFF
    armz=r['bz'][:,ARM].min(1); wz=r['bz'][:,[10,13]].min(1)
    lr={}
    for s,(a,bb) in SEGS.items():
        m=(gs>=np.quantile(gs,0.6))&nd&(tpc>=a)&(tpc<=bb)&(startclip<=tpc-30)
        lr[s]=dict(n=int(m.sum()), lean_p50=float(np.median(lean[m])), lean_p10=float(np.percentile(lean[m],10)), lean_p90=float(np.percentile(lean[m],90)),
                   ref_lean_p50=float(np.median(leanref[m])), wrist_origin_z_p50=float(np.median(wz[m])), wrist_origin_z_p10=float(np.percentile(wz[m],10)),
                   frac_wrist_origin_below_8cm=float(100*np.mean(wz[m]<0.08)), ztorso_p50=float(np.median(r['ztorso'][m])))
    res['states']=lr
    out[n]=res
json.dump(out,open(S+'strict.json','w'),indent=1)
for n,res in out.items():
    print('=====',n,' check first-violation==last row for bt eps:',res['check_first_eq_last_for_bt'],' eps with strict violation but no bt end:',res['check_has_violation_but_not_bt'])
    for w in ['late40_q60','late40_6000','late40_6000_uncensored']:
        rr=res[w]
        print(f"  [{w}] native full {rr['native_full']}/{rr['start0']}  me {rr['native_me']:.1f}%  len {rr['native_len']:.0f} | STRICT full {rr['strict_full']}/{rr['start0']}  me {rr['strict_me']:.1f}%  len {rr['strict_len']:.0f}  eps {rr['n_eps']}")
        print('     native haz ', ' '.join(f"{k}:{v['native_haz']:.2f}" for k,v in rr['seg'].items()))
        print('     strict haz ', ' '.join(f"{k}:{v['strict_haz']:.2f}" for k,v in rr['seg'].items()))
        if w=='late40_q60':
            print('     strict-violating rows % ', ' '.join(f"{k}:{v['prev']:.1f}" for k,v in rr['seg'].items()))
            for k,v in rr['seg'].items():
                print(f"       {k}: first-violation components {v['comp_first']} | prevalence % "+' '.join(f"{c}:{x:.1f}" for c,x in v['comp_prev'].items()))
    print('  decile full native/strict/start0:', ' '.join(f"{x['full_native']}/{x['full_strict']}/{x['start0']}" for x in res['dec']))
    for s,v in res['dec_strict_haz'].items(): print(f'  dec strict haz {s:5s}', ' '.join(f'{x:.2f}' for x in v))
    print('  states (late40 q60, non-done, started>=30 frames earlier): ')
    for s,v in res['states'].items(): print(f"     {s}: n {v['n']} lean p50 {v['lean_p50']:.0f} (p10 {v['lean_p10']:.0f}, p90 {v['lean_p90']:.0f}) ref lean {v['ref_lean_p50']:.0f} | wrist-origin z p50 {v['wrist_origin_z_p50']:.3f} p10 {v['wrist_origin_z_p10']:.3f} | torso z {v['ztorso_p50']:.2f}")
