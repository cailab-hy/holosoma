import numpy as np
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/'
TERM=[3,6,10,13]
LAND=[('clip0',0),('hold1_start',30),('hold1_end',59),('rise1_end',104),('carry_end',209),('hold2_end',284),('rise2_end',324),('motion_end',None)]
for n in ['BASE','CAP','G1S','G1']:
    d=dict(np.load(S+'cache/'+n+'_scalars.npz')); r=dict(np.load(S+'cache/recon_'+n+'.npz'))
    eid=d['episode_id']; N=len(eid); b=np.flatnonzero(np.diff(eid)!=0)+1; st=np.r_[0,b]; en=np.r_[b,N]; last=en-1; L=en-st
    epi=np.repeat(np.arange(len(st)),L); pos=np.arange(N)-st[epi]
    mts=d['motion_time_step']; gs=d['next_global_step']; tp=r['tp'].astype(int)
    sf=(r['anchor']>0.5)|(r['gz']>0.8)|(r['body'][:,TERM].max(1)>0.25)
    first=np.full(len(st),10**9); i=np.flatnonzero(sf); np.minimum.at(first,epi[i],pos[i]); has=first<10**9
    me=d['next_done_motion_ends'][last].astype(bool)
    endrow_native=last; endrow_strict=np.where(has, st+first, last)
    w=(gs[st]>=np.quantile(gs,0.6))&(mts[st]==0)
    def surv(endrow, me_flag):
        reach=tp[endrow]-100  # post-step clip frame reached at the end row
        o=[]
        for nm,f in LAND:
            o.append(f"{nm}:{100*np.mean(me_flag[w] if f is None else (reach[w]>=f) | me_flag[w]):.1f}")
        return ' '.join(o)
    print(f'{n} start0 late40(q60) n={w.sum()}')
    print('   native survival %:', surv(endrow_native, me))
    print('   strict survival %:', surv(endrow_strict, me&~has))
    # descent segments native vs strict hazard
    alive=pos<=np.where(has,first,10**9)[epi]; event=has[epi]&(pos==first[epi])
    late=gs>=np.quantile(gs,0.6); clip=mts-100
    for nm,(a,bb) in [('desc1',(0,29)),('desc2',(210,254)),('prepend',(-100,-1)),('append',(325,424))]:
        m=late&(clip>=a)&(clip<=bb); ma=m&alive
        print(f'   {nm}: native haz {100*d["next_done_bad_tracking"][m].sum()/max(m.sum(),1):.2f}  strict haz {100*event[ma].sum()/max(ma.sum(),1):.2f}  strict-violating rows {100*sf[m].mean():.1f}%')
