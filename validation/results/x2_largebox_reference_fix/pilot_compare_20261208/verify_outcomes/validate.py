import numpy as np
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/'
TH={'BASE':(0.5,0.8,0.25),'CAP':(0.5,0.8,0.25),'G1S':(0.5,1.05,0.5),'G1':(0.5,0.8,0.25)}
TERM=[3,6,10,13]
for n in ['BASE','CAP','G1S','G1']:
    d=dict(np.load(S+'cache/'+n+'_scalars.npz')); r=dict(np.load(S+'cache/recon_'+n+'.npz'))
    done=d['dones'].astype(bool); bt=d['next_done_bad_tracking'].astype(bool)
    nd=~done; tp=r['tp'].astype(int)
    print(f'===== {n}')
    for reg,m in [('prepend',nd&(tp<100)),('clip',nd&(tp>=100)&(tp<425)),('append',nd&(tp>=425))]:
        e1=np.abs(r['anchor'][m]-d['next_err_root_pos'][m]); e2=np.abs(r['rang'][m]-d['next_err_root_ori'][m])
        bm=r['body'][m].max(1); e3=np.abs(bm-d['next_err_body_pos_max'][m]); e4=np.abs(r['body'][m].mean(1)-d['next_err_body_pos_mean'][m])
        print(f'  non-done {reg:8s} n={m.sum():8d} |anchor-err_root_pos| p99 {np.percentile(e1,99):.2e} max {e1.max():.2e}; |angle-err_root_ori| p99 {np.percentile(e2,99):.2e}; |bodymax-rec| p50 {np.median(e3):.2e} p99 {np.percentile(e3,99):.2e} max {e3.max():.3f}; |bodymean| p99 {np.percentile(e4,99):.2e}')
    # done rows: recorded metrics are post-reset?
    m=done
    print('  done rows: median |anchor_recon - next_err_root_pos|', np.median(np.abs(r['anchor'][m]-d['next_err_root_pos'][m])), ' median next_err_root_pos on bad-tracking rows', np.median(d['next_err_root_pos'][bt]), ' recon anchor median on bt rows', np.median(r['anchor'][bt]))
    print('  done rows: median next_err_body_pos_max on bt rows', np.median(d['next_err_body_pos_max'][bt]), ' recon', np.median(r['body'][bt].max(1)))
    a,g,b=TH[n]
    flag=(r['anchor']>a)|(r['gz']>g)|(r['body'][:,TERM].max(1)>b)
    print(f'  native-rule reconstruction: flag on bt rows {flag[bt].mean():.4f} ({(~flag[bt]).sum()} missed of {bt.sum()}); flag on non-done rows {flag[nd].mean():.5f} ({flag[nd].sum()}); flag on motion-end-only rows {flag[done&~bt].mean():.4f}')
    # which component near threshold for misses
    miss=bt&~flag
    if miss.sum():
        print('    misses: anchor max', r['anchor'][miss].max(), 'gz max', r['gz'][miss].max(), 'body max', r['body'][miss][:,TERM].max(1).max(), 'amb last0', r['ambiguous_last0'][miss].sum(), 'tp<100', (r['tp'][miss]<100).sum(), 'tp>=425', (r['tp'][miss]>=425).sum())
    fp=nd&flag
    if fp.sum():
        print('    false flags: tp<100', (r['tp'][fp]<100).sum(), 'clip', ((r['tp'][fp]>=100)&(r['tp'][fp]<425)).sum(), 'append', (r['tp'][fp]>=425).sum(), ' gz part', (r['gz'][fp]>g).sum(), 'body part', (r['body'][fp][:,TERM].max(1)>b).sum(), 'anchor', (r['anchor'][fp]>a).sum())
        print('    false-flag margins: gz-thr p50', np.median(r['gz'][fp]-g), 'body-thr p50', np.median(r['body'][fp][:,TERM].max(1)-b))
