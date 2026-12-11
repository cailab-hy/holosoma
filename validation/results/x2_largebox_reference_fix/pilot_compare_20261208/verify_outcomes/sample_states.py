"""Select late-40% non-done rows (episodes started >=30 frames earlier) in hold/rise segments, up to K per frame,
and dump pelvis world pose + joint angles for mujoco FK (post-step state, ref at t')."""
import sys, json, h5py, numpy as np
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/'
R='/home/cai/holosoma/'
exec(open(S+'recon.py').read().split('# ---- rows')[0].replace("tag=sys.argv[1]","tag=sys.argv[1]"))  # reuse my own ref builder (FRt, FP)
K=200; rng=np.random.default_rng(0)
cfg=json.load(open(S+'cache/robot_defaults.json'))['g1_29dof' if tag=='G1' else 'x2_ultra_29dof']
default=np.array([cfg['dja'][j] for j in cfg['dof_names']])
d=dict(np.load(S+f'cache/{tag}_scalars.npz')); r=dict(np.load(S+f'cache/recon_{tag}.npz'))
eid=d['episode_id']; N=len(eid); b=np.flatnonzero(np.diff(eid)!=0)+1; st=np.r_[0,b]; en=np.r_[b,N]; L=en-st
epi=np.repeat(np.arange(len(st)),L); startclip=(d['motion_time_step'][st]-100)[epi]
gs=d['next_global_step']; late=gs>=np.quantile(gs,0.6); nd=~d['dones'].astype(bool)
tpc=r['tp'].astype(int)-100
sel=[]
for a,bb in [(30,59),(60,104),(255,284),(285,324)]:
    for f in range(a,bb+1):
        c=np.flatnonzero(late&nd&(tpc==f)&(startclip<=f-30))
        if len(c)>K: c=rng.choice(c,K,replace=False)
        sel.append(c)
sel=np.sort(np.concatenate(sel))
h=h5py.File(H,'r'); ds=h['next_critic_observations']
c=ds[sel,:].astype(np.float64)
o6=c[:,151:157]; p=c[:,157:160]
c0=o6[:,[0,2,4]]; c1=o6[:,[1,3,5]]; Rm=np.stack([c0,c1,np.cross(c0,c1)],-1)
t=r['tp'][sel].astype(int); Rref=FRt[t]; Rrob=Rref@np.transpose(Rm,(0,2,1))
dz=(Rrob@p[:,:,None])[:,2,0]; zt=FP[t,ANCHOR,2]-dz
po=c[:,160:166]; a0=po[:,[0,2,4]]; a1=po[:,[1,3,5]]; Rpb=np.stack([a0,a1,np.cross(a0,a1)],-1)
bp=c[:,244:286].reshape(-1,14,3)
bo=c[:,160:244].reshape(-1,14,6); b0=bo[...,[0,2,4]]; b1=bo[...,[1,3,5]]; Rbb=np.stack([b0,b1,np.cross(b0,b1)],-1)
Rp=Rrob@Rpb
pp=np.zeros((len(sel),3)); pp[:,2]=zt; pp=pp+np.einsum('nij,nj->ni',Rrob,bp[:,0])
q=c[:,35:64]+default[None]
np.savez(S+f'cache/states_{tag}.npz', frame=tpc[sel], pp=pp, Rp=Rp, Rt=Rrob, q=q, dof_names=np.array(cfg['dof_names']),
         bp=bp, zt=zt, tp=t, Rbb=Rbb)
print(tag, len(sel))
