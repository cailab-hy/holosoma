"""Reconstruct post-step termination quantities from next_critic_observations + reference clip (own code).
Per row (post-step state at motion time t'):
  anchor  = |motion_ref_pos_b|                              (== err_root_pos exactly)
  gz      = |R_ref[2,2] - R_rob[2,2]|, R_rob = R_ref R^T, R from motion_ref_ori_b 6D
  rootang = angle(R)                                        (== err_root_ori)
  body_i  = |(0,0,dz) + Yaw (p_ref_i - p_ref_torso) - R_rob b_i|  for the 14 tracked bodies
"""
import sys, h5py, numpy as np, time
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/'
R='/home/cai/holosoma/'
tag=sys.argv[1]
H={'BASE':R+'offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5',
   'CAP':R+'offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5',
   'G1S':R+'offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1like_fc_handw3.0_ori1.05_body0.5_dataset.h5',
   'G1':R+'offline_data/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5'}[tag]
NPZ={'BASE':R+'src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz',
     'CAP':R+'validation/results/x2_largebox_reference_fix/feetcom/cap22_fixed/sub3_largebox_003_mj.npz',
     'G1S':R+'validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz',
     'G1':R+'src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz'}[tag]
wr='left_wrist_yaw_link' if tag=='G1' else 'left_wrist_roll_link'
TRACK=['pelvis','left_hip_roll_link','left_knee_link','left_ankle_roll_link','right_hip_roll_link','right_knee_link',
       'right_ankle_roll_link','torso_link','left_shoulder_roll_link','left_elbow_link',wr,'right_shoulder_roll_link',
       'right_elbow_link',wr.replace('left','right')]
ANCHOR=7
def qmat(q):  # wxyz -> R
    w,x,y,z=[q[...,i] for i in range(4)]
    return np.stack([np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],-1),
                     np.stack([2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],-1),
                     np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1)],-2)
def slerp(q0,q1,t):
    c=np.sum(q0*q1,-1); q1=np.where((c<0)[...,None],-q1,q1); c=np.abs(c)
    th=np.arccos(np.clip(c,-1,1)); s=np.sqrt(1-c*c)
    a=np.sin((1-t)*th)/np.maximum(s,1e-12); b=np.sin(t*th)/np.maximum(s,1e-12)
    out=a[...,None]*q0+b[...,None]*q1
    out=np.where((s<1e-3)[...,None],0.5*q0+0.5*q1,out)
    return out/np.linalg.norm(out,axis=-1,keepdims=True)
# ---- full reference: 100 prepend + 325 clip + 100 append
mot=np.load(NPZ); bn=list(mot['body_names']); idx=[bn.index(b) for b in TRACK]
P=mot['body_pos_w'][:,idx].astype(np.float64); Q=mot['body_quat_w'][:,idx].astype(np.float64)
fk=np.load(S+f'cache/default_fk_{tag}.npz')
dP0=fk['pre_pos'][idx]; dQ0=fk['pre_quat'][idx]; dP1=fk['app_pos'][idx]; dQ1=fk['app_quat'][idx]
al=np.linspace(0,1,101)
pre_a=al[:-1]; app_a=al[1:]
preP=dP0[None]+pre_a[:,None,None]*(P[0]-dP0)[None]; preQ=np.stack([slerp(dQ0,Q[0],np.full(len(TRACK),a)) for a in pre_a])
appP=P[-1][None]+app_a[:,None,None]*(dP1-P[-1])[None]; appQ=np.stack([slerp(Q[-1],dQ1,np.full(len(TRACK),a)) for a in app_a])
FP=np.concatenate([preP,P,appP]); FQ=np.concatenate([preQ,Q,appQ]); T=len(FP)
assert T==525, T
FRt=qmat(FQ[:,ANCHOR])            # (T,3,3) ref torso
Frel=FP-FP[:,ANCHOR:ANCHOR+1]     # (T,14,3) ref body pos relative to ref torso (world axes)
# ---- rows
t0=time.time()
h=h5py.File(H,'r'); N=h['episode_id'].shape[0]
eid=h['episode_id'][:]; mts=h['motion_time_step'][:]
same_next=np.r_[eid[1:]==eid[:-1], False]
tp=np.where(same_next, np.r_[mts[1:],0], np.where(mts==0,0,mts+1))
tp=np.clip(tp,0,T-1)
ambiguous_last0=(~same_next)&(mts==0)
anchor=np.empty(N,np.float32); gz=np.empty(N,np.float32); rang=np.empty(N,np.float32)
body=np.empty((N,14),np.float32); bz=np.empty((N,14),np.float32); ztorso=np.empty(N,np.float32); gzrob=np.empty(N,np.float32); gzref=np.empty(N,np.float32)
B=262144
ds=h['next_critic_observations']
for s in range(0,N,B):
    e=min(N,s+B)
    c=ds[s:e,151:286].astype(np.float64)
    o6=c[:,0:6]; p=c[:,6:9]; bp=c[:,93:135].reshape(-1,14,3)
    c0=o6[:,[0,2,4]]; c1=o6[:,[1,3,5]]; c2=np.cross(c0,c1)
    Rm=np.stack([c0,c1,c2],-1)    # columns
    t=tp[s:e]; Rref=FRt[t]
    Rrob=Rref@np.transpose(Rm,(0,2,1))
    anchor[s:e]=np.linalg.norm(p,axis=1)
    gzref[s:e]=Rref[:,2,2]; gzrob[s:e]=Rrob[:,2,2]
    gz[s:e]=np.abs(Rref[:,2,2]-Rrob[:,2,2])
    tr=np.clip((np.trace(Rm,axis1=1,axis2=2)-1)/2,-1,1); rang[s:e]=np.arccos(tr)
    dz=(Rrob@p[:,:,None])[:,2,0]
    M=Rrob@np.transpose(Rref,(0,2,1)); yaw=np.arctan2(M[:,1,0],M[:,0,0])
    cy,sy=np.cos(yaw),np.sin(yaw)
    rel=Frel[t]  # (n,14,3)
    rx=cy[:,None]*rel[...,0]-sy[:,None]*rel[...,1]; ry=sy[:,None]*rel[...,0]+cy[:,None]*rel[...,1]
    tgt=np.stack([rx,ry,rel[...,2]+dz[:,None]],-1)
    rob=np.einsum('nij,nbj->nbi',Rrob,bp)
    body[s:e]=np.linalg.norm(tgt-rob,axis=-1)
    zt=FP[t,ANCHOR,2]-dz; ztorso[s:e]=zt; bz[s:e]=zt[:,None]+rob[...,2]
np.savez(S+f'cache/recon_{tag}.npz', tp=tp.astype(np.int16), anchor=anchor, gz=gz, rang=rang, body=body, gzrob=gzrob, gzref=gzref, ambiguous_last0=ambiguous_last0, bz=bz, ztorso=ztorso)
print(tag,'done',time.time()-t0)
