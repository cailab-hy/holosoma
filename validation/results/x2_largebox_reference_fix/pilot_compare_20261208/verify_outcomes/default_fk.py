"""Mujoco FK of the default standing pose, anchored to clip frame 0 (prepend) and -1 (append),
mirroring MotionCommand._build_default_pose_state (root z from init_state, roll/pitch from init rot, yaw+xy from clip pelvis)."""
import json, sys, numpy as np, mujoco
S=sys.argv[1]
R='/home/cai/holosoma/'
cfg=json.load(open(S+'/cache/robot_defaults.json'))
refs={'BASE':('x2_ultra_29dof',R+'src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz'),
      'CAP':('x2_ultra_29dof',R+'validation/results/x2_largebox_reference_fix/feetcom/cap22_fixed/sub3_largebox_003_mj.npz'),
      'G1S':('x2_ultra_29dof',R+'validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz'),
      'G1':('g1_29dof',R+'src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz')}
XML={'x2_ultra_29dof':R+'src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml','g1_29dof':R+'src/holosoma/holosoma/data/robots/g1/scenes/scene_g1_29dof_wbt_plane.xml'}
def yaw_of(qwxyz):
    w,x,y,z=qwxyz; return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
out={}
for tag,(rob,npz) in refs.items():
    c=cfg[rob]; m=mujoco.MjModel.from_xml_path(XML[rob]); d=mujoco.MjData(m)
    mot=np.load(npz); bn=list(mot['body_names']); ip=bn.index('pelvis')
    res={}
    for which,idx in [('pre',0),('app',-1)]:
        rp=mot['body_pos_w'][idx,ip]; rq=mot['body_quat_w'][idx,ip]  # wxyz
        yaw=yaw_of(rq)
        qpos=np.zeros(m.nq); qpos[:3]=[rp[0],rp[1],c['pos'][2]]; qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        for jn,v in c['dja'].items():
            jid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,jn); qpos[m.jnt_qposadr[jid]]=v
        d.qpos[:]=qpos; mujoco.mj_kinematics(m,d)
        P=np.zeros((len(bn),3)); Q=np.zeros((len(bn),4)); Q[:,0]=1; found=[]
        for i,b in enumerate(bn):
            bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b)
            if bid>=0 and b!='world': P[i]=d.xpos[bid]; Q[i]=d.xquat[bid]; found.append(b)
        res[which+'_pos']=P; res[which+'_quat']=Q
        # sanity: clip frame-0 FK check vs npz (joint_pos holds root+joints)
    # FK of clip frame 0 with npz joint_pos to verify body naming/frames agree with the npz
    jp=mot['joint_pos'][0]; d.qpos[:]=jp[:m.nq] if len(jp)>=m.nq else d.qpos; mujoco.mj_kinematics(m,d)
    errs=[np.linalg.norm(d.xpos[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b)]-mot['body_pos_w'][0,i]) for i,b in enumerate(bn) if b!='world' and mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b)>=0]
    print(tag, rob, 'nq',m.nq,'npz joint_pos dim',len(jp),'FK-vs-npz frame0 max body err',max(errs), 'missing bodies', [b for b in bn if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b)<0])
    np.savez(S+f'/cache/default_fk_{tag}.npz', **res)
