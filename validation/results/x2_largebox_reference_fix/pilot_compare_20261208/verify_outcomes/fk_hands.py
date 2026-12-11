import numpy as np, mujoco
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/'
R='/home/cai/holosoma/'
XML={'x2':R+'src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml','g1':R+'src/holosoma/holosoma/data/robots/g1/scenes/scene_g1_29dof_wbt_plane.xml'}
WIN={'hold1':(30,59),'rise1':(60,104),'hold2':(255,284),'rise2':(285,324)}
for tag in ['BASE','CAP','G1S','G1']:
    s=dict(np.load(S+f'cache/states_{tag}.npz')); rob='g1' if tag=='G1' else 'x2'
    m=mujoco.MjModel.from_xml_path(XML[rob]); d=mujoco.MjData(m)
    wr='left_wrist_yaw_link' if rob=='g1' else 'left_wrist_roll_link'
    TRACK=['pelvis','left_hip_roll_link','left_knee_link','left_ankle_roll_link','right_hip_roll_link','right_knee_link','right_ankle_roll_link','torso_link','left_shoulder_roll_link','left_elbow_link',wr,'right_shoulder_roll_link','right_elbow_link',wr.replace('left','right')]
    tid=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b) for b in TRACK]; torso=tid[7]
    qa=np.array([m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in s['dof_names']])
    bname=lambda g: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,m.geom_bodyid[g])
    arm=[g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and any(k in bname(g) for k in ('elbow','wrist','hand'))]
    assert all(m.geom_type[g]==mujoco.mjtGeom.mjGEOM_CAPSULE for g in arm)
    # anchor each arm geom to the nearest tracked body (exact pose from robot_body_pos_b/ori_b)
    anchor={}
    for g in arm:
        b=bname(g)
        if b in TRACK: anchor[g]=TRACK.index(b)
        else: anchor[g]=TRACK.index(wr.replace('left', 'left' if b.startswith('left') else 'right'))
    print('   arm geoms -> anchor', [(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g), TRACK[anchor[g]]) for g in arm])
    n=len(s['frame']); low=np.zeros(n); lowfk=np.zeros(n); errR=np.zeros(n); errB=np.zeros(n)
    for i in range(n):
        d.qpos[:]=0; d.qpos[:3]=s['pp'][i]; qu=np.zeros(4); mujoco.mju_mat2Quat(qu,s['Rp'][i].reshape(-1)); d.qpos[3:7]=qu
        d.qpos[qa]=s['q'][i]; mujoco.mj_kinematics(m,d)
        Rt=d.xmat[torso].reshape(3,3); errR[i]=np.abs(Rt-s['Rt'][i]).max()
        rel=(d.xpos[tid]-d.xpos[torso])@Rt; errB[i]=np.abs(rel-s['bp'][i]).max()
        lo=1e9; lo_fk=1e9
        for g in arm:
            ax=d.geom_xmat[g].reshape(3,3)[:,2]; lo_fk=min(lo_fk, d.geom_xpos[g][2]-abs(ax[2])*m.geom_size[g][1]-m.geom_size[g][0])
            a=anchor[g]; Ra=d.xmat[tid[a]].reshape(3,3); pa=d.xpos[tid[a]]
            Rg_loc=Ra.T@d.geom_xmat[g].reshape(3,3); pg_loc=Ra.T@(d.geom_xpos[g]-pa)
            Ra_ex=s['Rt'][i]@s['Rbb'][i][a]; pa_ex=np.array([0,0,s['zt'][i]])+s['Rt'][i]@s['bp'][i][a]
            Rg=Ra_ex@Rg_loc; pg=pa_ex+Ra_ex@pg_loc
            lo=min(lo, pg[2]-abs(Rg[2,2])*m.geom_size[g][1]-m.geom_size[g][0])
        low[i]=lo; lowfk[i]=lo_fk
    fr=s['frame']; lean=np.degrees(np.arccos(np.clip(s['Rt'][:,2,2],-1,1)))
    np.savez(S+f'cache/hands_{tag}.npz', frame=fr, low=low, lowfk=lowfk, lean=lean)
    print(f'{tag}: n={n} FK check torso-rot max err {errR.max():.1e}, body-rel-pos max err {errB.max():.1e} (p99 {np.percentile(errB,99):.1e})')
    print('   '+' | '.join(f"{w}: lean p50 {np.median(lean[(fr>=a)&(fr<=b)]):.0f}, hands<1cm {100*np.mean(low[(fr>=a)&(fr<=b)]<0.01):.0f}% (joint-FK {100*np.mean(lowfk[(fr>=a)&(fr<=b)]<0.01):.0f}%), lowest arm geom p50 {100*np.median(low[(fr>=a)&(fr<=b)]):.1f} cm" for w,(a,b) in WIN.items()))
