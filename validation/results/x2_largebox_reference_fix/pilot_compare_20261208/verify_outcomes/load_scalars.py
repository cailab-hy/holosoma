import sys, h5py, numpy as np, time
name, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
keys = ['episode_id','motion_time_step','dones','truncations','next_done_bad_tracking','next_done_motion_ends',
        'next_done_timeout','next_done_segment_ends','next_episode_step','next_global_step','rewards','episode_length',
        'episode_return','next_err_root_ori','next_err_root_pos','next_err_body_pos_max','next_err_body_pos_mean','motion_phase','episode_data_complete']
t=time.time()
d={}
with h5py.File(path,'r') as h:
    for k in keys:
        d[k]=h[k][:]
np.savez(out, **d)
print(name, 'done', time.time()-t)
