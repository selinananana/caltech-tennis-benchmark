import joblib
import os
import numpy as np

def transform_points(points, R_c2w, t_c2w):
    """Standard Camera-to-World transformation."""
    return (R_c2w @ points.T).T + t_c2w

def save_transformed_data(pkl_path, R_c2w, t_c2w):
    """Transforms WHAM pkl into world coordinates."""
    data = joblib.load(pkl_path)
    transformed_data = {}

    for track_id, track_data in data.items():
        local_trans = track_data['trans']
        local_verts = track_data['verts']
        
        # IMPORTANT: Add local translation to vertices BEFORE rotation
        v_local_full = local_verts + local_trans[:, np.newaxis, :]
        
        N, V, C = v_local_full.shape
        v_flat = v_local_full.reshape(-1, 3)
        world_verts_flat = transform_points(v_flat, R_c2w, t_c2w)
        world_verts = world_verts_flat.reshape(N, V, C)
        
        world_trans = transform_points(local_trans, R_c2w, t_c2w)

        transformed_data[track_id] = {
            'frame_ids': track_data['frame_ids'],
            'world_trans': world_trans,
            'world_verts': world_verts,
            'pose': track_data.get('pose'),
            'betas': track_data.get('betas')
        }

    output_path = pkl_path.replace(".pkl", "_world_coords.pkl")
    joblib.dump(transformed_data, output_path)
    return output_path
