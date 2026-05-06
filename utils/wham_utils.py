"""
Utilities for converting WHAM output (wham_output.pkl) to the world4d dict
format produced by scripts/fuse_results.py.

WHAM uses SMPL (24-joint, 72-param pose) whereas fuse_results.py uses SMPLX
(55-joint, 165-param pose).  The 'pose' / 'pose_world' fields in the returned
world4d will therefore have shape (N, 24, 3) instead of (N, 55, 3).  The debug
script only uses 'joints_world', 'camera', 'K_calib', and 'track_id'.

Coordinate system note
----------------------
WHAM's 'trans_world' lives in WHAM's own SLAM world frame, which is NOT the
tennis-court world frame.  Projecting those coordinates through the court
calibration camera would move everything behind the camera → nothing visible.

For RGB-frame visualization we therefore use WHAM's *camera-space* data:
  - joints_world  ← camera-space joints (pose + trans + SMPL)
  - camera        ← identity  (so the projection math treats joints_world as
                                already in camera space)
  - K_calib       ← real calibration intrinsics  (correct scale / principal pt)

If you need true court-world joints for multi-camera fusion, compute the
WHAM-world → court-world transform (same as 'world1_to_world2' in
scripts/fuse_results.py) and apply it yourself after calling reformat_wham.
"""

import numpy as np
import torch


def reformat_wham(
    wham_results,
    K_calib=None,
    smpl_model=None,
    og_video_path=None,
    # kept for API compatibility but no longer used for projection
    R_c2w=None,
    T_c2w=None,
):
    """
    Convert WHAM output into a world4d dict compatible with
    debug_world4d_joint_poses.py.

    Joints are stored in *camera space* with an identity camera matrix so that
    they project correctly onto the original video using K_calib alone.

    Args:
        wham_results:  dict loaded from wham_output.pkl.
                       Keys are person/subject IDs (_id); each value has:
                         'pose'        (T, 72)   camera-space SMPL pose (axis-angle)
                         'trans'       (T, 3)    camera-space root translation
                         'pose_world'  (T, 72)   world-space SMPL pose (axis-angle)
                         'trans_world' (T, 3)    world-space root translation
                         'betas'       (T, 10) or (10,)  shape parameters
                         'verts'       (T, 6890, 3)  camera-space vertices
                         'frame_ids'   (T,)  absolute frame indices into the video
        K_calib:     (3, 3) camera intrinsic matrix from court calibration.
                     This gives the correct focal length / principal point for
                     projecting onto the full-resolution video frame.
        smpl_model:  Optional SMPL model instance.  If provided, runs a forward
                     pass with camera-space pose + trans to get proper skeleton
                     joint positions.  If None, trans (camera-space root) is
                     tiled as a 25-point placeholder so at least the person's
                     location is shown.
        og_video_path: str stored in each frame entry (informational).
        R_c2w, T_c2w: Accepted but unused.  Kept so call sites that pass them
                      do not break.  WHAM world ≠ court world, so these are
                      NOT applied to the joints.

    Returns:
        world4d: dict  {frame_idx: frame_dict}
    """
    if K_calib is None:
        print("Warning: K_calib not provided; intrinsics stored as identity. "
              "Projection scale will be wrong.")
    if smpl_model is None:
        print("Warning: smpl_model not provided; joints_world will be a "
              "25-point placeholder (trans replicated). "
              "Pass smpl_model to get a real skeleton.")

    # Identity camera: joints are already in camera space
    camera = np.eye(4, dtype=np.float64)
    K = np.asarray(K_calib, dtype=np.float64) if K_calib is not None else np.eye(3, dtype=np.float64)

    # ── Index frames → [(pid, time_index)] ──
    frame_to_people = {}
    for pid, data in wham_results.items():
        frame_ids = np.array(data['frame_ids']).astype(int).flatten()
        for t, fid in enumerate(frame_ids):
            frame_to_people.setdefault(int(fid), []).append((pid, t))

    world4d = {}

    for frame_idx in sorted(frame_to_people.keys()):
        people = frame_to_people[frame_idx]

        track_ids_out    = []
        trans_cam_out    = []
        trans_world_out  = []
        pose_cam_out     = []
        pose_world_out   = []
        betas_out        = []
        joints_world_out = []   # camera-space joints stored here

        for pid, t in people:
            data = wham_results[pid]

            try:
                tid = int(pid)
            except (ValueError, TypeError):
                tid = abs(hash(str(pid))) % 10000

            betas = np.array(data['betas'])
            betas_t = betas[t] if betas.ndim == 2 else betas  # (T,10) or (10,)

            track_ids_out.append(tid)
            trans_cam_out.append(np.array(data['trans'][t]))
            trans_world_out.append(np.array(data['trans_world'][t]))
            pose_cam_out.append(np.array(data['pose'][t]))
            pose_world_out.append(np.array(data['pose_world'][t]))
            betas_out.append(betas_t)

            if smpl_model is not None:
                # Camera-space joints: use pose (camera-space) + trans (camera-space)
                joints_cam = _compute_smpl_joints(
                    smpl_model,
                    pose=data['pose'][t],
                    trans=data['trans'][t],
                    betas=betas_t,
                )
            else:
                # Placeholder: tile the camera-space root translation
                joints_cam = np.tile(data['trans'][t], (25, 1))  # (25, 3)

            joints_world_out.append(joints_cam)

        N = len(track_ids_out)

        world4d[frame_idx] = {
            # (N, 24, 3) — SMPL has 24 joints; SMPLX in fuse_results.py has 55
            "pose":         torch.tensor(np.stack(pose_cam_out)).float().reshape(N, -1, 3),
            "pose_world":   torch.tensor(np.stack(pose_world_out)).float().reshape(N, -1, 3),
            "shape":        torch.tensor(np.stack(betas_out)).float(),          # (N, 10)
            "trans":        torch.tensor(np.stack(trans_cam_out)).float(),       # (N, 3)
            "trans_world":  torch.tensor(np.stack(trans_world_out)).float(),     # (N, 3)
            "track_id":     torch.tensor(track_ids_out),                         # (N,)
            "camera":       camera,   # (4, 4) identity → joints are in camera space
            "K_calib":      K,        # (3, 3) real calibration intrinsics
            # stored as 'joints_world' to match the debug script's field name,
            # but these are camera-space joints (camera = identity above)
            "joints_world": torch.tensor(np.stack(joints_world_out)).float(),   # (N, J, 3)
            "og_rgb_frame": frame_idx,
            "og_video_path": og_video_path,
        }

    return world4d


def _compute_smpl_joints(smpl_model, pose, trans, betas):
    """
    Run SMPL forward pass to get joint positions.

    Args:
        smpl_model:  SMPL model instance.
        pose:        (72,) SMPL pose parameters (axis-angle).
        trans:       (3,)  root translation in the same space as pose.
        betas:       (10,) shape parameters.

    Returns:
        joints: (J, 3) numpy array.
    """
    try:
        from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
    except ImportError:
        from pytorch3d.transforms import axis_angle_to_matrix

    pose_t  = torch.tensor(pose,  dtype=torch.float32).reshape(1, 24, 3)
    rotmat  = axis_angle_to_matrix(pose_t)                                  # (1, 24, 3, 3)
    betas_t = torch.tensor(betas, dtype=torch.float32).unsqueeze(0)         # (1, 10)
    trans_t = torch.tensor(trans, dtype=torch.float32).unsqueeze(0)         # (1, 3)

    with torch.no_grad():
        output = smpl_model(
            global_orient=rotmat[:, :1],
            body_pose=rotmat[:, 1:],
            betas=betas_t,
            transl=trans_t,
        )

    joints_tensor = getattr(output, 'joints', None) or getattr(output, 'body_joints', None)
    if joints_tensor is None:
        raise AttributeError(
            "SMPL model output has neither 'joints' nor 'body_joints'."
        )
    return joints_tensor[0].cpu().numpy()  # (J, 3)
