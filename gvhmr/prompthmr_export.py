import os

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix


DEFAULT_CONTACT_JOINT_IDS = [0, 1, 2, 3, 4, 5]
DEFAULT_VITPOSE_CONF_THRESH = 0.3
DEFAULT_MIN_CONFIDENT_KEYPOINTS = 4


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _repeat_if_needed(array, num_frames):
    array = _to_numpy(array)
    if array.ndim == 1:
        return np.repeat(array[None], num_frames, axis=0)
    if array.shape[0] == 1 and num_frames > 1:
        return np.repeat(array, num_frames, axis=0)
    return array


def _truncate_time_axis(array, num_frames):
    array = _to_numpy(array)
    if array.ndim == 0:
        return array
    if array.shape[0] < num_frames:
        raise ValueError(
            f"Expected at least {num_frames} frames, but got {array.shape[0]}"
        )
    return array[:num_frames]


def _pose75_from_smpl_params(smpl_params):
    global_orient = _repeat_if_needed(smpl_params["global_orient"], len(smpl_params["body_pose"]))
    body_pose = _repeat_if_needed(smpl_params["body_pose"], len(global_orient))
    zeros = np.zeros((len(global_orient), 9), dtype=np.float32)
    return np.concatenate([global_orient, body_pose, zeros], axis=1).astype(np.float32)


def _pose165_from_smpl_params(smpl_params):
    global_orient = _repeat_if_needed(smpl_params["global_orient"], len(smpl_params["body_pose"]))
    body_pose = _repeat_if_needed(smpl_params["body_pose"], len(global_orient))
    zeros = np.zeros((len(global_orient), 165 - 66), dtype=np.float32)
    return np.concatenate([global_orient, body_pose, zeros], axis=1).astype(np.float32)


def _rotmat55_from_pose75(pose75):
    pose75_t = torch.from_numpy(pose75).float().reshape(-1, 25, 3)
    rotmat25 = axis_angle_to_matrix(pose75_t.reshape(-1, 3)).reshape(-1, 25, 3, 3).cpu().numpy()
    hand_rotmat = np.zeros((rotmat25.shape[0], 30, 3, 3), dtype=np.float32)
    return np.concatenate([rotmat25, hand_rotmat], axis=1).astype(np.float32)


def _load_bboxes(preprocess_dir, num_frames):
    bbx_path = os.path.join(preprocess_dir, "bbx.pt")
    if not os.path.isfile(bbx_path):
        return np.zeros((num_frames, 4), dtype=np.float32)

    bbx_data = torch.load(bbx_path, map_location="cpu", weights_only=False)
    if "bbx_xyxy" in bbx_data:
        return _truncate_time_axis(bbx_data["bbx_xyxy"], num_frames).astype(np.float32)
    if "bbx_xys" in bbx_data:
        bbx_xys = _truncate_time_axis(bbx_data["bbx_xys"], num_frames).astype(np.float32)
        centers = bbx_xys[:, :2]
        sizes = bbx_xys[:, 2:]
        top_left = centers - sizes / 2.0
        bottom_right = centers + sizes / 2.0
        return np.concatenate([top_left, bottom_right], axis=1)
    return np.zeros((num_frames, 4), dtype=np.float32)


def _detected_from_bboxes(bboxes):
    finite = np.isfinite(bboxes).all(axis=1)
    width_ok = bboxes[:, 2] > bboxes[:, 0]
    height_ok = bboxes[:, 3] > bboxes[:, 1]
    return (finite & width_ok & height_ok).astype(bool)


def _load_static_conf_logits(pred, num_frames):
    net_outputs = pred.get("net_outputs", {})
    logits = net_outputs.get("static_conf_logits")
    if logits is None:
        return np.zeros((num_frames, len(DEFAULT_CONTACT_JOINT_IDS)), dtype=np.float32)

    logits = _to_numpy(logits)
    if logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0]
    return _truncate_time_axis(logits, num_frames).astype(np.float32)


def _load_vitpose(preprocess_dir, num_frames):
    vitpose_path = os.path.join(preprocess_dir, "vitpose.pt")
    if not os.path.isfile(vitpose_path):
        return None
    vitpose = torch.load(vitpose_path, map_location="cpu", weights_only=False)
    return _truncate_time_axis(vitpose, num_frames).astype(np.float32)


def _compute_detected_mask(preprocess_dir, bboxes, num_frames):
    bbox_detected = _detected_from_bboxes(bboxes)
    vitpose = _load_vitpose(preprocess_dir, num_frames)
    if vitpose is None:
        return bbox_detected

    keypoint_conf = vitpose[..., 2]
    confident_joints = (keypoint_conf >= DEFAULT_VITPOSE_CONF_THRESH).sum(axis=1)
    vitpose_detected = confident_joints >= DEFAULT_MIN_CONFIDENT_KEYPOINTS
    detected = bbox_detected & vitpose_detected

    if detected.any():
        return detected
    return bbox_detected


def _camera_from_slam(preprocess_dir, num_frames):
    slam_path = os.path.join(preprocess_dir, "slam_results.pt")
    if not os.path.isfile(slam_path):
        return None, False

    slam = torch.load(slam_path, map_location="cpu", weights_only=False)
    slam = _to_numpy(slam)
    if slam.ndim == 3 and slam.shape[-2:] == (4, 4):
        T_w2c = slam.astype(np.float32)
        Rcw = T_w2c[:, :3, :3]
        Tcw = T_w2c[:, :3, 3]
        Rwc = np.swapaxes(Rcw, 1, 2)
        Twc = -np.einsum("tij,tj->ti", Rwc, Tcw)
        return (Rwc, Twc), True

    return None, False


def build_camera_dict(pred, preprocess_dir, num_frames):
    K_fullimg = _to_numpy(pred["K_fullimg"]).astype(np.float32)
    if K_fullimg.ndim == 2:
        K_fullimg = np.repeat(K_fullimg[None], num_frames, axis=0)
    K_fullimg = _truncate_time_axis(K_fullimg, num_frames)

    slam_camera, has_slam = _camera_from_slam(preprocess_dir, num_frames)
    if slam_camera is None:
        pred_cam_R = np.repeat(np.eye(3, dtype=np.float32)[None], num_frames, axis=0)
        pred_cam_T = np.zeros((num_frames, 3), dtype=np.float32)
    else:
        pred_cam_R, pred_cam_T = slam_camera
        pred_cam_R = _truncate_time_axis(pred_cam_R, num_frames)
        pred_cam_T = _truncate_time_axis(pred_cam_T, num_frames)

    img_focal = float(np.mean(K_fullimg[:, 0, 0]))
    img_center = [
        float(np.mean(K_fullimg[:, 0, 2])),
        float(np.mean(K_fullimg[:, 1, 2])),
    ]

    camera = {
        "pred_cam_R": pred_cam_R.astype(np.float32),
        "pred_cam_T": pred_cam_T.astype(np.float32),
        "img_focal": img_focal,
        "img_center": img_center,
    }

    Rwc = camera["pred_cam_R"]
    Twc = camera["pred_cam_T"]
    Rcw = np.swapaxes(Rwc, 1, 2)
    Tcw = -np.einsum("tij,tj->ti", Rcw, Twc)

    if len(Twc) > 0:
        x_extent = float(np.ptp(Twc[:, 0]))
        z_extent = float(np.ptp(Twc[:, 2]))
        viz_scale = max(1.0, x_extent, z_extent)
        viz_center = [float(np.mean(Twc[:, 0])), 0.0, float(np.mean(Twc[:, 2]))]
    else:
        viz_scale = 1.0
        viz_center = [0.0, 0.0, 0.0]

    camera_world = {
        "pred_cam_R": Rwc.astype(np.float32),
        "pred_cam_T": Twc.astype(np.float32),
        "Rwc": Rwc.astype(np.float32),
        "Twc": Twc.astype(np.float32),
        "Rcw": Rcw.astype(np.float32),
        "Tcw": Tcw.astype(np.float32),
        "img_focal": img_focal,
        "img_center": img_center,
        "viz_scale": viz_scale,
        "viz_center": viz_center,
    }
    return camera, camera_world, has_slam


def build_person_dict(pred, preprocess_dir, person_id, start_frame, expected_num_frames=None):
    smpl_params_incam = pred["smpl_params_incam"]
    smpl_params_global = pred["smpl_params_global"]
    del start_frame
    num_frames = len(smpl_params_incam["body_pose"])
    if expected_num_frames is not None:
        num_frames = min(num_frames, expected_num_frames)

    # For static-camera GVHMR runs, Rwc=I and Twc=0 (world == camera frame).
    # smpl_params_incam has proper metric z-depth (e.g. z≈14m), while
    # smpl_params_global has z≈0 (a normalized root-relative frame).
    # We use smpl_params_incam for both smplx_cam and smplx_world so that:
    #   - smplx_cam.trans projects correctly onto the image with Rwc=I
    #   - smplx_world.trans is also in camera space, ready for fuse_results.py
    #     to transform into the tennis court coordinate system via R_c2w / t_c2w.
    pose75_cam = _pose75_from_smpl_params(smpl_params_incam)
    pose165_world = _pose165_from_smpl_params(smpl_params_incam)
    pose75_cam = _truncate_time_axis(pose75_cam, num_frames)
    pose165_world = _truncate_time_axis(pose165_world, num_frames)
    rotmat55 = _rotmat55_from_pose75(pose75_cam)
    bboxes = _load_bboxes(preprocess_dir, num_frames)
    static_conf_logits = _load_static_conf_logits(pred, num_frames)
    contact = 1.0 / (1.0 + np.exp(-static_conf_logits))
    detected = _compute_detected_mask(preprocess_dir, bboxes, num_frames)
    detected_idx = np.flatnonzero(detected)

    smplx_transl = _truncate_time_axis(
        _repeat_if_needed(smpl_params_incam["transl"], num_frames),
        num_frames,
    ).astype(np.float32)
    smplx_betas = _truncate_time_axis(
        _repeat_if_needed(smpl_params_incam["betas"], num_frames),
        num_frames,
    ).astype(np.float32)

    rotmat55 = rotmat55[detected_idx]
    bboxes = bboxes[detected_idx].astype(np.float32)
    static_conf_logits = static_conf_logits[detected_idx].astype(np.float32)
    contact = contact[detected_idx].astype(np.float32)
    smplx_transl = smplx_transl[detected_idx]
    smplx_betas = smplx_betas[detected_idx]
    pose75_cam = pose75_cam[detected_idx].astype(np.float32)
    pose165_world = pose165_world[detected_idx].astype(np.float32)

    return {
        "track_id": person_id,
        "frames": detected_idx.astype(np.int64),
        "bboxes": bboxes,
        "detected": np.ones(len(detected_idx), dtype=bool),
        "smplx_pose": rotmat55[:, :22].astype(np.float32),
        "smplx_transl": smplx_transl,
        "smplx_betas": smplx_betas,
        "smplx_cam": {
            "rotmat": rotmat55,
            "pose": pose75_cam,
            "shape": smplx_betas,
            "trans": smplx_transl,
            "contact": contact,
            "static_conf_logits": static_conf_logits,
        },
        "smplx_world": {
            "pose": pose165_world,
            "shape": smplx_betas,
            "trans": smplx_transl,
        },
    }


def build_chunk_results(person_results, camera, camera_world, start_frame, end_frame, has_slam):
    if person_results:
        first_person = next(iter(person_results.values()))
        contact_dim = int(first_person["smplx_cam"]["static_conf_logits"].shape[1])
        has_2d_kpts = True
    else:
        contact_dim = len(DEFAULT_CONTACT_JOINT_IDS)
        has_2d_kpts = False

    return {
        "camera": camera,
        "people": person_results,
        "has_tracks": bool(person_results),
        "has_hps_cam": bool(person_results),
        "has_hps_world": bool(person_results),
        "has_slam": has_slam,
        "has_hands": False,
        "has_2d_kpts": has_2d_kpts,
        "has_post_opt": False,
        "spec_calib": {},
        "contact_joint_ids": list(range(contact_dim)),
        "camera_world": camera_world,
        "start_frame": start_frame,
        "end_frame": end_frame,
    }
