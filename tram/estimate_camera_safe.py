import os
import sys
from glob import glob

import cv2
import numpy as np
import torch
import torchvision
from pycocotools import mask as masktool
from tqdm import tqdm

from config import TRAM_ROOT


if str(TRAM_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAM_ROOT))

from detectron2.config import LazyConfig
from lib.camera import align_cam_to_world, calibrate_intrinsics, run_metric_slam
from lib.pipeline.deva_track import flush_buffer, get_deva_tracker, track_with_mask
from lib.utils.utils_detectron2 import DefaultPredictor_Lazy
from segment_anything import SamPredictor, sam_model_registry


if torch.cuda.is_available():
    autocast = torch.amp.autocast
else:
    class autocast:
        def __init__(self, enabled=True):
            pass

        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False


def video2frames(vidfile, save_folder):
    count = 0
    cap = cv2.VideoCapture(vidfile)
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(f"{save_folder}/{count:04d}.jpg", frame)
            count += 1
        else:
            break
    cap.release()
    return count


def arrange_boxes(boxes, mode="size", min_size=None):
    if mode == "left2right":
        cx = (boxes[:, 2] - boxes[:, 0]) / 2 + boxes[:, 0]
        boxes = boxes[np.argsort(cx)]
    elif mode == "size":
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        area = w * h
        boxes = boxes[np.argsort(area)[::-1]]
    elif mode == "conf":
        conf = boxes[:, 4]
        boxes = boxes[np.argsort(conf)[::-1]]

    if min_size is not None and len(boxes) > 0:
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        valid = np.stack([w, h]).max(axis=0) > min_size
        boxes = boxes[valid]

    return boxes


def box_iou(box1, box2):
    if isinstance(box1, np.ndarray):
        box1 = torch.from_numpy(box1)
    if isinstance(box2, np.ndarray):
        box2 = torch.from_numpy(box2)
    box1 = box1[:, :4]
    box2 = box2[:, :4]

    def box_area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    area1 = box_area(box1.T)
    area2 = box_area(box2.T)

    lt = torch.max(box1[:, None, :2], box2[:, :2])
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    return inter / union


def detect_segment_track_safe(imgfiles, out_path, thresh=0.5, min_size=None, device="cuda", save_vos=True):
    cfg_path = "data/pretrain/cascade_mask_rcnn_vitdet_h_75ep.py"
    detectron2_cfg = LazyConfig.load(str(cfg_path))
    detectron2_cfg.train.init_checkpoint = (
        "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
        "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
    )
    for i in range(3):
        detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
    detector = DefaultPredictor_Lazy(detectron2_cfg)

    sam = sam_model_registry["vit_h"](checkpoint="data/pretrain/sam_vit_h_4b8939.pth")
    _ = sam.to(device)
    predictor = SamPredictor(sam)

    vid_length = len(imgfiles)
    deva, result_saver = get_deva_tracker(vid_length, out_path)

    masks_ = []
    boxes_ = []
    for t, imgpath in enumerate(tqdm(imgfiles)):
        img_cv2 = cv2.imread(imgpath)
        if img_cv2 is None:
            raise RuntimeError(f"Failed to read frame image: {imgpath}")

        with torch.no_grad():
            with autocast("cuda"):
                det_out = detector(img_cv2)
                det_instances = det_out["instances"]
                valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > thresh)
                boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
                confs = det_instances.scores[valid_idx].cpu().numpy()
                boxes = np.hstack([boxes, confs[:, None]])
                boxes = arrange_boxes(boxes, mode="size", min_size=min_size)

        if len(boxes) > 0:
            with autocast("cuda"):
                predictor.set_image(img_cv2, image_format="BGR")
                bb = torch.tensor(boxes[:, :4]).cuda()
                bb = predictor.transform.apply_boxes_torch(bb, img_cv2.shape[:2])
                masks, scores, _ = predictor.predict_torch(
                    point_coords=None,
                    point_labels=None,
                    boxes=bb,
                    multimask_output=False,
                )
                scores = scores.cpu()
                masks = masks.cpu().squeeze(1)
                mask = masks.sum(dim=0)
        else:
            mask = np.zeros(img_cv2.shape[:2], dtype=np.uint8)

        if len(boxes) > 0 and (boxes[:, -1] > 0.80).sum() > 0:
            track_valid = boxes[:, -1] > 0.80
            masks_track = masks[track_valid]
            scores_track = scores[track_valid]
        else:
            masks_track = torch.zeros([1, img_cv2.shape[0], img_cv2.shape[1]])
            scores_track = torch.zeros([1])

        with autocast("cuda"):
            img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
            track_with_mask(deva, masks_track, scores_track, img_rgb, imgpath, result_saver, t, save_vos)

        mask_bit = masktool.encode(np.asfortranarray(mask > 0))
        masks_.append(mask_bit)
        boxes_.append(boxes)

    with autocast("cuda"):
        flush_buffer(deva, result_saver)
    result_saver.end()

    vjson = result_saver.video_json
    ann = vjson["annotations"]
    iou_thresh = 0.5
    conf_thresh = 0.5

    tracks = {}
    for frame in ann:
        seg = frame["segmentations"]
        file = frame["file_name"]
        frame_idx = int(file.split(".")[0])
        for subj in seg:
            idx = subj["id"]
            msk = subj["rle"]
            msk = torch.from_numpy(masktool.decode(msk))[None]

            det_boxes = boxes_[frame_idx]
            if len(det_boxes) > 0:
                seg_box = torchvision.ops.masks_to_boxes(msk)
                iou = box_iou(det_boxes, seg_box)
                max_iou, max_id = iou.max(), iou.argmax()
                max_conf = det_boxes[max_id, -1]
            else:
                max_iou = max_conf = 0
                seg_box = torch.zeros((1, 4), dtype=torch.float32)

            if max_iou > iou_thresh and max_conf > conf_thresh:
                det = True
                det_box = det_boxes[[max_id]]
            else:
                det = False
                det_box = np.zeros([1, 5])

            subj["frame"] = frame_idx
            subj["det"] = det
            subj["det_box"] = det_box
            subj["seg_box"] = seg_box.numpy()

            if idx in tracks:
                tracks[idx].append(subj)
            else:
                tracks[idx] = [subj]

    tracks = np.array(tracks, dtype=object)
    masks_ = np.array(masks_, dtype=object)
    boxes_ = np.array(boxes_, dtype=object)
    return boxes_, masks_, tracks


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="./example_video.mov", help="input video")
    parser.add_argument("--static_camera", action="store_true", help="whether the camera is static")
    parser.add_argument("--visualize_mask", action="store_true", help="save deva vos for visualization")
    args = parser.parse_args()

    file = args.video
    seq = os.path.basename(file).split(".")[0]

    seq_folder = f"results/{seq}"
    img_folder = f"{seq_folder}/images"
    os.makedirs(seq_folder, exist_ok=True)
    os.makedirs(img_folder, exist_ok=True)

    print("Extracting frames ...")
    video2frames(file, img_folder)

    print("Detect, Segment, and Track ...")
    imgfiles = sorted(glob(f"{img_folder}/*.jpg"))
    boxes_, masks_, tracks_ = detect_segment_track_safe(
        imgfiles, seq_folder, thresh=0.25, min_size=100, save_vos=args.visualize_mask
    )

    print("Masked Metric SLAM ...")
    masks = np.array([masktool.decode(m) for m in masks_])
    masks = torch.from_numpy(masks)

    cam_int, is_static = calibrate_intrinsics(img_folder, masks, is_static=args.static_camera)
    cam_R, cam_T = run_metric_slam(img_folder, masks=masks, calib=cam_int, is_static=is_static)
    wd_cam_R, wd_cam_T, spec_f = align_cam_to_world(imgfiles[0], cam_R, cam_T)

    camera = {
        "pred_cam_R": cam_R.numpy(),
        "pred_cam_T": cam_T.numpy(),
        "world_cam_R": wd_cam_R.numpy(),
        "world_cam_T": wd_cam_T.numpy(),
        "img_focal": cam_int[0],
        "img_center": cam_int[2:],
        "spec_focal": spec_f,
    }

    np.save(f"{seq_folder}/camera.npy", camera)
    np.save(f"{seq_folder}/boxes.npy", boxes_)
    np.save(f"{seq_folder}/masks.npy", masks_)
    np.save(f"{seq_folder}/tracks.npy", tracks_)


if __name__ == "__main__":
    main()
