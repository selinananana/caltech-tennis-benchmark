"""
camera_mocap_calibration.py
Camera calibration from mocap floor-grid keypoints.

Loads (or launches) mocap keypoint annotations, then runs PnP + bundle
adjustment to recover intrinsics (K) and extrinsics (R, T).

Usage:
    python camera_mocap_calibration.py \
        --image_path snapshots/session1/cam1/frame_first.png \
        --camera_model pinhole \
        --output_dir calibration_results/session1/cam1
"""

import cv2
import numpy as np
import json
import os
import sys
import argparse
from pathlib import Path

# ── Import annotator from this package ──────────────────────────────────
from mocap_annotator import MocapAnnotator

# ── Import CameraCalibrator from camera_pose_recovery ───────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "camera_pose_recovery"))
from camera_calibration import CameraCalibrator


def annotate_mocap(image_path, points_to_annotate=None, output_dir=None):
    """Launch the interactive annotation tool and return the saved JSON path."""
    annotator = MocapAnnotator(image_path)
    if points_to_annotate:
        annotator.points_to_annotate = points_to_annotate
    annotator.run(output_dir)

    base_name = Path(image_path).stem
    output_file = os.path.join(output_dir, f"{base_name}_annotations.json")
    if os.path.exists(output_file):
        return output_file
    return None


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Recover camera pose from mocap floor-grid annotations"
    )
    parser.add_argument(
        "--image_path", type=str, required=True,
        help="Path to image of the mocap capture volume",
    )
    parser.add_argument(
        "--camera_model", type=str, default="pinhole",
        choices=["pinhole", "fisheye"],
        help="Camera model type (default: pinhole)",
    )
    parser.add_argument(
        "--output_dir", type=Path, default=Path("calibration_results"),
        help="Root folder to save annotations and outputs",
    )

    args = parser.parse_args()

    image_path = args.image_path
    camera_model = args.camera_model
    points = list(MocapAnnotator.KEYPOINTS_3D.keys())  # A … P

    base_name = Path(image_path).stem

    output_dir = args.output_dir / base_name
    output_dir.mkdir(parents=True, exist_ok=True)
    annotation_file = output_dir / f"{base_name}_annotations.json"

    print(f"Looking for annotations in: {annotation_file}")

    # ── Annotate (or load existing) ─────────────────────────────────────
    if not annotation_file.exists():
        print("No existing annotations found. Starting annotation tool...")
        annotation_result = annotate_mocap(image_path, points, str(output_dir))
        if not annotation_result:
            print("Annotation cancelled.")
            sys.exit(1)
        annotation_file = Path(annotation_result)
    else:
        print("Found existing annotations!")

    with open(annotation_file, "r") as f:
        annotation_data = json.load(f)

    print(f"\nLoaded annotations for {len(annotation_data['points_2d'])} points")
    if annotation_data.get("skipped_points"):
        print(f"Skipped points: {', '.join(annotation_data['skipped_points'])}")

    if not annotation_data.get("points_2d"):
        print("No annotated points found; skipping calibration.")
        sys.exit(0)

    if len(annotation_data["points_2d"]) < 4:
        print("Error: Fewer than 4 annotated points. Cannot perform calibration.")
        sys.exit(1)

    points_2d = annotation_data["points_2d"]
    points_3d = annotation_data["points_3d"]

    # ── Calibrate ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Starting Camera Calibration (mocap grid)")
    print("=" * 60)

    calibrator = CameraCalibrator(
        points_2d=points_2d,
        points_3d=points_3d,
        image_shape=annotation_data["image_shape"],
        camera_model=camera_model,
    )

    results_full = calibrator.calibrate(
        fix_principal_point=False, fix_aspect_ratio=False
    )

    if results_full is None:
        print("Calibration failed due to degenerate point configuration.")
        sys.exit(0)

    best = results_full

    K = best["K"]
    R_c2w = best["R_c2w"]
    R_w2c = best["R_w2c"]
    t_c2w = best["t_c2w"]
    t_w2c = best["t_w2c"]

    print(f"\nMean Reprojection Error: {best['reprojection_error']:.3f} pixels")

    # ── Reprojection visualisation ──────────────────────────────────────
    image = cv2.imread(image_path)
    viz = calibrator.visualize_reprojection(best, image, camera_type=camera_model)

    viz_output = annotation_file.with_name(annotation_file.stem + "_calibration_viz.jpg")
    cv2.imwrite(str(viz_output), viz)
    print(f"Visualization saved to: {viz_output}")

    # ── Save calibration results ────────────────────────────────────────
    calibration_output = annotation_file.with_name(
        annotation_file.stem + "_calibration.json"
    )
    save_data = {
        "K": K.tolist(),
        "R_c2w": R_c2w.tolist(),
        "R_w2c": R_w2c.tolist(),
        "t_c2w": t_c2w.tolist(),
        "t_w2c": t_w2c.tolist(),
        "C": best["C"].tolist(),
        "Rt_c2w": best["Rt_c2w"].tolist(),
        "Rt_w2c": best["Rt_w2c"].tolist(),
        "reprojection_error": best["reprojection_error"],
        "camera_model": best.get("camera_model", "pinhole"),
        "image_shape": annotation_data["image_shape"],
        "annotation_file": str(annotation_file),
    }

    if best.get("dist_coeffs") is not None:
        save_data["dist_coeffs"] = best["dist_coeffs"].tolist()
    else:
        save_data["dist_coeffs"] = None

    with open(calibration_output, "w") as f:
        json.dump(save_data, f, indent=2)

    print(f"Calibration results saved to: {calibration_output}")
