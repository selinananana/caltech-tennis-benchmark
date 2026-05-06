import io
import cv2
import numpy as np
import json
import os
from pathlib import Path
from PIL import Image, ImageCms

"""
mocap_annotator.py
Annotates mocap calibration keypoints on an image.

4x4 grid of floor markers spaced 1.524 m (5 ft) apart, all on the Z=0 plane.
"""

class MocapAnnotator:
    # 4x4 grid: rows = X coord, cols = Y coord, spacing = 1.524 m (5 ft)
    KEYPOINTS_3D = {
        'A': (0,     0,     0),
        'B': (0,     1.524, 0),
        'C': (0,     3.048, 0),
        'D': (0,     4.572, 0),
        'E': (1.524, 0,     0),
        'F': (1.524, 1.524, 0),
        'G': (1.524, 3.048, 0),
        'H': (1.524, 4.572, 0),
        'I': (3.048, 0,     0),
        'J': (3.048, 1.524, 0),
        'K': (3.048, 3.048, 0),
        'L': (3.048, 4.572, 0),
        'M': (4.572, 0,     0),
        'N': (4.572, 1.524, 0),
        'O': (4.572, 3.048, 0),
        'P': (4.572, 4.572, 0),
    }

    def __init__(self, image_path):
        self.image_path = image_path
        self.image = self._load_image_with_icc(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}")

        # Create a copy for display
        self.display_image = self._prep_display_image(self.image)

        # Points to annotate (all 16 by default)
        self.points_to_annotate = list(self.KEYPOINTS_3D.keys())
        self.current_point_idx = 0

        # Annotations storage
        self.annotations = {}
        self.skipped_points = []

        # Window setup
        self.window_name = 'Mocap Keypoint Annotation Tool'
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        # Colors
        self.color_pending = (0, 255, 255)   # Yellow
        self.color_done = (0, 255, 0)        # Green
        self.color_hover = (255, 0, 0)       # Blue
        self.color_skipped = (128, 128, 128) # Gray

        # State
        self.hover_pos = None

    # ------------------------------------------------------------------ #
    # Image loading helpers (same as CourtAnnotator)
    # ------------------------------------------------------------------ #
    def _load_image_with_icc(self, image_path: str):
        try:
            pil_img = Image.open(image_path)
            icc_bytes = pil_img.info.get("icc_profile")
            if icc_bytes:
                try:
                    src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
                    dst_profile = ImageCms.createProfile("sRGB")
                    pil_img = ImageCms.profileToProfile(
                        pil_img, src_profile, dst_profile, outputMode="RGB"
                    )
                except Exception:
                    pil_img = pil_img.convert("RGB")
            else:
                pil_img = pil_img.convert("RGB")
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            print(f"Warning: PIL ICC-aware load failed ({exc}); falling back to cv2.imread")
            return cv2.imread(image_path)

    def _prep_display_image(self, img_bgr: np.ndarray) -> np.ndarray:
        img = img_bgr.astype(np.float32) / 255.0
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.12, 0, 1)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        gamma = 1.02
        img = np.power(img, 1.0 / gamma)
        return (img * 255.0).clip(0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ #
    # Interaction
    # ------------------------------------------------------------------ #
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover_pos = (x, y)
            self.update_display()
        elif event == cv2.EVENT_LBUTTONDOWN:
            if self.current_point_idx < len(self.points_to_annotate):
                point_name = self.points_to_annotate[self.current_point_idx]
                self.annotations[point_name] = (x, y)
                print(f"Point {point_name} annotated at ({x}, {y})")
                self.current_point_idx += 1
                if self.current_point_idx < len(self.points_to_annotate):
                    print(f"Next: Click to annotate point {self.points_to_annotate[self.current_point_idx]}")
                else:
                    print("All points annotated! Press 's' to save, 'r' to restart, or 'q' to quit")
                self.update_display()

    def update_display(self):
        self.display_image = self._prep_display_image(self.image)

        # Draw annotated points
        for point_name, (px, py) in self.annotations.items():
            cv2.circle(self.display_image, (px, py), 5, self.color_done, -1)
            cv2.circle(self.display_image, (px, py), 7, (0, 0, 0), 2)
            cv2.putText(self.display_image, point_name, (px + 10, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.color_done, 2)

        # Show skipped points
        if self.skipped_points:
            skipped_text = "Skipped: " + ", ".join(self.skipped_points)
            cv2.putText(self.display_image, skipped_text,
                        (self.image.shape[1] - 300, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_skipped, 2)

        # Hover indicator
        if self.hover_pos and self.current_point_idx < len(self.points_to_annotate):
            cv2.circle(self.display_image, self.hover_pos, 5, self.color_hover, -1)
            cv2.circle(self.display_image, self.hover_pos, 7, (0, 0, 0), 2)
            point_name = self.points_to_annotate[self.current_point_idx]
            cv2.putText(self.display_image, f"{point_name}?",
                        (self.hover_pos[0] + 10, self.hover_pos[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.color_hover, 2)

        # Instructions
        instructions = []
        if self.current_point_idx < len(self.points_to_annotate):
            instructions.append(
                f"Click to annotate point {self.points_to_annotate[self.current_point_idx]} | [n] to skip if not visible"
            )
        else:
            instructions.append("All points processed!")
        instructions.append("Keys: [s] save | [r] restart | [u] undo | [n] skip point | [q] quit")

        y_offset = 30
        for instruction in instructions:
            cv2.putText(self.display_image, instruction, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(self.display_image, instruction, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
            y_offset += 25

        # Progress
        progress = (f"Progress: {len(self.annotations)} annotated, "
                    f"{len(self.skipped_points)} skipped / "
                    f"{len(self.points_to_annotate)} total")
        cv2.putText(self.display_image, progress, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(self.display_image, progress, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        cv2.imshow(self.window_name, self.display_image)

    # ------------------------------------------------------------------ #
    # Save / Run
    # ------------------------------------------------------------------ #
    def save_annotations(self, output_dir=None):
        save_data = {
            'image_path': self.image_path,
            'image_shape': {
                'height': self.image.shape[0],
                'width': self.image.shape[1],
            },
            'points_2d': self.annotations,
            'points_3d': {k: self.KEYPOINTS_3D[k] for k in self.annotations.keys()},
            'skipped_points': self.skipped_points,
        }

        base_name = Path(self.image_path).stem
        output_file = os.path.join(output_dir, f"{base_name}_mocap_annotations.json")

        with open(output_file, 'w') as f:
            json.dump(save_data, f, indent=2)

        print(f"Annotations saved to {output_file}")
        return output_file

    def run(self, output_dir=None):
        print("=" * 60)
        print("Mocap Keypoint Annotation Tool")
        print("=" * 60)
        print(f"Annotating points: {', '.join(self.points_to_annotate)}")
        print(f"Click to annotate point {self.points_to_annotate[0]}, or press 'n' to skip if not visible")
        print("=" * 60)

        self.update_display()

        while True:
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("Quitting without saving...")
                break

            elif key == ord('s'):
                if len(self.annotations) + len(self.skipped_points) == len(self.points_to_annotate):
                    output_file = self.save_annotations(output_dir)
                    print(f"Saved! File: {output_file}")
                    break
                else:
                    remaining = len(self.points_to_annotate) - len(self.annotations) - len(self.skipped_points)
                    print(f"Cannot save: {remaining} points still need to be processed")

            elif key == ord('r'):
                self.annotations = {}
                self.skipped_points = []
                self.current_point_idx = 0
                print("Annotations cleared. Starting over...")
                print(f"Click to annotate point {self.points_to_annotate[0]}")
                self.update_display()

            elif key == ord('n'):
                if self.current_point_idx < len(self.points_to_annotate):
                    point_name = self.points_to_annotate[self.current_point_idx]
                    self.skipped_points.append(point_name)
                    print(f"Point {point_name} marked as not visible/skipped")
                    self.current_point_idx += 1
                    if self.current_point_idx < len(self.points_to_annotate):
                        print(f"Next: Click to annotate point {self.points_to_annotate[self.current_point_idx]}")
                    else:
                        print("All points processed! Press 's' to save, 'r' to restart, or 'q' to quit")
                    self.update_display()
                else:
                    print("All points already processed")

            elif key == ord('u'):
                if self.current_point_idx > 0:
                    self.current_point_idx -= 1
                    last_point = self.points_to_annotate[self.current_point_idx]
                    if last_point in self.annotations:
                        del self.annotations[last_point]
                        print(f"Removed annotation for point {last_point}. Click to re-annotate it.")
                    elif last_point in self.skipped_points:
                        self.skipped_points.remove(last_point)
                        print(f"Removed skip for point {last_point}. Click to annotate or press 'n' to skip again.")
                    self.update_display()
                else:
                    print("No annotations to undo")

        cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python mocap_annotator.py <image_path> [point1,point2,...]")
        print("Example: python mocap_annotator.py frame.jpg")
        print("Example: python mocap_annotator.py frame.jpg A,B,C,D,E,F")
        sys.exit(1)

    image_path = sys.argv[1]

    if len(sys.argv) > 2:
        points = sys.argv[2].split(',')
    else:
        points = None

    annotator = MocapAnnotator(image_path)
    if points:
        annotator.points_to_annotate = points
    annotator.run(output_dir=str(Path(image_path).parent))
