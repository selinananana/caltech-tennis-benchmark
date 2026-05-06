import argparse
import joblib
from utils.pose_utils import load_body_joints_per_frame_for_all_people
import numpy as np
import torch
# from smpl_family import SMPLX as SMPLX_Layer
from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from smplx.lbs import batch_rodrigues
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
import pdb
import scipy
from scipy.spatial.transform import Rotation as R
import imageio.v3 as iio
import os
import glob
import pdb
from tqdm import tqdm

from data_config import SMPLX_PATH

# result_folder = "results/spatial_alignment_test/results.pkl"
# START_INDEX = 0
# END_INDEX = 2057

shift_down = False

# OG Function from PromptHMR
def create_world4d(results=None, total=None, step=1):
    if total is None:
        total = len(results["camera"]["pred_cam_R"])
    else:
        total = min(total, len(results["camera"]["pred_cam_R"]))

    world4d = {}
    for i in range(0, total, step):
        pose = []
        shape = []
        transl = []
        track_id = []

        # People
        for pid in results["people"]:
            people = results["people"][pid]
            frames = people["frames"]
            in_frame = np.where(frames == i)[0]

            if len(in_frame) == 1:
                smplx_w = people["smplx_world"]
                pose.append(smplx_w["pose"][in_frame])
                shape.append(smplx_w["shape"][in_frame])
                transl.append(smplx_w["trans"][in_frame])
                track_id.append(people["track_id"])

        # Camera
        camera_w = results["camera_world"]
        Rwc = camera_w["Rwc"][i]
        Twc = camera_w["Twc"][i]
        camera = np.eye(4)
        camera[:3, :3] = Rwc
        camera[:3, 3] = Twc

        if len(track_id) > 0:
            world4d[i] = {
                "pose": torch.tensor(np.concatenate(pose))
                .float()
                .reshape(len(track_id), -1, 3),
                "shape": torch.tensor(np.concatenate(shape)).float(),
                "trans": torch.tensor(np.concatenate(transl)).float(),
                "track_id": torch.tensor(np.array(track_id)) - 1,
                "camera": camera,
            }
        else:
            world4d[i] = {"track_id": np.array([]), "camera": camera}

    return world4d


def prepare_world4d_from_results(results):
    world4d_all = {}

    for person_id, person_data in results["people"].items():
        world4d = {}
        smplx_world = person_data["smplx_world"]
        frames = person_data["frames"]

        for i in range(len(frames)):
            pose = torch.tensor(smplx_world["pose"][i]).unsqueeze(0).float()  # (1, 165)
            shape = torch.tensor(smplx_world["shape"][i]).unsqueeze(0).float()  # (1, 10)
            trans = torch.tensor(smplx_world["trans"][i]).unsqueeze(0).float()  # (1, 3)

            frame_idx = int(frames[i])
            world4d[frame_idx] = {
                "pose": pose,
                "shape": shape,
                "trans": trans,
            }

        world4d_all[int(person_id)] = world4d

    return world4d_all

def visualize_joints_matplotlib(list_of_person_joints, frame_idx, global_min, global_max, title="3D Joints", output_dir="frames", point_size=6, line_width=1.2):
    os.makedirs(output_dir, exist_ok=True)

    file_path = os.path.join(output_dir, f"frame_{frame_idx:04d}.png")

    fig = plt.figure(figsize=(7.04, 7.04))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(f"{title} (Frame {frame_idx})")

    # Define a list of colors for different people
    colors = ['b', 'g', 'r', 'c', 'm', 'y']

    skeleton_pairs_body = [
        (1, 0),  # Neck -> Nose
        (1, 2), (2, 3), (3, 4),  # Right arm
        (1, 5), (5, 6), (6, 7),  # Left arm
        (1, 8),  # Neck -> MidHip
        (8, 9), (9, 10), (10, 11),  # Right leg
        (8, 12), (12, 13), (13, 14),  # Left leg
        (0, 15), (0, 16),  # Nose to eyes
        (15, 17), (16, 18)  # Eyes to ears
    ]

    for person_idx, joints in enumerate(list_of_person_joints):
        color = colors[person_idx % len(colors)]

        if joints.size == 0:
            continue

        ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], c=color, s=point_size)

        max_idx = len(joints) - 1

        # Plot skeleton connections
        for (i, j) in skeleton_pairs_body:
            if i <= max_idx and j <= max_idx:
                ax.plot([joints[i, 0], joints[j, 0]],
                        [joints[i, 1], joints[j, 1]],
                        [joints[i, 2], joints[j, 2]],
                        c=color, linewidth=line_width)

    buffer = 0.5
    min_z_for_lim = 0

    # Calculate the maximum range across all dimensions
    x_range = global_max[0] - global_min[0]
    y_range = global_max[1] - global_min[1]
    z_range = global_max[2]  # Since min_z is 0
    max_range = max(x_range, y_range, z_range)

    # Calculate centers for each dimension
    x_center = (global_max[0] + global_min[0]) / 2
    y_center = (global_max[1] + global_min[1]) / 2
    z_center = global_max[2] / 2

    # Set equal limits around each center
    ax.set_xlim(x_center - max_range/2 - buffer, x_center + max_range/2 + buffer)
    ax.set_ylim(y_center - max_range/2 - buffer, y_center + max_range/2 + buffer)
    ax.set_zlim(min_z_for_lim, max_range + 2 * buffer)

    ax.view_init(elev=15, azim=-70)

    ax.set_xlabel("X (right)")
    ax.set_ylabel("Y (forward)")
    ax.set_zlabel("Z (up) - Floor Aligned")

    plt.savefig(file_path, dpi=100)
    plt.close(fig)
    return file_path

def create_video_from_frames(start_frame, end_frame, fps=30, output_dir="frames",
                             video_filename="skeleton_animation.mp4"):
    video_path = f"{video_filename.replace('.mp4', '')}_{start_frame:04d}_{end_frame:04d}.mp4"
    print(f"Creating video: {video_path}")

    image_files = sorted(glob.glob(os.path.join(output_dir, "frame_*.png")))

    frames_to_read = []
    for f in image_files:
        frame_num = int(os.path.basename(f).replace("frame_", "").replace(".png", ""))
        if start_frame <= frame_num <= end_frame:
            frames_to_read.append(f)

    images = [iio.imread(f) for f in frames_to_read]

    iio.imwrite(
        video_path,
        images,
        fps=fps,
        # 1. CODEC: 'libx264' is the highly compatible H.264 video codec
        codec='libx264',
        # 2. PIXEL FORMAT: 'yuv420p' is the most widely supported format (essential for QuickTime/HTML5)
        pixelformat='yuv420p',
        quality=10,
    )

    print(f"Video saved successfully to {video_path}")

    print("Cleaning up intermediate image files...")
    for f in frames_to_read:
        os.remove(f)
    # remove directory only if empty
    try:
        os.rmdir(output_dir)
    except OSError:
        pass


def get_user_frame_input(max_frame):
    while True:
        start_frame_input = input(f"Enter START frame (0 to {max_frame - 1}): ")
        end_frame_input = input(f"Enter END frame (1 to {max_frame}): ")

        start_frame = int(start_frame_input)
        end_frame = int(end_frame_input)

        if not (0 <= start_frame < max_frame and 0 <= end_frame <= max_frame and start_frame < end_frame):
            print(
                f"Invalid range. Start frame must be < End frame, and both must be within [0, {max_frame - 1}] and [1, {max_frame}]."
            )
        else:
            return start_frame, end_frame

def compute_global_limits(all_processed_joints):
    flattened = [person for frame in all_processed_joints for person in frame if person.size > 0]
    all_joints_concat = np.concatenate(flattened, axis=0)
    global_min = all_joints_concat.min(axis=0)
    global_max = all_joints_concat.max(axis=0)
    return global_min, global_max

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize SMPLX keypoints and create a skeleton video from results.pkl")
    parser.add_argument("results_path", nargs='?', default="results/spatial_alignment_test/results.pkl",
                        help="Path to results.pkl or folder containing results.pkl")
    parser.add_argument("--start", type=int, default=None, help="Optional start frame (inclusive)")
    parser.add_argument("--end", type=int, default=None, help="Optional end frame (exclusive)")
    parser.add_argument("--output_dir", type=str, default="temp_frames", help="Temp frames output directory")
    parser.add_argument("--fps", type=int, default=60, help="Output video fps")
    args = parser.parse_args()

    # resolve results.pkl path
    if os.path.isdir(args.results_path):
        candidate = os.path.join(args.results_path, "results.pkl")
        if not os.path.exists(candidate):
            raise FileNotFoundError(f"No results.pkl found in folder {args.results_path}")
        results_pkl = candidate
    else:
        # path might be a file path to results.pkl
        if args.results_path.endswith(".pkl") and os.path.exists(args.results_path):
            results_pkl = args.results_path
        else:
            raise FileNotFoundError(f"Provided results_path not found or not a results.pkl: {args.results_path}")

    # use parent folder name as base for output video filename
    parent_folder = os.path.basename(os.path.dirname(results_pkl)) or os.path.splitext(os.path.basename(results_pkl))[0]
    video_basename = parent_folder

    # Load data and setup model
    results = joblib.load(results_pkl)
    world4d_dictionary = prepare_world4d_from_results(results)
    world4d_og = create_world4d(results)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smplx = SMPLX_Layer(SMPLX_PATH).to(device)

    total_frames = len(world4d_og)
    # compute start/end from CLI or from world4d
    START_FRAME = 0 if args.start is None else max(0, args.start)
    END_FRAME = total_frames if args.end is None else min(total_frames, args.end)

    if not (0 <= START_FRAME < END_FRAME <= total_frames):
        raise ValueError(f"Invalid start/end frames: start={START_FRAME}, end={END_FRAME}, total_frames={total_frames}")

    print(f"Total available frames: {total_frames}")
    OUTPUT_DIR = args.output_dir

    all_processed_joints = []

    # for i in range(START_FRAME, END_FRAME):
    pbar = tqdm(range(START_FRAME, END_FRAME), 
                desc="Processing frames",
                unit="frame")
    for i in pbar:

        try:
            list_of_person_joints = load_body_joints_per_frame_for_all_people(world4d_og, smplx, i)
        except Exception as e:
            print("failed for frame i=", i, " error:", e)
            # print detection status for each person (safe bounds check)
            for person_id in results["people"]:
                detected_arr = results["people"][person_id].get('detected', None)
                if detected_arr is None:
                    print(f"person {person_id} detected? unknown (no 'detected' field)")
                else:
                    print(f"person {person_id} detected? ", bool(detected_arr[i]) if i < len(detected_arr) else "out_of_bounds")
            list_of_person_joints = []

        processed_joints_list = []
        all_upright_joints_in_frame = []

        cam_R = world4d_og[i]["camera"][:3, :3]
        cam_T = world4d_og[i]["camera"][:3, 3]

        # Rotation to align the world-frame to an upright view (e.g., Z up)
        rotation_matrix = R.from_rotvec([-np.pi / 2, 0, 0]).as_matrix()

        for joints in list_of_person_joints:
            # 1. Transform from camera frame (SMPLX output) to world frame
            joints_world = (cam_R.T @ joints.T).T + cam_T
            # 2. Apply upright rotation for visualization consistency
            joints_upright = (rotation_matrix @ joints_world.T).T
            all_upright_joints_in_frame.append(joints_upright)

        #  FLOOR ALIGNMENT FIX
        if all_upright_joints_in_frame:
            # Concatenate all joints to find the global minimum Z-coordinate
            all_joints_combined = np.concatenate(all_upright_joints_in_frame, axis=0)

            # The minimum Z value (index 2) across all joints is the "ground"
            min_z = all_joints_combined[:, 2].min()

            # Apply the floor alignment translation
            for joints_upright in all_upright_joints_in_frame:
                # Translate all joints so the minimum Z is at z=0
                joints_aligned = joints_upright.copy()
                # Subtract the minimum Z value from the Z-coordinate (index 2)
                if shift_down:
                    joints_aligned[:, 2] -= min_z
                processed_joints_list.append(joints_aligned)
        # FLOOR ALIGNMENT FIX

        all_processed_joints.append(processed_joints_list)

    global_min, global_max = compute_global_limits(all_processed_joints)

    for i in range(START_FRAME, END_FRAME):
        visualize_joints_matplotlib(
            all_processed_joints[i - START_FRAME], i, global_min, global_max,
            title=f"3D Skeletons (Floor Aligned)",
            output_dir=OUTPUT_DIR
        )
    
    # Create the video
    if END_FRAME > START_FRAME:
        create_video_from_frames(
            START_FRAME,
            END_FRAME - 1,
            fps=args.fps,
            output_dir=OUTPUT_DIR,
            video_filename=f"../results/{video_basename}.mp4"
        )