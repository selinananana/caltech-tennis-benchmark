import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import os
import pdb

class FastTennisVisualizer:
    def __init__(self):
        """Initialize with cached static court elements"""
        # Pre-compute static geometry (store as data, not collections)
        self.court_points = self._init_court_points()
        self.court_surface_data = self._create_court_surface_data()
        self.white_lines_data = self._create_white_lines_data()
        self.ground_frame_data = self._create_ground_frame_data()
        
        # Skeleton connectivity
        self.skeleton_pairs = [
            (1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
            (1, 8), (8, 9), (9, 10), (10, 11), (8, 12), (12, 13), (13, 14),
            (0, 15), (0, 16), (15, 17), (16, 18)
        ]
        
        # Colors for different cameras/people
        self.colors_cam1 = ['cyan', 'yellow', 'magenta']
        self.colors_cam2 = ['orange', 'lime', 'pink']

        # N-camera color palettes (up to 6 cameras)
        self.n_camera_colors = [
            ['cyan', 'darkcyan', 'teal'],
            ['orange', 'darkorange', 'coral'],
            ['lime', 'limegreen', 'forestgreen'],
            ['magenta', 'darkmagenta', 'orchid'],
            ['gold', 'darkgoldenrod', 'khaki'],
            ['pink', 'hotpink', 'lightpink'],
        ]
        self.n_camera_markers = ['o', 's', '^', 'D', 'v', 'p']
        self.n_camera_linestyles = ['-', '--', '-.', ':', '-', '--']
        self.fused_colors = ['purple', 'violet', 'indigo']
        
        # Performance settings
        plt.rcParams['path.simplify'] = True
        plt.rcParams['path.simplify_threshold'] = 1.0
        plt.rcParams['agg.path.chunksize'] = 10000
    
    def _init_court_points(self):
        """Initialize court landmark points"""
        return {
            'A': (0.00,  0.00, 0.0), 'B': (0.00,  1.37, 0.0), 
            'C': (0.00,  9.60, 0.0), 'D': (0.00, 10.87, 0.0),
            'E': (5.48,  1.37, 0.0), 'F': (5.48,  5.485,0.0), 
            'G': (5.48,  9.60, 0.0),
            'H': (11.88, 1.37, 0.0), 'I': (11.88, 5.485,0.0), 
            'J': (11.88, 9.60, 0.0),
            'K': (18.28, 1.37, 0.0), 'L': (18.28, 5.485,0.0), 
            'M': (18.28, 9.60, 0.0),
            'N': (23.77, 0.00, 0.0), 'O': (23.77, 1.37, 0.0), 
            'P': (23.77, 9.60, 0.0), 'Q': (23.77, 10.87, 0.0)
        }
    
    def _create_court_surface_data(self):
        """Create court surface data (not collection)"""
        court = np.array([
            [0, 0, 0], [23.77, 0, 0], 
            [23.77, 10.87, 0], [0, 10.87, 0]
        ])
        return [court]
    
    def _create_ground_frame_data(self):
        """Create gray border data"""
        border = 2.0
        z_ground = -0.003
        
        strips = []
        strips.append(np.array([[-border, -border, z_ground], 
                               [-border, 10.87+border, z_ground],
                               [0, 10.87+border, z_ground], 
                               [0, -border, z_ground]]))
        strips.append(np.array([[23.77, -border, z_ground], 
                               [23.77, 10.87+border, z_ground],
                               [23.77+border, 10.87+border, z_ground], 
                               [23.77+border, -border, z_ground]]))
        strips.append(np.array([[0, -border, z_ground], 
                               [0, 0, z_ground],
                               [23.77, 0, z_ground], 
                               [23.77, -border, z_ground]]))
        strips.append(np.array([[0, 10.87, z_ground], 
                               [0, 10.87+border, z_ground],
                               [23.77, 10.87+border, z_ground], 
                               [23.77, 10.87, z_ground]]))
        
        return strips
    
    def _create_white_lines_data(self):
        """Pre-compute white line strip data"""
        line_pairs = [('B','O'), ('A','N'), ('C','P'), ('D','Q'), 
                     ('E','G'), ('H','J'), ('K','M'), ('L','F')]
        
        strips = []
        line_width = 0.08
        line_z = 0.01
        
        for a, b in line_pairs:
            pa = np.array(self.court_points[a], float)
            pb = np.array(self.court_points[b], float)
            strip = self._make_line_strip(pa, pb, line_width, line_z)
            strips.append(strip)
        
        # Add perimeter
        perim = ['A','D','Q','N','A']
        for i in range(len(perim)-1):
            pa = np.array(self.court_points[perim[i]], float)
            pb = np.array(self.court_points[perim[i+1]], float)
            strip = self._make_line_strip(pa, pb, line_width, line_z)
            strips.append(strip)
            
        return strips
    
    def _make_line_strip(self, pa, pb, width, zlift):
        """Create a white line strip between two points"""
        a = pa.copy()
        b = pb.copy()
        a[2] += zlift
        b[2] += zlift
        
        d = b - a
        d[2] = 0.0
        L = np.linalg.norm(d[:2]) + 1e-12
        d /= L
        n = np.array([-d[1], d[0], 0.0])
        offs = (width / 2.0) * n
        
        return [a + offs, a - offs, b - offs, b + offs]
    
    def _get_court_collections(self):
        """Create fresh collections from cached data"""
        ground_frame = Poly3DCollection(
            self.ground_frame_data,
            facecolors='#bfbfbf', edgecolors='none', alpha=0.4, zorder=0
        )
        
        court_surface = Poly3DCollection(
            self.court_surface_data,
            facecolors='#2e8b57', edgecolors='none', alpha=0.85, zorder=1
        )
        
        white_lines = Poly3DCollection(
            self.white_lines_data,
            facecolors='white', edgecolors='none', zorder=10, alpha=0.92
        )
        
        return ground_frame, court_surface, white_lines

    def visualize_two_cameras_fast(
        self,
        list_of_person_joints_1,
        list_of_person_joints_2,
        frame_idx,
        R1=None, T1=None, camera1_label="Camera 1",
        R2=None, T2=None, camera2_label="Camera 2",
        title="3D Skeletons from Two Views",
        output_dir="frames",
        axis_len=1.0,
        figsize=(12, 8),
        dpi=100,
        global_timestamp=None,
        relative_timestamp_1=None,
        relative_timestamp_2=None,
        interpolated_1=None,
        interpolated_2=None,
        is_c2w=True,  # If True (default), R and T are camera-to-world
    ):
        """
        Fast version of two-camera visualization

        Args:
            R1, R2: Rotation matrices. If is_c2w=True (default), these are camera-to-world.
                    If is_c2w=False, they are world-to-camera.
            T1, T2: Translation vectors. If is_c2w=True (default), these are camera centers.
                    If is_c2w=False, they are world-to-camera translations.
            is_c2w: If True (default), R and T are camera-to-world.
            global_timestamp: Global timestamp in ms (optional)
            relative_timestamp_1: Relative timestamp for camera 1 in ms (optional)
            relative_timestamp_2: Relative timestamp for camera 2 in ms (optional)
            interpolated_1: Whether camera 1's frame is interpolated (optional)
            interpolated_2: Whether camera 2's frame is interpolated (optional)
        """
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")
        
        # Create figure
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.03, 0.0, 0.94, 0.0])  # left, bottom, width, height
        # ax.set_title(title_str, fontsize=14, pad=2)

        # Build title with timestamp info
        title_str = f"{title} \nFrame {frame_idx}"
        if global_timestamp is not None:
            # Convert ms to more readable format (seconds with decimals)
            global_sec = global_timestamp / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title_str += f"\nGlobal time: {hours:02d}:{minutes:02d}:{seconds:06.3f}"

        # fig.suptitle(title_str, fontsize=16, y=0.87)
        ax.set_title(title_str, fontsize=14, pad=4)  # smaller pad
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.10)  # tighter top/bottom

        
        # Performance optimizations
        ax.computed_zorder = False
        
        # Get fresh collections for this figure
        ground_frame, court_surface, white_lines = self._get_court_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(court_surface)
        ax.add_collection3d(white_lines)
        
        # Camera centers for bounds calculation
        camera_centers = []
        
        # Add Camera 1
        if R1 is not None and T1 is not None:
            C1 = self._add_camera_fast(ax, R1, T1,
                                    ['darkred', 'darkgreen', 'darkblue'],
                                    'black', 'o', axis_len, is_c2w=is_c2w)
            camera_centers.append(C1)

        # Add Camera 2
        if R2 is not None and T2 is not None:
            C2 = self._add_camera_fast(ax, R2, T2,
                                    ['salmon', 'lightgreen', 'lightblue'],
                                    'gray', '^', axis_len, is_c2w=is_c2w)
            camera_centers.append(C2)
        
        # Batch draw skeletons for Camera 1 (solid lines)
        self._draw_skeletons_batch(ax, list_of_person_joints_1, 
                                self.colors_cam1, 'o', '-')
        
        # Batch draw skeletons for Camera 2 (dashed lines)
        self._draw_skeletons_batch(ax, list_of_person_joints_2,
                                self.colors_cam2, 's', '--')
        
        # Set view and limits
        self._set_view_limits(ax, camera_centers)
        
        # Create legend efficiently
        self._create_two_camera_legend(ax, R1, T1, R2, T2, 
                                    camera1_label, camera2_label,
                                    list_of_person_joints_1, 
                                    list_of_person_joints_2)
        fig.canvas.draw()
        plt.savefig(file_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
        
        return file_path
    
    def visualize_camera_with_keypoints(
        self,
        list_of_person_joints,
        frame_idx,
        R=None, T=None,
        title="3D Skeletons on Tennis Court",
        output_dir="frames",
        axis_len=1.0,
        figsize=(10, 8),
        dpi=100,
        is_c2w=True,  # If True (default), R and T are camera-to-world
        pids=None  # Optional list of PIDs corresponding to each person in list_of_person_joints
    ):
        """Fast visualization of camera with keypoints.

        Args:
            R: Rotation matrix. If is_c2w=True (default), this is camera-to-world.
               If is_c2w=False, this is world-to-camera.
            T: Translation vector. If is_c2w=True (default), this is camera center.
               If is_c2w=False, this is world-to-camera translation.
            is_c2w: If True (default), R and T are camera-to-world.
            pids: Optional list of person IDs. If provided, used for legend labels
                  and consistent color assignment. If None, uses list index.
        """
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        ax.set_position([0.02, 0.18, 0.96, 0.66])  # left, bottom, width, height
        fig.suptitle(title, fontsize=22, y=0.98)


        ax.computed_zorder = False

        # Get fresh collections
        ground_frame, court_surface, white_lines = self._get_court_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(court_surface)
        ax.add_collection3d(white_lines)

        C = None
        if R is not None and T is not None:
            C = self._add_camera_fast(ax, R, T,
                                     ['red', 'green', 'blue'],
                                     'black', 'o', axis_len, is_c2w=is_c2w)

        # Color palette - use PID to index into colors for consistency across frames
        all_colors = ['cyan', 'magenta', 'orange', 'pink', 'lime', 'yellow',
                      'red', 'blue', 'green', 'purple', 'brown', 'gray']

        # Determine colors for each person based on PID (if provided) or index
        if pids is not None:
            person_colors = [all_colors[int(pid) % len(all_colors)] for pid in pids]
        else:
            person_colors = [all_colors[i % len(all_colors)] for i in range(len(list_of_person_joints))]

        self._draw_skeletons_batch(ax, list_of_person_joints,
                                   person_colors, 'o', '-')

        camera_centers = [C] if C is not None else []
        self._set_view_limits(ax, camera_centers)

        # Create legend with PID labels if provided
        legend_handles = [Patch(facecolor='#2e8b57', edgecolor='none',
                               label='Tennis Court')]
        for i in range(len(list_of_person_joints)):
            if list_of_person_joints[i].size > 0:
                if pids is not None:
                    label = f'PID {int(pids[i])}'
                else:
                    label = f'Person {i}'
                legend_handles.append(Patch(facecolor=person_colors[i],
                                          edgecolor='none',
                                          label=label))
        ax.legend(handles=legend_handles, loc='upper right')

        plt.savefig(file_path, dpi=dpi)
        plt.close(fig)

        return file_path

    def visualize_pose_zoomed(
        self,
        list_of_person_joints,
        frame_idx,
        pids=None,
        title="Pose (Zoomed)",
        output_dir="frames",
        dpi=100,
        axis_half_range=1.2,
        person_spacing=1.0,
    ):
        """Zoomed-in pose visualization without court boundaries.

        Each person's joints are centered at origin then offset by person_spacing * i along X,
        so multiple people are laid out left-to-right. axis_half_range is fixed across frames
        to keep the scale constant; callers should compute it once from all frames.

        Args:
            list_of_person_joints: list of (J, 3) numpy arrays in world coordinates
            frame_idx: sequential frame index used for output filename
            pids: optional list of person IDs for color assignment and legend
            axis_half_range: half-extent of Y and Z axes in meters (fixed for the video)
            person_spacing: X-axis distance between each person's centered pose in meters
        """
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        all_colors = ['cyan', 'magenta', 'orange', 'pink', 'lime', 'yellow',
                      'red', 'blue', 'green', 'purple', 'brown', 'gray']

        # Filter to non-empty joints
        valid = [(i, j) for i, j in enumerate(list_of_person_joints) if j is not None and j.size > 0]
        num_people = max(1, len(valid))

        figsize = (4 + 3 * num_people, 5)
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection='3d')
        fig.suptitle(title, fontsize=14, y=0.98)
        ax.computed_zorder = False

        legend_handles = []
        shifted_joints_list = []
        colors_list = []

        for slot_idx, (orig_idx, joints) in enumerate(valid):
            pid = int(pids[orig_idx]) if pids is not None else orig_idx
            color = all_colors[pid % len(all_colors)]
            colors_list.append(color)

            centroid = joints.mean(axis=0)
            shifted = joints - centroid + np.array([slot_idx * person_spacing, 0.0, 0.0])
            shifted_joints_list.append(shifted)

            label = f'PID {pid}' if pids is not None else f'Person {orig_idx}'
            from matplotlib.patches import Patch as _Patch
            legend_handles.append(_Patch(facecolor=color, edgecolor='none', label=label))

        self._draw_skeletons_batch(ax, shifted_joints_list, colors_list, 'o', '-')

        # Fixed axis limits: Y and Z symmetric around 0, X covers all people
        x_lo = -axis_half_range
        x_hi = (num_people - 1) * person_spacing + axis_half_range
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-axis_half_range, axis_half_range)
        ax.set_zlim(-axis_half_range, axis_half_range)
        x_range = x_hi - x_lo
        ax.set_box_aspect([x_range, 2 * axis_half_range, 2 * axis_half_range])

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.grid(True, alpha=0.25)
        ax.view_init(elev=15, azim=-60)

        if legend_handles:
            ax.legend(handles=legend_handles, loc='upper right', fontsize=9)

        plt.savefig(file_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
        return file_path

    def _add_camera_fast(self, ax, R, T, axis_colors, center_color,
                        marker_shape, axis_len, is_c2w=True):
        """Add camera visualization efficiently.

        Args:
            R: Rotation matrix. If is_c2w=True (default), this is camera-to-world.
               If is_c2w=False, this is world-to-camera.
            T: Translation vector. If is_c2w=True (default), this is camera center in world.
               If is_c2w=False, this is world-to-camera translation.
            is_c2w: If True (default), R and T are camera-to-world.
                    If False, they are world-to-camera.
        """
        R = np.asarray(R, float).reshape(3, 3)
        T = np.asarray(T, float).reshape(3)
        if is_c2w:
            R_c2w = R
            C = T
        else:
            R_c2w = R.T
            C = -R.T @ T
        
        # Batch camera axes as Line3DCollection
        axes_lines = []
        for i in range(3):
            axes_lines.append([C, C + axis_len * R_c2w[:, i]])
        
        axes_collection = Line3DCollection(axes_lines, 
                                          colors=axis_colors, 
                                          linewidths=2, 
                                          zorder=15)
        ax.add_collection(axes_collection)
        
        # Camera center
        ax.scatter([C[0]], [C[1]], [C[2]], 
                  s=80, c=center_color, marker=marker_shape, 
                  depthshade=False, zorder=15)
        
        # Drop line
        ground = np.array([C[0], C[1], 0.0])
        ax.plot([C[0], ground[0]], [C[1], ground[1]], [C[2], ground[2]],
                color='gray', linewidth=0.5, linestyle='--', zorder=12)
        ax.scatter([ground[0]], [ground[1]], [ground[2]],
                  s=10, c=center_color, depthshade=False, zorder=13)
        
        return C
    
    def _draw_skeletons_batch(self, ax, list_of_joints, colors, 
                              marker, linestyle):
        """Batch draw all skeletons for one camera"""
        for person_idx, joints in enumerate(list_of_joints):
            if joints.size == 0:
                continue
                
            color = colors[person_idx % len(colors)]
            
            # Scatter all joints at once
            ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
                      c=color, s=3, marker=marker, 
                      depthshade=False, zorder=20)
            
            # Batch skeleton lines using Line3DCollection
            lines = []
            for (i, j) in self.skeleton_pairs:
                if i < len(joints) and j < len(joints):
                    lines.append([joints[i], joints[j]])
            
            if lines:
                lc = Line3DCollection(lines, colors=color, 
                                     linewidths=1.2, 
                                     linestyles=linestyle,
                                     zorder=19)
                ax.add_collection(lc)
    
    def _set_view_limits(self, ax, camera_centers):
        """Set axis limits and view"""
        border = 2.0
        x_min, x_max = -border, 23.77 + border
        y_min, y_max = -border, 10.87 + border
        z_min, z_max = -0.5, 3.0
        
        # Expand for cameras
        for C in camera_centers:
            if C is not None:
                x_min = min(x_min, C[0] - 1.0)
                x_max = max(x_max, C[0] + 1.0)
                y_min = min(y_min, C[1] - 1.0)
                y_max = max(y_max, C[1] + 1.0)
                z_max = max(z_max, C[2] + 1.0)
        
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_min, z_max)
        ax.set_box_aspect([x_max-x_min, y_max-y_min, z_max-z_min])
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        
        ax.grid(True, alpha=0.25)
        ax.view_init(elev=25, azim=-60)

    def _set_view_limits_zoomed(self, ax, all_joints, camera_centers, zoom_factor=1.5):
        """Set axis limits zoomed in on the poses.

        Args:
            ax: Matplotlib 3D axis
            all_joints: List of joint arrays (each Nx3) from all sources
            camera_centers: List of camera center positions
            zoom_factor: How much to zoom in (1.5 = show 1/1.5 of the original extent)
        """
        import numpy as np

        # Collect all joint positions
        all_points = []
        for joints in all_joints:
            if joints is not None and len(joints) > 0:
                if isinstance(joints, np.ndarray):
                    all_points.append(joints)
                else:
                    all_points.append(np.array(joints))

        if not all_points:
            # Fallback to default view
            self._set_view_limits(ax, camera_centers)
            return

        all_points = np.vstack(all_points)

        # Compute center and extent
        center = all_points.mean(axis=0)
        extent = np.max(np.abs(all_points - center), axis=0)

        # Add padding and apply zoom
        padding = 2.0 / zoom_factor
        half_size = np.maximum(extent, 1.0) + padding
        half_size = half_size / zoom_factor  # Zoom in

        # Set limits centered on poses
        ax.set_xlim(center[0] - half_size[0], center[0] + half_size[0])
        ax.set_ylim(center[1] - half_size[1], center[1] + half_size[1])
        ax.set_zlim(max(-0.5, center[2] - half_size[2]), center[2] + half_size[2])

        # Maintain aspect ratio
        x_range = 2 * half_size[0]
        y_range = 2 * half_size[1]
        z_range = 2 * half_size[2]
        ax.set_box_aspect([x_range, y_range, z_range])

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')

        ax.grid(True, alpha=0.25)
        ax.view_init(elev=25, azim=-60)

    def _create_two_camera_legend(self, ax, R1, T1, R2, T2,
                                cam1_label, cam2_label,
                                joints1, joints2):

        handles = [Patch(facecolor='#2e8b57', edgecolor='none', label='Tennis Court')]

        if R1 is not None and T1 is not None:
            handles.append(Line2D([0], [0], marker='o', color='w',
                                markerfacecolor='black', markersize=10,
                                label=cam1_label))

        if R2 is not None and T2 is not None:
            handles.append(Line2D([0], [0], marker='^', color='w',
                                markerfacecolor='gray', markersize=10,
                                label=cam2_label))

        for i, color in enumerate(self.colors_cam1[:len(joints1)]):
            if i < len(joints1) and joints1[i].size > 0:
                handles.append(Patch(facecolor=color, edgecolor='none',
                                    label=f'Cam1-Person{i+1}'))

        for i, color in enumerate(self.colors_cam2[:len(joints2)]):
            if i < len(joints2) and joints2[i].size > 0:
                handles.append(Line2D([0], [0], color=color, linewidth=2,
                                    linestyle='--', label=f'Cam2-Person{i+1}'))

        fig = ax.get_figure()

        # Centered under the suptitle
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),  # was lower
            ncol=3,
            fontsize=10,
            frameon=True,
        )

    def visualize_two_cameras_with_global_pose(
        self,
        list_of_person_joints_1,
        list_of_person_joints_2,
        list_of_person_joints_fused,
        frame_idx,
        R1=None, T1=None, camera1_label="Camera 1",
        R2=None, T2=None, camera2_label="Camera 2",
        title="3D Skeletons with Fused Pose",
        output_dir="frames",
        axis_len=1.0,
        figsize=(12, 8),
        dpi=100,
        global_timestamp=None,
        relative_timestamp_1=None,
        relative_timestamp_2=None,
        interpolated_1=None,
        interpolated_2=None,
        is_c2w=True,  # If True (default), R and T are camera-to-world
        zoom_factor=1.0,  # If > 1.0, zoom in on poses (e.g., 1.5 = 50% zoom)
        global_frame_idx=None,  # If provided, display this in title instead of frame_idx
        fixed_axis_limits=None,  # If provided, dict with 'xlim', 'ylim', 'zlim' for consistent axes
    ):
        """
        Visualization of two cameras plus fused global pose

        Args:
            list_of_person_joints_1: List of joint arrays from camera 1
            list_of_person_joints_2: List of joint arrays from camera 2
            list_of_person_joints_fused: List of fused joint arrays (averaged)
            R1, R2: Rotation matrices. If is_c2w=True (default), these are camera-to-world.
            T1, T2: Translation vectors. If is_c2w=True (default), these are camera centers.
            is_c2w: If True (default), R and T are camera-to-world.
            ... other args same as visualize_two_cameras_fast ...
        """
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        # Create figure
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.03, 0.0, 0.94, 0.0])

        # Build title with timestamp info
        display_frame = global_frame_idx if global_frame_idx is not None else frame_idx
        title_str = f"{title} \nFrame {display_frame}"
        if global_timestamp is not None:
            global_sec = global_timestamp / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title_str += f"\nGlobal time: {hours:02d}:{minutes:02d}:{seconds:06.3f}"

        ax.set_title(title_str, fontsize=14, pad=4)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.10)

        # Performance optimizations
        ax.computed_zorder = False

        # Get fresh collections for this figure
        ground_frame, court_surface, white_lines = self._get_court_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(court_surface)
        ax.add_collection3d(white_lines)

        # Camera centers for bounds calculation
        camera_centers = []

        # Add Camera 1
        if R1 is not None and T1 is not None:
            C1 = self._add_camera_fast(ax, R1, T1,
                                    ['darkred', 'darkgreen', 'darkblue'],
                                    'black', 'o', axis_len, is_c2w=is_c2w)
            camera_centers.append(C1)

        # Add Camera 2
        if R2 is not None and T2 is not None:
            C2 = self._add_camera_fast(ax, R2, T2,
                                    ['salmon', 'lightgreen', 'lightblue'],
                                    'gray', '^', axis_len, is_c2w=is_c2w)
            camera_centers.append(C2)

        # Batch draw skeletons for Camera 1 (solid lines, cyan)
        self._draw_skeletons_batch(ax, list_of_person_joints_1,
                                self.colors_cam1, 'o', '-')

        # Batch draw skeletons for Camera 2 (dashed lines, orange)
        self._draw_skeletons_batch(ax, list_of_person_joints_2,
                                self.colors_cam2, 's', '--')

        # Draw fused skeleton (thicker solid lines, purple)
        fused_colors = ['purple', 'violet', 'indigo']
        self._draw_skeletons_batch(ax, list_of_person_joints_fused,
                                fused_colors, 'D', '-')

        # Set view and limits
        if fixed_axis_limits is not None:
            # Use fixed axis limits for consistent video frames
            ax.set_xlim(fixed_axis_limits['xlim'])
            ax.set_ylim(fixed_axis_limits['ylim'])
            ax.set_zlim(fixed_axis_limits['zlim'])
            x_range = fixed_axis_limits['xlim'][1] - fixed_axis_limits['xlim'][0]
            y_range = fixed_axis_limits['ylim'][1] - fixed_axis_limits['ylim'][0]
            z_range = fixed_axis_limits['zlim'][1] - fixed_axis_limits['zlim'][0]
            ax.set_box_aspect([x_range, y_range, z_range])
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.grid(True, alpha=0.25)
            ax.view_init(elev=25, azim=-60)
        elif zoom_factor > 1.0:
            # Zoom in: center view on poses
            all_joints = list_of_person_joints_1 + list_of_person_joints_2 + list_of_person_joints_fused
            self._set_view_limits_zoomed(ax, all_joints, camera_centers, zoom_factor)
        else:
            self._set_view_limits(ax, camera_centers)

        # Create legend with fused pose
        self._create_three_source_legend(ax, R1, T1, R2, T2,
                                    camera1_label, camera2_label,
                                    list_of_person_joints_1,
                                    list_of_person_joints_2,
                                    list_of_person_joints_fused)
        fig.canvas.draw()
        plt.savefig(file_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)

        return file_path

    def _create_three_source_legend(self, ax, R1, T1, R2, T2,
                                cam1_label, cam2_label,
                                joints1, joints2, joints_fused):
        """Create legend for three-source visualization (cam1, cam2, fused)"""
        handles = [Patch(facecolor='#2e8b57', edgecolor='none', label='Tennis Court')]

        if R1 is not None and T1 is not None:
            handles.append(Line2D([0], [0], marker='o', color='w',
                                markerfacecolor='black', markersize=10,
                                label=cam1_label))

        if R2 is not None and T2 is not None:
            handles.append(Line2D([0], [0], marker='^', color='w',
                                markerfacecolor='gray', markersize=10,
                                label=cam2_label))

        for i, color in enumerate(self.colors_cam1[:len(joints1)]):
            if i < len(joints1) and joints1[i].size > 0:
                handles.append(Patch(facecolor=color, edgecolor='none',
                                    label=f'Cam1-Person{i+1}'))

        for i, color in enumerate(self.colors_cam2[:len(joints2)]):
            if i < len(joints2) and joints2[i].size > 0:
                handles.append(Line2D([0], [0], color=color, linewidth=2,
                                    linestyle='--', label=f'Cam2-Person{i+1}'))

        # Add fused pose legend entries
        fused_colors = ['purple', 'violet', 'indigo']
        for i, color in enumerate(fused_colors[:len(joints_fused)]):
            if i < len(joints_fused) and joints_fused[i].size > 0:
                handles.append(Line2D([0], [0], color=color, linewidth=2.5,
                                    linestyle='-', marker='D', markersize=6,
                                    label=f'Fused-Person{i+1}'))

        fig = ax.get_figure()

        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=3,
            fontsize=10,
            frameon=True,
        )

    def project_pose_into_rgb(
        self,
        rgb_image,
        joints,
        R_c2w,
        T_c2w,
        K,
        joint_colors=None,
        joint_labels=None,
        draw_skeleton=True,
        point_size=4,
        line_width=2,
        alpha=0.6,
    ):
        """
        Project 3D joints onto an RGB image and draw them.

        Args:
            rgb_image: np.array of shape (H, W, 3) - the RGB image
            joints: np.array of shape (N, J, 3) - 3D joint coordinates in world frame
                    where N is the number of people/sets of joints, J is number of joints
            R_c2w: np.array of shape (3, 3) - camera-to-world rotation matrix
            T_c2w: np.array of shape (3,) - camera center in world coordinates
            K: np.array of shape (3, 3) - camera intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
            joint_colors: optional list of colors for each set of joints (length N)
            joint_labels: optional list of labels for each set of joints (length N)
            draw_skeleton: if True, draw skeleton connections between joints
            point_size: size of joint markers
            line_width: width of skeleton lines
            alpha: transparency of the skeleton overlay (0.0 = fully transparent, 1.0 = opaque)

        Returns:
            annotated_image: np.array of shape (H, W, 3) - image with projected joints drawn
        """
        import cv2

        court_3d = {
            # near baseline row
            'A': (0.05, 0.025, 0),
            'B': (0.05, 1.395, 0),
            'C': (0.05, 9.575, 0),
            'D': (0.05, 10.945, 0),

            # near service line
            'E': (5.51, 1.395, 0),
            'F': (5.51, 5.485, 0),
            'G': (5.51, 9.575, 0),

            # net plane (no tape → unchanged)
            'H': (11.885, 1.395, 0),
            'I': (11.885, 5.485, 0),
            'J': (11.885, 9.575, 0),

            # far service line
            'K': (18.26, 1.395, 0),
            'L': (18.26, 5.485, 0),
            'M': (18.26, 9.575, 0),

            # far baseline row
            'N': (23.72, 0.025, 0),
            'O': (23.72, 1.395, 0),
            'P': (23.72, 9.575, 0),
            'Q': (23.72, 10.945, 0)
        }

        # Make a copy of the image to draw on
        annotated_image = rgb_image.copy()
        H, W = annotated_image.shape[:2]

        # Create overlay for transparent drawing
        overlay = annotated_image.copy()

        # Convert camera-to-world to world-to-camera
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ T_c2w

        # Default colors if not provided
        if joint_colors is None:
            default_colors = [
                (0, 255, 255),   # cyan
                (255, 165, 0),   # orange
                (255, 0, 255),   # magenta
                (0, 255, 0),     # lime
                (255, 192, 203), # pink
                (255, 255, 0),   # yellow
            ]
            joint_colors = [default_colors[i % len(default_colors)] for i in range(len(joints))]

        # Ensure joints is 3D array (N, J, 3)
        if joints.ndim == 2:
            joints = joints[np.newaxis, :, :]

        # Project each set of joints
        for person_idx, person_joints in enumerate(joints):
            color = joint_colors[person_idx]
            # Convert color to BGR for OpenCV if it's in RGB format
            if isinstance(color, str):
                # Handle named colors
                color_map = {
                    'cyan': (255, 255, 0),
                    'orange': (0, 165, 255),
                    'magenta': (255, 0, 255),
                    'lime': (0, 255, 0),
                    'pink': (203, 192, 255),
                    'yellow': (0, 255, 255),
                    'red': (0, 0, 255),
                    'blue': (255, 0, 0),
                    'green': (0, 255, 0),
                    'purple': (128, 0, 128),
                }
                color = color_map.get(color.lower(), (255, 255, 255))

            # Project 3D points to 2D
            # P_cam = R_w2c @ P_world + t_w2c
            # [u, v, w] = K @ P_cam
            # pixel = (u/w, v/w)

            projected_points = []
            for joint in person_joints:
                # Transform to camera coordinates
                P_cam = R_w2c @ joint + t_w2c

                # Skip points behind the camera
                if P_cam[2] <= 0:
                    projected_points.append(None)
                    continue

                # Project to image plane
                uvw = K @ P_cam
                u = uvw[0] / uvw[2]
                v = uvw[1] / uvw[2]

                # Check if point is within image bounds
                if 0 <= u < W and 0 <= v < H:
                    projected_points.append((int(u), int(v)))
                else:
                    projected_points.append(None)

            # Draw skeleton connections first (behind joints) on overlay
            if draw_skeleton:
                for (i, j) in self.skeleton_pairs:
                    if i < len(projected_points) and j < len(projected_points):
                        pt1 = projected_points[i]
                        pt2 = projected_points[j]
                        if pt1 is not None and pt2 is not None:
                            cv2.line(overlay, pt1, pt2, color, line_width)

            # Draw joint points on overlay
            for pt in projected_points:
                if pt is not None:
                    cv2.circle(overlay, pt, point_size, color, -1)
                    # Add outline for visibility
                    cv2.circle(overlay, pt, point_size, (0, 0, 0), 1)

            # Add label if provided (labels drawn at full opacity for readability)
            if joint_labels is not None and person_idx < len(joint_labels):
                label = joint_labels[person_idx]
                # Find a visible joint to place the label near
                for pt in projected_points:
                    if pt is not None:
                        # Place label above the first visible joint
                        label_pos = (pt[0], max(20, pt[1] - 15))
                        cv2.putText(
                            annotated_image, label, label_pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                        )
                        cv2.putText(
                            annotated_image, label, label_pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
                        )
                        break

        for key in court_3d.keys():
            court_coord = np.array(court_3d[key]) # (3,)
            court_coord = R_w2c @ court_coord + t_w2c
            if court_coord[2] <= 0:
                continue
            court_coord = K @ court_coord

            court_coord_u = court_coord[0] / court_coord[2]
            court_coord_v = court_coord[1] / court_coord[2]

            if 0 <= court_coord_u < W and 0 <= court_coord_v < H:
                cv2.circle(overlay, (int(court_coord_u), int(court_coord_v)), point_size, (255, 0, 0), -1)
        
        # Blend the overlay with the original image for transparency
        cv2.addWeighted(overlay, alpha, annotated_image, 1 - alpha, 0, annotated_image)

        return annotated_image

    def visualize_camera_on_tennis_court(
        self,
        R, T, out_path="camera_on_court.png",
        axis_len=1.0, figsize=(8, 6),
        line_width_m=0.08,        # ~8 cm wide white paint
        line_z_lift=0.01,         # 1 cm above the court
        is_c2w=False              # If True, R and T are already camera-to-world
    ):
        """
        Visualize a camera on a tennis court.

        Args:
            R: Rotation matrix (3x3). If is_c2w=False (default), this is world-to-camera (R_w2c).
            If is_c2w=True, this is camera-to-world (R_c2w).
            T: Translation vector (3,). If is_c2w=False (default), this is world-to-camera (t_w2c).
            If is_c2w=True, this is camera center in world coordinates.
            is_c2w: If True, R and T are camera-to-world. If False (default), they are world-to-camera.
        """
        R = np.asarray(R, float).reshape(3, 3)
        T = np.asarray(T, float).reshape(3)

        if is_c2w:
            # R is already c2w, T is camera center
            R_c2w = R
            C = T
        else:
            # R is w2c, need to transpose; T is t_w2c, need to compute camera center
            R_c2w = R.T
            C = -R.T @ T

        court = {
            'A': (0.00,  0.00, 0.0), 'B': (0.00,  1.37, 0.0), 'C': (0.00,  9.60, 0.0), 'D': (0.00, 10.87, 0.0),
            'E': (5.48,  1.37, 0.0), 'F': (5.48,  5.485,0.0), 'G': (5.48,  9.60, 0.0),
            'H': (11.88, 1.37, 0.0), 'I': (11.88, 5.485,0.0), 'J': (11.88, 9.60, 0.0),
            'K': (18.28, 1.37, 0.0), 'L': (18.28, 5.485,0.0), 'M': (18.28, 9.60, 0.0),
            'N': (23.77, 0.00, 0.0), 'O': (23.77, 1.37, 0.0), 'P': (23.77, 9.60, 0.0), 'Q': (23.77, 10.87, 0.0)
        }

        # Court outer rectangle (A-D-Q-N)
        outer_poly = np.array([court['A'], court['D'], court['Q'], court['N']], float)

        # White boundary pairs
        line_pairs = [('B','O'), ('A','N'), ('C','P'), ('D','Q'), ('E','G'), ('H','J'), ('K','M'), ('L','F')]

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        # --- grey ground "frame" (2 m around the court), drawn slightly below z=0
        border = 2.0  # meters
        x0, x1 = -border, 23.77 + border
        y0, y1 = -border, 10.97 + border
        z_ground = -0.003  # small offset to avoid z-fighting

        # four rectangles: left, right, bottom, top
        left_strip   = np.array([[x0, y0, z_ground], [x0, y1, z_ground], [0.0, y1, z_ground], [0.0, y0, z_ground]])
        right_strip  = np.array([[23.77, y0, z_ground], [23.77, y1, z_ground], [x1, y1, z_ground], [x1, y0, z_ground]])
        bottom_strip = np.array([[0.0, y0, z_ground], [0.0, 0.0, z_ground], [23.77, 0.0, z_ground], [23.77, y0, z_ground]])
        top_strip    = np.array([[0.0, 10.97, z_ground], [0.0, y1, z_ground], [23.77, y1, z_ground], [23.77, 10.97, z_ground]])

        ground_frame = Poly3DCollection(
            [left_strip, right_strip, bottom_strip, top_strip],
            facecolors='#bfbfbf', edgecolors='none', alpha=0.4, zorder=0
        )
        ax.add_collection3d(ground_frame)

        # Split court into smaller sections for better depth sorting
        def create_court_grid(x_divs=4, y_divs=2):
            polys = []
            x_vals = np.linspace(0, 23.77, x_divs + 1)
            y_vals = np.linspace(0, 10.87, y_divs + 1)
            
            for i in range(x_divs):
                for j in range(y_divs):
                    poly = np.array([
                        [x_vals[i], y_vals[j], 0.0],
                        [x_vals[i+1], y_vals[j], 0.0],
                        [x_vals[i+1], y_vals[j+1], 0.0],
                        [x_vals[i], y_vals[j+1], 0.0]
                    ])
                    polys.append(poly)
            return polys

        court_polys = create_court_grid(6, 3)
        court_face = Poly3DCollection(court_polys, 
            facecolors='#2e8b57', edgecolors='none', alpha=0.85, zorder=1)
        ax.add_collection3d(court_face)

        # Optionally add this for better depth handling
        ax.computed_zorder = False
        

        # --- helper: build a thin quad (white strip) between two points in XY
        def line_strip(pa, pb, width, zlift):
            pa = np.array(pa, float); pb = np.array(pb, float)
            a = pa.copy(); b = pb.copy()
            a[2] += zlift; b[2] += zlift

            # direction in XY
            d = b - a
            d[2] = 0.0
            L = np.linalg.norm(d[:2]) + 1e-12
            d /= L
            # in-plane normal (perp in XY)
            n = np.array([-d[1], d[0], 0.0])
            offs = (width / 2.0) * n

            p1 = a + offs
            p2 = a - offs
            p3 = b - offs
            p4 = b + offs
            return [p1, p2, p3, p4]

        # --- draw all white strips as a single collection (always in front)
        strips = [line_strip(court[a], court[b], line_width_m, line_z_lift) for a, b in line_pairs]
        white_lines = Poly3DCollection(strips, facecolors='white', edgecolors='none', zorder=10)
        ax.add_collection3d(white_lines)

        # optional: perimeter strip so the rectangle edge is white too
        perim = ['A','D','Q','N','A']
        perim_strips = [line_strip(court[perim[i]], court[perim[i+1]], line_width_m, line_z_lift)
                        for i in range(len(perim)-1)]
        ax.add_collection3d(Poly3DCollection(perim_strips, facecolors='white', edgecolors='none', zorder=10))
        ax.collections[-1].set_alpha(0.92)

        # --- camera axes at C (triad)
        origin = C
        ax.plot([origin[0], origin[0] + axis_len*R_c2w[0,0]],
                [origin[1], origin[1] + axis_len*R_c2w[1,0]],
                [origin[2], origin[2] + axis_len*R_c2w[2,0]], color='red', linewidth=2)
        ax.plot([origin[0], origin[0] + axis_len*R_c2w[0,1]],
                [origin[1], origin[1] + axis_len*R_c2w[1,1]],
                [origin[2], origin[2] + axis_len*R_c2w[2,1]], color='green', linewidth=2)
        ax.plot([origin[0], origin[0] + axis_len*R_c2w[0,2]],
                [origin[1], origin[1] + axis_len*R_c2w[1,2]],
                [origin[2], origin[2] + axis_len*R_c2w[2,2]], color='blue', linewidth=2)
        ax.scatter([origin[0]],[origin[1]],[origin[2]], s=40, c='k', depthshade=False)

        # --- vertical drop line from camera center to court (z=0)
        ground = np.array([origin[0], origin[1], 0.0])
        ax.plot(
            [origin[0], ground[0]],
            [origin[1], ground[1]],
            [origin[2], ground[2]],
            color='black', linewidth=0.5, zorder=12
        )
        ax.scatter([ground[0]], [ground[1]], [ground[2]],
                s=10, c='black', depthshade=False, zorder=13)

        # bounds/labels
        ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')

        x_min, x_max = -border, 23.77 + border
        y_min, y_max = -border, 10.97 + border

        # expand to include camera if outside the frame
        x_min = min(x_min, origin[0] - 1.0); x_max = max(x_max, origin[0] + 1.0)
        y_min = min(y_min, origin[1] - 1.0); y_max = max(y_max, origin[1] + 1.0)
        z_min, z_max = 0.0, 5
        ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max); ax.set_zlim(z_min, z_max)
        ax.set_box_aspect([x_max-x_min, y_max-y_min, z_max-z_min])
        ax.grid(True, alpha=0.25)
        ax.view_init(elev=25, azim=-60)

        # legend
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor='#2e8b57', edgecolor='none', label='Court')], loc='upper right')

        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close(fig)

    # ==========================================================================
    # N-camera visualization methods
    # ==========================================================================

    def visualize_n_cameras_fast(
        self,
        list_of_camera_joints,
        frame_idx,
        rotations=None,
        translations=None,
        camera_labels=None,
        title="3D Skeletons from N Views",
        output_dir="frames",
        axis_len=1.0,
        figsize=(12, 8),
        dpi=100,
        global_timestamp=None,
        is_c2w=True,
    ):
        """
        N-camera visualization. Generalizes visualize_two_cameras_fast.

        Args:
            list_of_camera_joints: List of N lists, each containing joint arrays for one camera
            frame_idx: Frame number for filename
            rotations: List of N rotation matrices (or None)
            translations: List of N translation vectors (or None)
            camera_labels: List of N camera name strings
            is_c2w: If True, R and T are camera-to-world
        """
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        N = len(list_of_camera_joints)
        if camera_labels is None:
            camera_labels = [f'Camera {i}' for i in range(N)]

        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.03, 0.0, 0.94, 0.0])

        title_str = f"{title}\nFrame {frame_idx}"
        if global_timestamp is not None:
            global_sec = global_timestamp / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title_str += f"\nGlobal time: {hours:02d}:{minutes:02d}:{seconds:06.3f}"

        ax.set_title(title_str, fontsize=14, pad=4)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.10)

        ax.computed_zorder = False

        ground_frame, court_surface, white_lines = self._get_court_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(court_surface)
        ax.add_collection3d(white_lines)

        camera_centers = []

        # Camera axis color sets for up to 6 cameras
        cam_axis_colors = [
            ['darkred', 'darkgreen', 'darkblue'],
            ['salmon', 'lightgreen', 'lightblue'],
            ['maroon', 'olive', 'navy'],
            ['firebrick', 'seagreen', 'steelblue'],
            ['chocolate', 'darkseagreen', 'slateblue'],
            ['sienna', 'mediumseagreen', 'royalblue'],
        ]
        cam_center_colors = ['black', 'gray', 'brown', 'darkgray', 'olive', 'teal']

        for cam_idx in range(N):
            # Add camera visualization
            if rotations is not None and translations is not None:
                R = rotations[cam_idx]
                T = translations[cam_idx]
                if R is not None and T is not None:
                    ax_colors = cam_axis_colors[cam_idx % len(cam_axis_colors)]
                    center_color = cam_center_colors[cam_idx % len(cam_center_colors)]
                    marker = self.n_camera_markers[cam_idx % len(self.n_camera_markers)]
                    C = self._add_camera_fast(ax, R, T, ax_colors, center_color,
                                              marker, axis_len, is_c2w=is_c2w)
                    camera_centers.append(C)

            # Draw skeletons
            colors = self.n_camera_colors[cam_idx % len(self.n_camera_colors)]
            marker = self.n_camera_markers[cam_idx % len(self.n_camera_markers)]
            linestyle = self.n_camera_linestyles[cam_idx % len(self.n_camera_linestyles)]
            self._draw_skeletons_batch(ax, list_of_camera_joints[cam_idx],
                                       colors, marker, linestyle)

        self._set_view_limits(ax, camera_centers)

        # Legend
        legend_handles = []
        for cam_idx in range(N):
            color = self.n_camera_colors[cam_idx % len(self.n_camera_colors)][0]
            marker = self.n_camera_markers[cam_idx % len(self.n_camera_markers)]
            linestyle = self.n_camera_linestyles[cam_idx % len(self.n_camera_linestyles)]
            n_people = len(list_of_camera_joints[cam_idx])
            legend_handles.append(
                Line2D([0], [0], color=color, marker=marker, linestyle=linestyle,
                       label=f'{camera_labels[cam_idx]} ({n_people}p)')
            )
        ax.legend(handles=legend_handles, loc='upper right', fontsize=8, ncol=2)

        fig.canvas.draw()
        plt.savefig(file_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
        return file_path

    def visualize_n_cameras_with_global_pose(
        self,
        list_of_camera_joints,
        list_of_person_joints_fused,
        frame_idx,
        rotations=None,
        translations=None,
        camera_labels=None,
        title="3D Skeletons with Fused Pose",
        output_dir="frames",
        axis_len=1.0,
        figsize=(12, 8),
        dpi=100,
        global_timestamp=None,
        is_c2w=True,
        zoom_factor=1.0,
        global_frame_idx=None,
        fixed_axis_limits=None,
    ):
        """
        N-camera visualization plus fused global pose. Generalizes
        visualize_two_cameras_with_global_pose.

        Args:
            list_of_camera_joints: List of N lists of joint arrays
            list_of_person_joints_fused: List of fused joint arrays
            rotations: List of N rotation matrices
            translations: List of N translation vectors
            camera_labels: List of N camera name strings
        """
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        N = len(list_of_camera_joints)
        if camera_labels is None:
            camera_labels = [f'Camera {i}' for i in range(N)]

        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.03, 0.0, 0.94, 0.0])

        display_frame = global_frame_idx if global_frame_idx is not None else frame_idx
        title_str = f"{title}\nFrame {display_frame}"
        if global_timestamp is not None:
            global_sec = global_timestamp / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title_str += f"\nGlobal time: {hours:02d}:{minutes:02d}:{seconds:06.3f}"

        ax.set_title(title_str, fontsize=14, pad=4)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.10)

        ax.computed_zorder = False

        ground_frame, court_surface, white_lines = self._get_court_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(court_surface)
        ax.add_collection3d(white_lines)

        camera_centers = []

        cam_axis_colors = [
            ['darkred', 'darkgreen', 'darkblue'],
            ['salmon', 'lightgreen', 'lightblue'],
            ['maroon', 'olive', 'navy'],
            ['firebrick', 'seagreen', 'steelblue'],
            ['chocolate', 'darkseagreen', 'slateblue'],
            ['sienna', 'mediumseagreen', 'royalblue'],
        ]
        cam_center_colors = ['black', 'gray', 'brown', 'darkgray', 'olive', 'teal']

        for cam_idx in range(N):
            if rotations is not None and translations is not None:
                R = rotations[cam_idx]
                T = translations[cam_idx]
                if R is not None and T is not None:
                    ax_colors = cam_axis_colors[cam_idx % len(cam_axis_colors)]
                    center_color = cam_center_colors[cam_idx % len(cam_center_colors)]
                    marker = self.n_camera_markers[cam_idx % len(self.n_camera_markers)]
                    C = self._add_camera_fast(ax, R, T, ax_colors, center_color,
                                              marker, axis_len, is_c2w=is_c2w)
                    camera_centers.append(C)

            colors = self.n_camera_colors[cam_idx % len(self.n_camera_colors)]
            marker = self.n_camera_markers[cam_idx % len(self.n_camera_markers)]
            linestyle = self.n_camera_linestyles[cam_idx % len(self.n_camera_linestyles)]
            self._draw_skeletons_batch(ax, list_of_camera_joints[cam_idx],
                                       colors, marker, linestyle)

        # Draw fused skeletons
        self._draw_skeletons_batch(ax, list_of_person_joints_fused,
                                   self.fused_colors, 'D', '-')

        # Set view
        if fixed_axis_limits is not None:
            ax.set_xlim(fixed_axis_limits['xlim'])
            ax.set_ylim(fixed_axis_limits['ylim'])
            ax.set_zlim(fixed_axis_limits['zlim'])
            x_range = fixed_axis_limits['xlim'][1] - fixed_axis_limits['xlim'][0]
            y_range = fixed_axis_limits['ylim'][1] - fixed_axis_limits['ylim'][0]
            z_range = fixed_axis_limits['zlim'][1] - fixed_axis_limits['zlim'][0]
            ax.set_box_aspect([x_range, y_range, z_range])
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.grid(True, alpha=0.25)
            ax.view_init(elev=25, azim=-60)
        elif zoom_factor > 1.0:
            all_joints = []
            for cam_j in list_of_camera_joints:
                all_joints.extend(cam_j)
            all_joints.extend(list_of_person_joints_fused)
            self._set_view_limits_zoomed(ax, all_joints, camera_centers, zoom_factor)
        else:
            self._set_view_limits(ax, camera_centers)

        # Legend
        legend_handles = []
        for cam_idx in range(N):
            color = self.n_camera_colors[cam_idx % len(self.n_camera_colors)][0]
            marker = self.n_camera_markers[cam_idx % len(self.n_camera_markers)]
            linestyle = self.n_camera_linestyles[cam_idx % len(self.n_camera_linestyles)]
            n_people = len(list_of_camera_joints[cam_idx])
            legend_handles.append(
                Line2D([0], [0], color=color, marker=marker, linestyle=linestyle,
                       label=f'{camera_labels[cam_idx]} ({n_people}p)')
            )
        legend_handles.append(
            Line2D([0], [0], color='purple', marker='D', linestyle='-',
                   label=f'Fused ({len(list_of_person_joints_fused)}p)')
        )
        ax.legend(handles=legend_handles, loc='upper right', fontsize=8, ncol=2)

        fig.canvas.draw()
        plt.savefig(file_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
        return file_path