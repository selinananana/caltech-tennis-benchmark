import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import os

# Mocap grid constants
GRID_X_MAX = 6.08    # meters
GRID_Y_MAX = 7.6     # meters
GRID_SPACING = 1.524  # meters (5 ft)


class MocapGridVisualizer:
    """3D visualizer for mocap grid (green surface with white grid lines at 1.524m spacing).

    Adapted from FastTennisVisualizer — replaces tennis court geometry with a uniform
    grid spanning X: 0–6.08m, Y: 0–7.6m.
    """

    def __init__(self):
        """Initialize with cached static grid elements"""
        # Pre-compute static geometry
        self.grid_surface_data = self._create_grid_surface_data()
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

    # ------------------------------------------------------------------ #
    # Grid geometry
    # ------------------------------------------------------------------ #

    def _create_grid_surface_data(self):
        """Create green grid surface data"""
        surface = np.array([
            [0, 0, 0], [GRID_X_MAX, 0, 0],
            [GRID_X_MAX, GRID_Y_MAX, 0], [0, GRID_Y_MAX, 0]
        ])
        return [surface]

    def _create_ground_frame_data(self):
        """Create gray border data around the grid"""
        border = 2.0
        z_ground = -0.003

        strips = []
        # Left strip
        strips.append(np.array([
            [-border, -border, z_ground],
            [-border, GRID_Y_MAX + border, z_ground],
            [0, GRID_Y_MAX + border, z_ground],
            [0, -border, z_ground]
        ]))
        # Right strip
        strips.append(np.array([
            [GRID_X_MAX, -border, z_ground],
            [GRID_X_MAX, GRID_Y_MAX + border, z_ground],
            [GRID_X_MAX + border, GRID_Y_MAX + border, z_ground],
            [GRID_X_MAX + border, -border, z_ground]
        ]))
        # Bottom strip
        strips.append(np.array([
            [0, -border, z_ground],
            [0, 0, z_ground],
            [GRID_X_MAX, 0, z_ground],
            [GRID_X_MAX, -border, z_ground]
        ]))
        # Top strip
        strips.append(np.array([
            [0, GRID_Y_MAX, z_ground],
            [0, GRID_Y_MAX + border, z_ground],
            [GRID_X_MAX, GRID_Y_MAX + border, z_ground],
            [GRID_X_MAX, GRID_Y_MAX, z_ground]
        ]))

        return strips

    def _create_white_lines_data(self):
        """Pre-compute white grid line strip data at every GRID_SPACING"""
        strips = []
        line_width = 0.06
        line_z = 0.01

        # Vertical lines (constant X) — include X=0 and go up to GRID_X_MAX
        x = 0.0
        while x <= GRID_X_MAX + 1e-6:
            pa = np.array([x, 0.0, 0.0])
            pb = np.array([x, GRID_Y_MAX, 0.0])
            strips.append(self._make_line_strip(pa, pb, line_width, line_z))
            x += GRID_SPACING

        # Horizontal lines (constant Y) — include Y=0 and go up to GRID_Y_MAX
        y = 0.0
        while y <= GRID_Y_MAX + 1e-6:
            pa = np.array([0.0, y, 0.0])
            pb = np.array([GRID_X_MAX, y, 0.0])
            strips.append(self._make_line_strip(pa, pb, line_width, line_z))
            y += GRID_SPACING

        # Perimeter boundary lines (if grid edges don't fall on a grid line)
        perimeter = [
            (np.array([0, 0, 0.0]), np.array([GRID_X_MAX, 0, 0.0])),
            (np.array([GRID_X_MAX, 0, 0.0]), np.array([GRID_X_MAX, GRID_Y_MAX, 0.0])),
            (np.array([GRID_X_MAX, GRID_Y_MAX, 0.0]), np.array([0, GRID_Y_MAX, 0.0])),
            (np.array([0, GRID_Y_MAX, 0.0]), np.array([0, 0, 0.0])),
        ]
        for pa, pb in perimeter:
            strips.append(self._make_line_strip(pa, pb, line_width, line_z))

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

    def _get_grid_collections(self):
        """Create fresh collections from cached data"""
        ground_frame = Poly3DCollection(
            self.ground_frame_data,
            facecolors='#bfbfbf', edgecolors='none', alpha=0.4, zorder=0
        )

        grid_surface = Poly3DCollection(
            self.grid_surface_data,
            facecolors='#2e8b57', edgecolors='none', alpha=0.85, zorder=1
        )

        white_lines = Poly3DCollection(
            self.white_lines_data,
            facecolors='white', edgecolors='none', zorder=10, alpha=0.92
        )

        return ground_frame, grid_surface, white_lines

    # ------------------------------------------------------------------ #
    # Camera and skeleton drawing (identical to FastTennisVisualizer)
    # ------------------------------------------------------------------ #

    def _add_camera_fast(self, ax, R, T, axis_colors, center_color,
                         marker_shape, axis_len, is_c2w=True):
        """Add camera visualization efficiently."""
        R = np.asarray(R, float).reshape(3, 3)
        T = np.asarray(T, float).reshape(3)
        if is_c2w:
            R_c2w = R
            C = T
        else:
            R_c2w = R.T
            C = -R.T @ T

        axes_lines = []
        for i in range(3):
            axes_lines.append([C, C + axis_len * R_c2w[:, i]])

        axes_collection = Line3DCollection(axes_lines,
                                           colors=axis_colors,
                                           linewidths=2,
                                           zorder=15)
        ax.add_collection(axes_collection)

        ax.scatter([C[0]], [C[1]], [C[2]],
                   s=80, c=center_color, marker=marker_shape,
                   depthshade=False, zorder=15)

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

            ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
                       c=color, s=3, marker=marker,
                       depthshade=False, zorder=20)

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

    # ------------------------------------------------------------------ #
    # View limits (adapted for grid)
    # ------------------------------------------------------------------ #

    def _set_view_limits(self, ax, camera_centers):
        """Set axis limits and view for the mocap grid"""
        border = 2.0
        x_min, x_max = -border, GRID_X_MAX + border
        y_min, y_max = -border, GRID_Y_MAX + border
        z_min, z_max = -0.5, 3.0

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
        ax.set_box_aspect([x_max - x_min, y_max - y_min, z_max - z_min])

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')

        ax.grid(True, alpha=0.25)
        ax.view_init(elev=25, azim=-60)

    def _set_view_limits_zoomed(self, ax, all_joints, camera_centers, zoom_factor=1.5):
        """Set axis limits zoomed in on the poses."""
        all_points = []
        for joints in all_joints:
            if joints is not None and len(joints) > 0:
                if isinstance(joints, np.ndarray):
                    all_points.append(joints)
                else:
                    all_points.append(np.array(joints))

        if not all_points:
            self._set_view_limits(ax, camera_centers)
            return

        all_points = np.vstack(all_points)

        center = all_points.mean(axis=0)
        extent = np.max(np.abs(all_points - center), axis=0)

        padding = 2.0 / zoom_factor
        half_size = np.maximum(extent, 1.0) + padding
        half_size = half_size / zoom_factor

        ax.set_xlim(center[0] - half_size[0], center[0] + half_size[0])
        ax.set_ylim(center[1] - half_size[1], center[1] + half_size[1])
        ax.set_zlim(max(-0.5, center[2] - half_size[2]), center[2] + half_size[2])

        x_range = 2 * half_size[0]
        y_range = 2 * half_size[1]
        z_range = 2 * half_size[2]
        ax.set_box_aspect([x_range, y_range, z_range])

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')

        ax.grid(True, alpha=0.25)
        ax.view_init(elev=25, azim=-60)

    # ------------------------------------------------------------------ #
    # Legends (adapted labels)
    # ------------------------------------------------------------------ #

    def _create_two_camera_legend(self, ax, R1, T1, R2, T2,
                                  cam1_label, cam2_label,
                                  joints1, joints2):
        handles = [Patch(facecolor='#2e8b57', edgecolor='none', label='Mocap Grid')]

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
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=3,
            fontsize=10,
            frameon=True,
        )

    def _create_three_source_legend(self, ax, R1, T1, R2, T2,
                                    cam1_label, cam2_label,
                                    joints1, joints2, joints_fused):
        handles = [Patch(facecolor='#2e8b57', edgecolor='none', label='Mocap Grid')]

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

    # ------------------------------------------------------------------ #
    # Two-camera visualization methods
    # ------------------------------------------------------------------ #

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
        is_c2w=True,
    ):
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.03, 0.0, 0.94, 0.0])

        title_str = f"{title} \nFrame {frame_idx}"
        if global_timestamp is not None:
            global_sec = global_timestamp / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title_str += f"\nGlobal time: {hours:02d}:{minutes:02d}:{seconds:06.3f}"

        ax.set_title(title_str, fontsize=14, pad=4)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.10)

        ax.computed_zorder = False

        ground_frame, grid_surface, white_lines = self._get_grid_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(grid_surface)
        ax.add_collection3d(white_lines)

        camera_centers = []

        if R1 is not None and T1 is not None:
            C1 = self._add_camera_fast(ax, R1, T1,
                                       ['darkred', 'darkgreen', 'darkblue'],
                                       'black', 'o', axis_len, is_c2w=is_c2w)
            camera_centers.append(C1)

        if R2 is not None and T2 is not None:
            C2 = self._add_camera_fast(ax, R2, T2,
                                       ['salmon', 'lightgreen', 'lightblue'],
                                       'gray', '^', axis_len, is_c2w=is_c2w)
            camera_centers.append(C2)

        self._draw_skeletons_batch(ax, list_of_person_joints_1,
                                   self.colors_cam1, 'o', '-')
        self._draw_skeletons_batch(ax, list_of_person_joints_2,
                                   self.colors_cam2, 's', '--')

        self._set_view_limits(ax, camera_centers)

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
        title="3D Skeletons on Mocap Grid",
        output_dir="frames",
        axis_len=1.0,
        figsize=(10, 8),
        dpi=100,
        is_c2w=True,
        pids=None
    ):
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        ax.set_position([0.02, 0.18, 0.96, 0.66])
        fig.suptitle(title, fontsize=22, y=0.98)

        ax.computed_zorder = False

        ground_frame, grid_surface, white_lines = self._get_grid_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(grid_surface)
        ax.add_collection3d(white_lines)

        C = None
        if R is not None and T is not None:
            C = self._add_camera_fast(ax, R, T,
                                      ['red', 'green', 'blue'],
                                      'black', 'o', axis_len, is_c2w=is_c2w)

        all_colors = ['cyan', 'magenta', 'orange', 'pink', 'lime', 'yellow',
                      'red', 'blue', 'green', 'purple', 'brown', 'gray']

        if pids is not None:
            person_colors = [all_colors[int(pid) % len(all_colors)] for pid in pids]
        else:
            person_colors = [all_colors[i % len(all_colors)] for i in range(len(list_of_person_joints))]

        self._draw_skeletons_batch(ax, list_of_person_joints,
                                   person_colors, 'o', '-')

        camera_centers = [C] if C is not None else []
        self._set_view_limits(ax, camera_centers)

        legend_handles = [Patch(facecolor='#2e8b57', edgecolor='none',
                                label='Mocap Grid')]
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
        is_c2w=True,
        zoom_factor=1.0,
        global_frame_idx=None,
        fixed_axis_limits=None,
    ):
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.03, 0.0, 0.94, 0.0])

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

        ax.computed_zorder = False

        ground_frame, grid_surface, white_lines = self._get_grid_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(grid_surface)
        ax.add_collection3d(white_lines)

        camera_centers = []

        if R1 is not None and T1 is not None:
            C1 = self._add_camera_fast(ax, R1, T1,
                                       ['darkred', 'darkgreen', 'darkblue'],
                                       'black', 'o', axis_len, is_c2w=is_c2w)
            camera_centers.append(C1)

        if R2 is not None and T2 is not None:
            C2 = self._add_camera_fast(ax, R2, T2,
                                       ['salmon', 'lightgreen', 'lightblue'],
                                       'gray', '^', axis_len, is_c2w=is_c2w)
            camera_centers.append(C2)

        self._draw_skeletons_batch(ax, list_of_person_joints_1,
                                   self.colors_cam1, 'o', '-')
        self._draw_skeletons_batch(ax, list_of_person_joints_2,
                                   self.colors_cam2, 's', '--')

        fused_colors = ['purple', 'violet', 'indigo']
        self._draw_skeletons_batch(ax, list_of_person_joints_fused,
                                   fused_colors, 'D', '-')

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
            all_joints = list_of_person_joints_1 + list_of_person_joints_2 + list_of_person_joints_fused
            self._set_view_limits_zoomed(ax, all_joints, camera_centers, zoom_factor)
        else:
            self._set_view_limits(ax, camera_centers)

        self._create_three_source_legend(ax, R1, T1, R2, T2,
                                         camera1_label, camera2_label,
                                         list_of_person_joints_1,
                                         list_of_person_joints_2,
                                         list_of_person_joints_fused)
        fig.canvas.draw()
        plt.savefig(file_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)

        return file_path

    def visualize_composite_frame(
        self,
        list_of_person_joints_1,
        list_of_person_joints_2,
        list_of_person_joints_fused,
        frame_idx,
        R1=None, T1=None, camera1_label="Camera 1",
        R2=None, T2=None, camera2_label="Camera 2",
        rgb_annotated_1=None,
        rgb_annotated_2=None,
        title="Fused Poses with RGB",
        output_dir="frames",
        axis_len=1.0,
        figsize=(24, 10),
        dpi=100,
        global_timestamp=None,
        is_c2w=True,
        global_frame_idx=None,
    ):
        """Render composite frame: [3D Grid with poses | Cam1 RGB | Cam2 RGB].

        Args:
            list_of_person_joints_1: List of (25,3) arrays for camera 1 poses
            list_of_person_joints_2: List of (25,3) arrays for camera 2 poses
            list_of_person_joints_fused: List of (25,3) arrays for fused poses
            frame_idx: Sequential frame index for file naming
            R1, T1: Camera 1 rotation/translation (c2w)
            R2, T2: Camera 2 rotation/translation (c2w)
            rgb_annotated_1: Pre-annotated RGB image for cam1 (H,W,3) in RGB
            rgb_annotated_2: Pre-annotated RGB image for cam2 (H,W,3) in RGB
            title: Figure title
            output_dir: Directory to save frames
            global_timestamp: Timestamp in ms for display
            global_frame_idx: Original frame index for display
        """
        import matplotlib.gridspec as gridspec

        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        fig = plt.figure(figsize=figsize, dpi=dpi)

        # Layout: 3D grid on left (wider), two RGB panels stacked on right
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.3, 1], hspace=0.08, wspace=0.02)

        # --- 3D Grid View (left, spans both rows) ---
        ax_3d = fig.add_subplot(gs[:, 0], projection='3d')
        ax_3d.computed_zorder = False

        display_frame = global_frame_idx if global_frame_idx is not None else frame_idx
        title_str = f"{title}\nFrame {display_frame}"
        if global_timestamp is not None:
            global_sec = global_timestamp / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title_str += f"\nGlobal time: {hours:02d}:{minutes:02d}:{seconds:06.3f}"

        ax_3d.set_title(title_str, fontsize=14, pad=4)

        ground_frame, grid_surface, white_lines = self._get_grid_collections()
        ax_3d.add_collection3d(ground_frame)
        ax_3d.add_collection3d(grid_surface)
        ax_3d.add_collection3d(white_lines)

        camera_centers = []

        if R1 is not None and T1 is not None:
            C1 = self._add_camera_fast(ax_3d, R1, T1,
                                       ['darkred', 'darkgreen', 'darkblue'],
                                       'black', 'o', axis_len, is_c2w=is_c2w)
            camera_centers.append(C1)

        if R2 is not None and T2 is not None:
            C2 = self._add_camera_fast(ax_3d, R2, T2,
                                       ['salmon', 'lightgreen', 'lightblue'],
                                       'gray', '^', axis_len, is_c2w=is_c2w)
            camera_centers.append(C2)

        self._draw_skeletons_batch(ax_3d, list_of_person_joints_1,
                                   self.colors_cam1, 'o', '-')
        self._draw_skeletons_batch(ax_3d, list_of_person_joints_2,
                                   self.colors_cam2, 's', '--')
        self._draw_skeletons_batch(ax_3d, list_of_person_joints_fused,
                                   self.fused_colors, 'D', '-')

        self._set_view_limits(ax_3d, camera_centers)

        self._create_three_source_legend(ax_3d, R1, T1, R2, T2,
                                         camera1_label, camera2_label,
                                         list_of_person_joints_1,
                                         list_of_person_joints_2,
                                         list_of_person_joints_fused)

        # --- RGB panels ---
        ax_rgb1 = fig.add_subplot(gs[0, 1])
        if rgb_annotated_1 is not None:
            ax_rgb1.imshow(rgb_annotated_1)
        else:
            ax_rgb1.text(0.5, 0.5, "No RGB available", ha='center', va='center',
                         transform=ax_rgb1.transAxes, fontsize=12, color='gray')
        ax_rgb1.set_title(camera1_label, fontsize=12)
        ax_rgb1.axis('off')

        ax_rgb2 = fig.add_subplot(gs[1, 1])
        if rgb_annotated_2 is not None:
            ax_rgb2.imshow(rgb_annotated_2)
        else:
            ax_rgb2.text(0.5, 0.5, "No RGB available", ha='center', va='center',
                         transform=ax_rgb2.transAxes, fontsize=12, color='gray')
        ax_rgb2.set_title(camera2_label, fontsize=12)
        ax_rgb2.axis('off')

        fig.canvas.draw()
        plt.savefig(file_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)

        return file_path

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
        point_size=8,
        line_width=2,
        alpha=0.6,
    ):
        """Project 3D joints onto an RGB image and draw them."""
        import cv2

        annotated_image = rgb_image.copy()
        H, W = annotated_image.shape[:2]
        overlay = annotated_image.copy()

        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ T_c2w

        if joint_colors is None:
            default_colors = [
                (0, 255, 255), (255, 165, 0), (255, 0, 255),
                (0, 255, 0), (255, 192, 203), (255, 255, 0),
            ]
            joint_colors = [default_colors[i % len(default_colors)] for i in range(len(joints))]

        if joints.ndim == 2:
            joints = joints[np.newaxis, :, :]

        for person_idx, person_joints in enumerate(joints):
            color = joint_colors[person_idx]
            if isinstance(color, str):
                color_map = {
                    'cyan': (255, 255, 0), 'orange': (0, 165, 255),
                    'magenta': (255, 0, 255), 'lime': (0, 255, 0),
                    'pink': (203, 192, 255), 'yellow': (0, 255, 255),
                    'red': (0, 0, 255), 'blue': (255, 0, 0),
                    'green': (0, 255, 0), 'purple': (128, 0, 128),
                }
                color = color_map.get(color.lower(), (255, 255, 255))

            projected_points = []
            for joint in person_joints:
                P_cam = R_w2c @ joint + t_w2c
                if P_cam[2] <= 0:
                    projected_points.append(None)
                    continue
                uvw = K @ P_cam
                u = uvw[0] / uvw[2]
                v = uvw[1] / uvw[2]
                if 0 <= u < W and 0 <= v < H:
                    projected_points.append((int(u), int(v)))
                else:
                    projected_points.append(None)

            if draw_skeleton:
                for (i, j) in self.skeleton_pairs:
                    if i < len(projected_points) and j < len(projected_points):
                        pt1 = projected_points[i]
                        pt2 = projected_points[j]
                        if pt1 is not None and pt2 is not None:
                            cv2.line(overlay, pt1, pt2, color, line_width)

            for pt in projected_points:
                if pt is not None:
                    cv2.circle(overlay, pt, point_size, color, -1)
                    cv2.circle(overlay, pt, point_size, (0, 0, 0), 1)

            if joint_labels is not None and person_idx < len(joint_labels):
                label = joint_labels[person_idx]
                for pt in projected_points:
                    if pt is not None:
                        label_pos = (pt[0], max(20, pt[1] - 15))
                        cv2.putText(annotated_image, label, label_pos,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        cv2.putText(annotated_image, label, label_pos,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                        break

        cv2.addWeighted(overlay, alpha, annotated_image, 1 - alpha, 0, annotated_image)
        return annotated_image

    def visualize_camera_on_grid(
        self,
        R, T, out_path="camera_on_grid.png",
        axis_len=1.0, figsize=(8, 6),
        line_width_m=0.06,
        line_z_lift=0.01,
        is_c2w=False
    ):
        """Visualize a camera on the mocap grid."""
        R = np.asarray(R, float).reshape(3, 3)
        T = np.asarray(T, float).reshape(3)

        if is_c2w:
            R_c2w = R
            C = T
        else:
            R_c2w = R.T
            C = -R.T @ T

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        # Gray ground frame
        ground_frame, grid_surface, white_lines = self._get_grid_collections()
        ax.add_collection3d(ground_frame)

        # Split grid into smaller sections for better depth sorting
        def create_grid_tiles(x_divs=4, y_divs=5):
            polys = []
            x_vals = np.linspace(0, GRID_X_MAX, x_divs + 1)
            y_vals = np.linspace(0, GRID_Y_MAX, y_divs + 1)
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

        grid_polys = create_grid_tiles(4, 5)
        grid_face = Poly3DCollection(grid_polys,
                                     facecolors='#2e8b57', edgecolors='none',
                                     alpha=0.85, zorder=1)
        ax.add_collection3d(grid_face)
        ax.computed_zorder = False

        ax.add_collection3d(white_lines)

        # Camera axes
        origin = C
        ax.plot([origin[0], origin[0] + axis_len * R_c2w[0, 0]],
                [origin[1], origin[1] + axis_len * R_c2w[1, 0]],
                [origin[2], origin[2] + axis_len * R_c2w[2, 0]], color='red', linewidth=2)
        ax.plot([origin[0], origin[0] + axis_len * R_c2w[0, 1]],
                [origin[1], origin[1] + axis_len * R_c2w[1, 1]],
                [origin[2], origin[2] + axis_len * R_c2w[2, 1]], color='green', linewidth=2)
        ax.plot([origin[0], origin[0] + axis_len * R_c2w[0, 2]],
                [origin[1], origin[1] + axis_len * R_c2w[1, 2]],
                [origin[2], origin[2] + axis_len * R_c2w[2, 2]], color='blue', linewidth=2)
        ax.scatter([origin[0]], [origin[1]], [origin[2]], s=40, c='k', depthshade=False)

        # Drop line
        ground = np.array([origin[0], origin[1], 0.0])
        ax.plot([origin[0], ground[0]], [origin[1], ground[1]], [origin[2], ground[2]],
                color='black', linewidth=0.5, zorder=12)
        ax.scatter([ground[0]], [ground[1]], [ground[2]],
                   s=10, c='black', depthshade=False, zorder=13)

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')

        border = 2.0
        x_min, x_max = -border, GRID_X_MAX + border
        y_min, y_max = -border, GRID_Y_MAX + border

        x_min = min(x_min, origin[0] - 1.0)
        x_max = max(x_max, origin[0] + 1.0)
        y_min = min(y_min, origin[1] - 1.0)
        y_max = max(y_max, origin[1] + 1.0)
        z_min, z_max = 0.0, 5

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_min, z_max)
        ax.set_box_aspect([x_max - x_min, y_max - y_min, z_max - z_min])
        ax.grid(True, alpha=0.25)
        ax.view_init(elev=25, azim=-60)

        ax.legend(handles=[Patch(facecolor='#2e8b57', edgecolor='none', label='Mocap Grid')],
                  loc='upper right')

        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close(fig)

    # ------------------------------------------------------------------ #
    # N-camera visualization methods
    # ------------------------------------------------------------------ #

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

        ground_frame, grid_surface, white_lines = self._get_grid_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(grid_surface)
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

        self._set_view_limits(ax, camera_centers)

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

        ground_frame, grid_surface, white_lines = self._get_grid_collections()
        ax.add_collection3d(ground_frame)
        ax.add_collection3d(grid_surface)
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

        self._draw_skeletons_batch(ax, list_of_person_joints_fused,
                                   self.fused_colors, 'D', '-')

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

    def visualize_n_cameras_composite_frame(
        self,
        list_of_camera_joints,
        list_of_person_joints_fused,
        frame_idx,
        rotations=None,
        translations=None,
        camera_labels=None,
        rgb_images=None,
        title="Fused Poses with RGB",
        output_dir="frames",
        axis_len=1.0,
        dpi=100,
        global_timestamp=None,
        is_c2w=True,
        global_frame_idx=None,
    ):
        """Render wide composite: [3D Grid | Cam1 RGB | Cam2 RGB | ... | CamN RGB].

        Args:
            list_of_camera_joints: List of N lists, each containing (25,3) arrays
            list_of_person_joints_fused: List of (25,3) fused pose arrays
            frame_idx: Sequential frame index for file naming
            rotations: List of N 3x3 rotation matrices (c2w)
            translations: List of N 3x1 translation vectors (c2w)
            camera_labels: List of N camera name strings
            rgb_images: List of N pre-annotated RGB images (H,W,3) or None entries
            title: Figure title
            output_dir: Output directory for frame PNGs
            global_timestamp: Timestamp in ms
            global_frame_idx: Original frame index
        """
        import matplotlib.gridspec as gridspec

        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")

        N = len(list_of_camera_joints)
        if camera_labels is None:
            camera_labels = [f'Camera {i}' for i in range(N)]
        if rgb_images is None:
            rgb_images = [None] * N

        # Layout: 3D grid + N RGB panels
        n_cols = 1 + N
        width_ratios = [1.3] + [1] * N
        fig_width = 8 + 5 * N
        fig_height = 8

        fig = plt.figure(figsize=(fig_width, fig_height), dpi=dpi)
        gs = gridspec.GridSpec(1, n_cols, width_ratios=width_ratios, wspace=0.02)

        # --- 3D Grid View ---
        ax_3d = fig.add_subplot(gs[0, 0], projection='3d')
        ax_3d.computed_zorder = False

        display_frame = global_frame_idx if global_frame_idx is not None else frame_idx
        title_str = f"{title}\nFrame {display_frame}"
        if global_timestamp is not None:
            global_sec = global_timestamp / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title_str += f"\n{hours:02d}:{minutes:02d}:{seconds:06.3f}"

        ax_3d.set_title(title_str, fontsize=12, pad=4)

        ground_frame, grid_surface, white_lines = self._get_grid_collections()
        ax_3d.add_collection3d(ground_frame)
        ax_3d.add_collection3d(grid_surface)
        ax_3d.add_collection3d(white_lines)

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
                    C = self._add_camera_fast(ax_3d, R, T, ax_colors, center_color,
                                              marker, axis_len, is_c2w=is_c2w)
                    camera_centers.append(C)

            colors = self.n_camera_colors[cam_idx % len(self.n_camera_colors)]
            marker = self.n_camera_markers[cam_idx % len(self.n_camera_markers)]
            linestyle = self.n_camera_linestyles[cam_idx % len(self.n_camera_linestyles)]
            self._draw_skeletons_batch(ax_3d, list_of_camera_joints[cam_idx],
                                       colors, marker, linestyle)

        self._draw_skeletons_batch(ax_3d, list_of_person_joints_fused,
                                   self.fused_colors, 'D', '-')

        self._set_view_limits(ax_3d, camera_centers)

        # Legend
        legend_handles = []
        for cam_idx in range(N):
            color = self.n_camera_colors[cam_idx % len(self.n_camera_colors)][0]
            marker = self.n_camera_markers[cam_idx % len(self.n_camera_markers)]
            linestyle = self.n_camera_linestyles[cam_idx % len(self.n_camera_linestyles)]
            legend_handles.append(
                Line2D([0], [0], color=color, marker=marker, linestyle=linestyle,
                       label=camera_labels[cam_idx])
            )
        legend_handles.append(
            Line2D([0], [0], color='purple', marker='D', linestyle='-',
                   label=f'Fused ({len(list_of_person_joints_fused)}p)')
        )
        ax_3d.legend(handles=legend_handles, loc='upper right', fontsize=7, ncol=2)

        # --- RGB panels ---
        for cam_idx in range(N):
            ax_rgb = fig.add_subplot(gs[0, 1 + cam_idx])
            if rgb_images[cam_idx] is not None:
                ax_rgb.imshow(rgb_images[cam_idx])
            else:
                ax_rgb.text(0.5, 0.5, "No RGB", ha='center', va='center',
                            transform=ax_rgb.transAxes, fontsize=12, color='gray')
                ax_rgb.set_facecolor('#333333')
            ax_rgb.set_title(camera_labels[cam_idx], fontsize=10)
            ax_rgb.axis('off')

        fig.canvas.draw()
        plt.savefig(file_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
        return file_path
