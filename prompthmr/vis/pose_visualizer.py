class PoseVisualizer:
    def __init__(self, smplx):
        self.smplx = smplx
        
    def get_vertices(self, world4d):
        """Extract vertices from world4d data"""
        vertices_list = []
        for k in world4d:
            world3d = world4d[k]
            if len(world3d["track_id"]) == 0 or "pose" not in world3d:
                continue
            rotmat = axis_angle_to_matrix(world3d["pose"].reshape(-1, 55, 3))
            verts = (
                self.smplx(
                    global_orient=rotmat[:, :1].cuda(),
                    body_pose=rotmat[:, 1:22].cuda(),
                    betas=world3d["shape"].cuda(),
                    transl=world3d["trans"].cuda(),
                )
                .vertices.cpu()
                .numpy()
            )
            vertices_list.append(verts)
        return vertices_list
    
    def plot_pose_3d(self, vertices, ax, color='blue', alpha=0.7):
        """Plot 3D pose using vertices"""
        if len(vertices) == 0:
            return
            
        # Use the first person's vertices if multiple people
        verts = vertices[0] if len(vertices) > 0 else vertices
        
        # Plot mesh as scatter points (simplified visualization)
        ax.scatter(verts[:, 0], verts[:, 1], verts[:, 2], 
                  c=color, alpha=alpha, s=1)
        
        # Set equal aspect ratio
        max_range = np.array([verts[:, 0].max() - verts[:, 0].min(),
                             verts[:, 1].max() - verts[:, 1].min(),
                             verts[:, 2].max() - verts[:, 2].min()]).max() / 2.0
        
        mid_x = (verts[:, 0].max() + verts[:, 0].min()) * 0.5
        mid_y = (verts[:, 1].max() + verts[:, 1].min()) * 0.5
        mid_z = (verts[:, 2].max() + verts[:, 2].min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
    
    def create_pose_comparison_grid(self, world4d1, world4d2, frame_indices, grid_size=(5, 4)):
        """Create a grid of pose comparisons for specified frames"""
        rows, cols = grid_size
        total_plots = rows * cols
        
        fig = plt.figure(figsize=(16, 12))
        
        for i, frame_idx in enumerate(frame_indices[:total_plots]):
            ax = fig.add_subplot(rows, cols, i + 1, projection='3d')
            
            # Get vertices for both poses at this frame
            if frame_idx in world4d1:
                vertices1 = self.get_vertices({frame_idx: world4d1[frame_idx]})
                self.plot_pose_3d(vertices1, ax, color='blue', alpha=0.7)
            
            if frame_idx in world4d2:
                vertices2 = self.get_vertices({frame_idx: world4d2[frame_idx]})
                self.plot_pose_3d(vertices2, ax, color='red', alpha=0.7)
            
            ax.set_title(f'Frame {frame_idx}', fontsize=10)
        
        plt.tight_layout()
        return fig