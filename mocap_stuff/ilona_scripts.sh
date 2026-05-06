python load_mocap_data.py \
    --mocap_csv /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_2.csv \
    --manual_start_time '2026-02-13 16:47:45.000'

python load_mocap_data.py \
    --mocap_csv /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_1.csv \
    --manual_start_time '2026-02-13 16:43:56.000'

# # visualize just the mocap data:
python mocap_visualize_fused_result.py \
   --world4d_path /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_1_world4d.pkl \
   --output_dir mocap_visualization/mocap1


python mocap_visualize_fused_result.py \
   --world4d_path /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_2_world4d.pkl \
   --output_dir mocap_visualization/mocap2

python mocap_visualize_fused_result.py \
   --world4d_path ../prompthmr/temp_frames/feb_16/multi_cam_fusion/world4d_fused.pkl \
   --output_dir mocap_visualization/mocap_fused_phmr_poses \
   --fused_pose \
   --max_num_frames 500

# # fuse pose estimates for two pose sessions
# # python mocap_visualize_time_calibrated_two_processed_world4ds_procrustes_aligned.py \
# #     --world4d_path_1 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_45_000_court1_X_8_16_50_36_513/world_fuse.pkl \
# #     --world4d_path_2 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_38_000_court1_X_2_16_50_42_008/world_fuse.pkl \
# #     --output_dir ../prompthmr/temp_frames/feb_16/mocap2/ \
# #     --start_offset -500 \
# #     --end_offset 500 \
# #     --offset_step 100 \
# #     --chunk_size 1000 \
# #     --num_optimization_chunks 4 \
# #     --start_frame 0 \
# #     --num_frames 1000 \
# #     --frame_subsample 5 \
# #     --generate_videos \
# #     --force

# python mocap_visualize_time_calibrated_two_processed_world4ds_procrustes_aligned.py \
#     --world4d_path_1 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_45_000_court1_X_8_16_50_36_513/world_fuse.pkl \
#     --world4d_path_2 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_38_000_court1_X_2_16_50_42_008/world_fuse.pkl \
#     --output_dir ../prompthmr/temp_frames/feb_16/mocap2/ \
#     --start_offset -500 \
#     --end_offset 500 \
#     --offset_step 100 \
#     --chunk_size 1000 \
#     --num_optimization_chunks 4 \
#     --start_frame 0 \
#     --num_frames 1000 \
#     --frame_subsample 5 \
#     --generate_videos \
#     --force

# # visualize fused pose error with mocap pose estimate:
# python mocap_error_analysis.py --fused_world4d ../prompthmr/temp_frames/feb_16/mocap2/world4d_fused.pkl --mocap_world4d /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_1_world4d.pkl

# python mocap_error_analysis.py --fused_world4d ../prompthmr/temp_frames/feb_16/mocap2/world4d_fused.pkl --mocap_world4d /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_2_world4d.pkl


# # visualize mocap phmr results:

# python mocap_visualize_fused_result.py \
#     --world4d_path /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_43_28_000_court1_X_7_16_46_44_748/world_fuse.pkl \
#     --max_num_frames 5000 \
#     --output_dir ../prompthmr/temp_frames/feb_16/mocap_results_vis/02_13_2026_16_43_28_000_court1_X_7_16_46_44_748