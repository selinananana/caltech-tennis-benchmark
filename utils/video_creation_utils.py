import sys
import os

import imageio.v3 as iio
import glob
import pdb
from tqdm import tqdm

from PIL import Image
from reportlab.lib.pagesizes import letter, landscape
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

def create_video_from_frames(start_frame, end_frame, fps=30, output_dir="frames",
                             video_filename="skeleton_animation.mp4",
                             delete_og_images=False,
                             create_pdf=False,
                             pdf_columns=3,
                             pdf_rows_per_page=3):
    """
    Create a video from frame images, optionally create a PDF, and optionally delete original images.
    
    Args:
        start_frame: First frame number (inclusive)
        end_frame: Last frame number (inclusive)
        fps: Frames per second for video
        output_dir: Directory containing frame images
        video_filename: Output video filename
        delete_og_images: If True, delete original frame images after processing
        create_pdf: If True, generate a PDF containing all frames
        pdf_columns: Number of columns in PDF grid
        pdf_rows_per_page: Number of rows per PDF page
    """
    
    
    video_path = os.path.join(output_dir, video_filename)
    print(f"Creating video: {video_path}")

    image_files = sorted(glob.glob(os.path.join(output_dir, "frame_*.png")))

    frames_to_read = []
    for f in image_files:
        # Handle both frame_0001.png and frame_000001.png formats
        basename = os.path.basename(f).replace("frame_", "").replace(".png", "")
        frame_num = int(basename)
        if start_frame <= frame_num <= end_frame:
            frames_to_read.append(f)

    if len(frames_to_read) == 0:
        print("No frames found to process!")
        return

    # Read images with progress bar
    print("Reading frames...")
    images = []
    for f in tqdm(frames_to_read, desc="Loading frames", unit="frame"):
        images.append(iio.imread(f))

    # Create video
    print("Writing video...")
    iio.imwrite(
        video_path,
        images,
        fps=fps,
        codec='libx264',
        pixelformat='yuv420p',
        quality=10,
    )
    print(f"Video saved successfully to {video_path}")

    # Create PDF if requested
    if create_pdf:
        pdf_filename = video_filename.replace('.mp4', '.pdf')
        pdf_path = os.path.join(output_dir, pdf_filename)
        print(f"Creating PDF: {pdf_path}")
        
        # Use landscape letter size for more horizontal space
        page_width, page_height = landscape(letter)
        
        # Calculate image dimensions
        margin = 0.2 * inch
        usable_width = page_width - 2 * margin
        usable_height = page_height - 2 * margin
        
        img_width = usable_width / pdf_columns
        img_height = usable_height / pdf_rows_per_page
        
        # Keep aspect ratio
        img_size = min(img_width, img_height) * 0.95
        
        images_per_page = pdf_columns * pdf_rows_per_page
        
        c = canvas.Canvas(pdf_path, pagesize=landscape(letter))
        
        for idx, frame_path in enumerate(frames_to_read):
            page_idx = idx % images_per_page
            row = page_idx // pdf_columns
            col = page_idx % pdf_columns

            x = margin + col * img_width + (img_width - img_size) / 2
            y = page_height - margin - (row + 1) * img_height + (img_height - img_size) / 2 + 6

            # Compute frame number first
            frame_num = int(os.path.basename(frame_path).replace("frame_", "").replace(".png", ""))

            # Draw image
            c.drawImage(frame_path, x, y, width=img_size, height=img_size, preserveAspectRatio=True)

            # Caption below image
            c.setFont("Helvetica", 6)
            c.drawCentredString(x + img_size / 2, y - 10, f"Frame {frame_num}")

            if page_idx == images_per_page - 1 and idx < len(frames_to_read) - 1:
                c.showPage()
        
        c.save()
        print(f"PDF saved successfully to {pdf_path}")

    # Clean up images if requested
    if delete_og_images:
        print("Cleaning up intermediate image files...")
        for f in tqdm(frames_to_read, desc="Cleaning up", unit="file"):
            os.remove(f)
        # Remove directory only if empty
        try:
            os.rmdir(output_dir)
        except OSError:
            pass