import os
import shutil

from config import (
    GVHMR_DOCUMENTED_RESULTS_ROOT,
    GVHMR_RESULTS_ROOT,
    GVHMR_TARGET_FILE,
    GVHMR_TRANSFER_STAGING,
)

SOURCE_BASE = str(GVHMR_RESULTS_ROOT)
DEST_BASE = str(GVHMR_DOCUMENTED_RESULTS_ROOT)
TRANSFER_STAGING = str(GVHMR_TRANSFER_STAGING)
TARGET_FILE = GVHMR_TARGET_FILE

def process_results():
    # Create necessary directories
    os.makedirs(DEST_BASE, exist_ok=True)
    os.makedirs(TRANSFER_STAGING, exist_ok=True)

    for root, dirs, files in os.walk(SOURCE_BASE):
        if TARGET_FILE in files:
            folder_name = os.path.basename(root)
            source_file_path = os.path.join(root, TARGET_FILE)
            
            # 1. Copy and rename .pkl to the staging area
            new_pkl_name = f"{folder_name}.pkl"
            staging_path = os.path.join(TRANSFER_STAGING, new_pkl_name)
            shutil.copy2(source_file_path, staging_path)
            print(f"Prepared: {new_pkl_name}")

            # 2. Move the entire original folder to documented_results
            final_folder_dest = os.path.join(DEST_BASE, folder_name)
            
            # Avoid overwriting if it already exists
            if not os.path.exists(final_folder_dest):
                shutil.move(root, DEST_BASE)
                print(f"Moved folder to: {DEST_BASE}")
            else:
                print(f"Warning: Folder {folder_name} already exists in documentation. Skipping move.")

if __name__ == "__main__":
    process_results()
