import os

from config import GVHMR_RESULTS_ROOT, GVHMR_TARGET_FILE

def find_folders_with_file(root_path, target_file):
    print(f"Searching for '{target_file}' in: {root_path}\n")
    found_any = False
    
    # os.walk yields a 3-tuple: (dirpath, dirnames, filenames)
    for root, dirs, files in os.walk(root_path):
        if target_file in files:
            print(root)
            found_any = True
            
    if not found_any:
        print("No matching folders found.")

if __name__ == "__main__":
    base_directory = str(GVHMR_RESULTS_ROOT)
    target = GVHMR_TARGET_FILE

    find_folders_with_file(base_directory, target)
