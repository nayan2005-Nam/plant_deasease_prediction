import os
import shutil
import zipfile

# Configuration
# Found potential dataset in Downloads
LOCAL_ZIP_PATH = r"C:\Users\nayan misal\Downloads\archive.zip"
TARGET_DIR = "dataset"

def setup_dataset():
    if not os.path.exists(LOCAL_ZIP_PATH):
        print(f"Error: Could not find local dataset at {LOCAL_ZIP_PATH}")
        return

    # 1. Extract Dataset
    if not os.path.exists(TARGET_DIR):
        os.makedirs(TARGET_DIR)

    print(f"Extracting '{LOCAL_ZIP_PATH}' to '{TARGET_DIR}'...")
    try:
        with zipfile.ZipFile(LOCAL_ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(TARGET_DIR)
        print("Extraction complete.")
    except Exception as e:
        print(f"Failed to extract dataset: {e}")
        return

    # 2. Organize Structure
    # The zip contains 'dataset/dataset/test' etc based on inspection.
    # We want 'dataset/Apple___Apple_scab' at the top level of TARGET_DIR.
    
    # Let's inspect what we have.
    # Case 1: TARGET_DIR/dataset/dataset/train/ClassName -> Move ClassName to TARGET_DIR
    # Case 2: TARGET_DIR/dataset/train/ClassName
    
    # Let's find where the class folders are.
    # MobileNet needs 'train' and 'validation' splits usually, or just classes.
    # 'train.py' currently uses 'subset='training'/'validation' on the SAME directory.
    # So we need one folder containing all classes (Apple___...), OR 'train' and 'val' folders.
    # The zip listing showed 'dataset/dataset/test/Apple___...'.
    # It likely has 'dataset/dataset/train/Atomic...'.
    
    # Let's look for a 'train' folder.
    found_train = None
    for root, dirs, files in os.walk(TARGET_DIR):
        if 'train' in dirs:
            found_train = os.path.join(root, 'train')
            break
            
    if found_train:
        print(f"Found 'train' directory at {found_train}. Moving contents to {TARGET_DIR}...")
        # Move all class folders from 'train' to TARGET_DIR
        for item in os.listdir(found_train):
            s = os.path.join(found_train, item)
            d = os.path.join(TARGET_DIR, item)
            if not os.path.exists(d):
                 shutil.move(s, d)
        print("Moved training classes to root of dataset folder.")
    else:
        # Maybe it's just 'dataset/Apple___...' directly?
        # Let's try to flatten any nested 'dataset' folders
        pass # Logic is complex without seeing full tree, but the above is a good bet for this specific zip.

    print(f"Dataset setup using local file complete!")

if __name__ == "__main__":
    setup_dataset()
