
import os
import shutil

# Paths
base_dir = r"d:\Plant-Disease-Detector-main"
target_train_dir = os.path.join(base_dir, "dataset", "dataset", "train")
source_train_dir = os.path.join(base_dir, "dataset", "dataset", "dataset", "train")

target_test_dir = os.path.join(base_dir, "dataset", "dataset", "test")
source_test_dir = os.path.join(base_dir, "dataset", "dataset", "dataset", "test")

def copy_and_merge(source, target):
    if not os.path.exists(source):
        print(f"Source {source} missing.")
        return
    
    print(f"Copying from {source} to {target}...")
    try:
        # copytree with dirs_exist_ok=True (Python 3.8+) allows merging
        shutil.copytree(source, target, dirs_exist_ok=True)
        print("Copy complete.")
    except Exception as e:
        print(f"Error copying: {e}")

print("Starting reorganization...")
copy_and_merge(source_train_dir, target_train_dir)
copy_and_merge(source_test_dir, target_test_dir)

# Now delete the source directory recursively
nested_dataset_dir = os.path.join(base_dir, "dataset", "dataset", "dataset")
print(f"Removing {nested_dataset_dir}...")
try:
    if os.path.exists(nested_dataset_dir):
        shutil.rmtree(nested_dataset_dir)
        print("Removal complete.")
except Exception as e:
    print(f"Error removing source: {e}")

print("Dataset reorganization complete.")
