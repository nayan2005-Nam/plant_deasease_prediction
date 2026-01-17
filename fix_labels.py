
import os

test_dir = 'dataset/dataset/test'
labels_path = 'model/labels.txt'

classes = sorted([d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))])

print(f"Found {len(classes)} classes.")

with open(labels_path, 'w') as f:
    for c in classes:
        f.write(c + '\n')

print(f"Wrote {len(classes)} labels to {labels_path}")
