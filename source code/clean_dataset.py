import os
from PIL import Image

DATASET_PATH = r"D:\terrainbasedspeed\dataset"

bad_files = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        path = os.path.join(root, file)

        try:
            with Image.open(path) as img:
                img.verify()
        except Exception:
            print("Removing corrupted:", path)
            bad_files.append(path)
            try:
                os.remove(path)
            except:
                print("Could not delete:", path)

print("\nDone.")
print("Removed files:", len(bad_files))