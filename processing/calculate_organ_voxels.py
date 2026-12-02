from pathlib import Path
import numpy as np
import pandas as pd

data_dir = Path("/Users/caiogould/CS230project/processed_data")

organ_labels = {
    "Lung_L": 1,
    "Lung_R": 2,
    "Heart": 3,
    "Esophagus": 4,
    "SpinalCord": 5,
}

results = []

for split in ["train", "validation"]:
    mask_paths = sorted((data_dir / split).glob("*_masks.npy"))

    for path in mask_paths:
        masks = np.load(path, mmap_mode="r")
        patient_id = path.stem.replace("_masks", "")

        row = {
            "split": split,
            "patient_id": patient_id,
        }

        for organ, label in organ_labels.items():
            row[organ] = int(np.count_nonzero(masks == label))

        results.append(row)

df = pd.DataFrame(results)

output_path = data_dir / "organ_voxel_counts.csv"
df.to_csv(output_path, index=False)

print(df.to_string(index=False))
print(f"\nSaved to {output_path}")