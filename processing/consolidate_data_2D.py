import numpy as np
from pathlib import Path
from numpy.lib.format import open_memmap

data_dir = Path("processed_data")
output_dir = Path("processed_data_consolidated_2D")
output_dir.mkdir(parents=True, exist_ok=True)

def consolidate_split(split):
    split_dir = data_dir / split
    image_paths = sorted(split_dir.glob("*_images.npy"))

    if not image_paths:
        raise ValueError(f"No images found in {split_dir}")

    total_slices = sum(
        np.load(p, mmap_mode="r").shape[0]
        for p in image_paths
    )

    shape = (total_slices, 512, 512)

    images_out = open_memmap(
        output_dir / f"{split}_images.npy",
        mode="w+", dtype=np.float32, shape=shape
    )
    masks_out = open_memmap(
        output_dir / f"{split}_masks.npy",
        mode="w+", dtype=np.uint8, shape=shape
    )

    boundaries = [0]

    for path in image_paths:
        images = np.load(path, mmap_mode="r")
        masks = np.load(
            split_dir / path.name.replace("_images.npy", "_masks.npy"),
            mmap_mode="r"
        )

        start = boundaries[-1]
        end = start + len(images)

        images_out[start:end] = images
        masks_out[start:end] = masks
        boundaries.append(end)

        print(f"{path.stem}: {len(images)} slices", flush=True)

    images_out.flush()
    masks_out.flush()
    del images_out, masks_out

    np.save(output_dir / f"{split}_boundaries.npy", boundaries)

    print(f"{split}: {total_slices} slices saved")

consolidate_split("train")
consolidate_split("validation")