import numpy as np
from pathlib import Path
from scipy.ndimage import zoom

data_dir = Path("/Users/caiogould/CS230project/processed_data_consolidated_3D")
output_dir = Path("/Users/caiogould/CS230project/processed_data_downsampled_3D")
output_dir.mkdir(parents=True, exist_ok=True)

img_depth = 64
img_height = 64
img_width = 64

def resize_3d(volume, order):
    target_shape = (img_depth, img_height, img_width)

    factors = [
        target / original
        for target, original in zip(target_shape, volume.shape[:3])
    ]

    return zoom(volume, factors, order=order)

def downsample_data(data, order):
    volumes = []

    for i, volume in enumerate(data):
        volumes.append(resize_3d(volume, order))

    return np.stack(volumes)

#for split in ["train", "validation"]:
for split in ["test"]:

    images = np.load(data_dir / f"{split}_images.npy", mmap_mode="r")
    masks = np.load(data_dir / f"{split}_masks.npy", mmap_mode="r")

    print(f"Processing {split} images...", flush=True)
    images_downsampled = downsample_data(images, order=1).astype(np.float32)

    print(f"Processing {split} masks...", flush=True)
    masks_downsampled = downsample_data(masks, order=0).astype(np.int32)

    np.save(output_dir / f"{split}_images.npy", images_downsampled)
    np.save(output_dir / f"{split}_masks.npy", masks_downsampled)

    print(f"{split}: {images_downsampled.shape}", flush=True)