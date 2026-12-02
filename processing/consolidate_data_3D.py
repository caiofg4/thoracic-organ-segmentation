import numpy as np
from pathlib import Path
from numpy.lib.format import open_memmap

data_dir = Path("processed_data")
output_dir = Path("processed_data_consolidated_3D")
output_dir.mkdir(parents=True, exist_ok=True)

#splits = ("train", "validation")
splits = ("test",)
image_paths = {}

for split in splits:
    split_dir = data_dir / split
    image_paths[split] = sorted(split_dir.glob("*_images.npy"))
    if not image_paths[split]:
        raise ValueError(f"No images found in {split_dir}")

max_depth = 512

def consolidate_split(split):
    paths = image_paths[split]
    first_shape = np.load(paths[0], mmap_mode="r").shape
    height, width = first_shape[1:]
    shape = (len(paths), max_depth, height, width)

    images_out = open_memmap(
        output_dir / f"{split}_images.npy",
        mode="w+", dtype=np.float32, shape=shape
    )
    masks_out = open_memmap(
        output_dir / f"{split}_masks.npy",
        mode="w+", dtype=np.uint8, shape=shape
    )

    images_out[:] = 0
    masks_out[:] = 0

    lengths = []
    starts = []
    for i, path in enumerate(paths):
        images = np.load(path, mmap_mode="r")
        mask_path = path.with_name(path.name.replace("_images.npy", "_masks.npy"))
        masks = np.load(mask_path, mmap_mode="r")

        depth = images.shape[0]

        if depth <= max_depth:
            # Center-pad
            start = (max_depth - depth) // 2
            end = start + depth

            images_out[i, start:end] = images
            masks_out[i, start:end] = masks

            lengths.append(depth)
            starts.append(start)

            print(f"{path.stem}: {depth} slices, padded to {max_depth}", flush=True)

        else:
            # Center-crop
            crop_start = (depth - max_depth) // 2
            crop_end = crop_start + max_depth

            images_out[i] = images[crop_start:crop_end]
            masks_out[i] = masks[crop_start:crop_end]

            lengths.append(max_depth)
            starts.append(0)

            print(f"{path.stem}: {depth} slices, cropped to {max_depth}", flush=True)

    images_out.flush()
    masks_out.flush()
    del images_out, masks_out

    np.save(output_dir / f"{split}_lengths.npy", np.asarray(lengths, dtype=np.int32))
    np.save(output_dir / f"{split}_starts.npy", np.asarray(starts, dtype=np.int32))
    np.save(output_dir / f"{split}_patient_names.npy", np.asarray([
        path.name.removesuffix("_images.npy") for path in paths
    ]))
    print(f"{split}: {len(paths)} volumes saved with shape {shape}")

for split in splits:
    consolidate_split(split)
