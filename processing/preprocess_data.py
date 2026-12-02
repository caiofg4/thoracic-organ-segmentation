import pydicom
from pathlib import Path
import numpy as np
from skimage.draw import polygon
import time

ROI_ORDER = [
    "Lung_L",
    "Lung_R",
    "Heart",
    "Esophagus",
    "SpinalCord"
]

def find_ct_and_rtstruct(patient_path):

    patient_path = Path(patient_path)

    ct_path = None
    rtstruct_path = None

    for folder in patient_path.rglob("*"):

        if not folder.is_dir():
            continue

        files = [
            f for f in folder.iterdir()
            if f.is_file()
        ]

        if len(files) == 0:
            continue

        try:
            ds = pydicom.dcmread(
                files[0],
                stop_before_pixels=True
            )
        except:
            continue

        if ds.Modality == "CT":
            ct_path = folder

        elif ds.Modality == "RTSTRUCT":
            rtstruct_path = files[0]

    return ct_path, rtstruct_path

def load_ct_volume(ct_path, low=-1000, high=600):
    slices = []

    for filename in Path(ct_path).iterdir():
        ds = pydicom.dcmread(filename)

        if ds.Modality == "CT":
            slices.append(ds)

    slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))

    ct_volume = []

    for ds in slices:
        image = ds.pixel_array.astype(np.float32)
        image = (
            image * float(ds.RescaleSlope)
            + float(ds.RescaleIntercept)
        )
        ct_volume.append(image)

    ct_volume = np.stack(ct_volume)
    ct_volume = np.clip(ct_volume, low, high)
    ct_volume = ((ct_volume - low) / (high - low)).astype(np.float32)

    return ct_volume, slices

def read_structure(structure):

    roi_names = {
        roi.ROINumber: roi.ROIName
        for roi in structure.StructureSetROISequence
    }

    contours = []

    for roi_contour in structure.ROIContourSequence:

        contour = {}

        contour["number"] = roi_contour.ReferencedROINumber
        contour["name"] = roi_names[
            roi_contour.ReferencedROINumber
        ]

        contour["contours"] = [
            s.ContourData
            for s in roi_contour.ContourSequence
        ]

        contours.append(contour)

    return contours

def get_labels(contours, shape, slices, roi_order):

    z_positions = [
        np.around(s.ImagePositionPatient[2], 1)
        for s in slices
    ]

    pos_r = slices[0].ImagePositionPatient[1]
    spacing_r = slices[0].PixelSpacing[0]

    pos_c = slices[0].ImagePositionPatient[0]
    spacing_c = slices[0].PixelSpacing[1]

    label_map = np.zeros(shape, dtype=np.uint8)

    for con in contours:

        if con["name"] not in roi_order:
            continue

        class_num = roi_order.index(con["name"]) + 1

        for contour_data in con["contours"]:

            nodes = np.array(
                contour_data
            ).reshape((-1, 3))

            contour_z = np.around(nodes[0, 2], 1)

            if contour_z not in z_positions:
                nearest_index = np.argmin(
                    np.abs(np.array(z_positions) - contour_z)
                )

                print(
                    f"Organ: {con['name']}, "
                    f"Contour z: {contour_z}, "
                    f"Nearest CT z: {z_positions[nearest_index]}, "
                    f"CT range: {min(z_positions)} to {max(z_positions)}",
                    flush=True
                )
                print(
                    "CT slice spacings:",
                    np.unique(np.round(np.diff(z_positions), 2)),
                    flush=True
                )

                print(
                    "Nearby CT slices:",
                    [z for z in z_positions if abs(z - contour_z) <= 15],
                    flush=True
                )

            z_index = z_positions.index(contour_z)

            rows = (
                nodes[:, 1] - pos_r
            ) / spacing_r

            cols = (
                nodes[:, 0] - pos_c
            ) / spacing_c

            rr, cc = polygon(
                rows,
                cols,
                shape=shape[1:]
            )

            label_map[
                z_index,
                rr,
                cc
            ] = class_num

    return label_map

def resample_volume(volume, slices, order):
    """Resample only along z to 1 mm spacing."""
    z_positions = np.array([
        float(ds.ImagePositionPatient[2]) for ds in slices
    ])

    new_z = np.arange(z_positions[0], z_positions[-1] + 1e-6, 1.0)

    if order == 1:
        from scipy.interpolate import interp1d

        interpolator = interp1d(
            z_positions,
            volume,
            axis=0,
            kind="linear"
        )
        return interpolator(new_z).astype(volume.dtype)

    elif order == 0:
        indices = np.abs(
            z_positions[:, None] - new_z[None, :]
        ).argmin(axis=0)

        return volume[indices]

    else:
        raise ValueError("Only order=0 or order=1 supported")

def load_patient(patient_path, roi_order):
    ct_path, rtstruct_path = find_ct_and_rtstruct(patient_path)

    ct_volume, slices = load_ct_volume(ct_path, low=-1000, high=600)

    rtstruct = pydicom.dcmread(rtstruct_path)
    contours = read_structure(rtstruct)

    mask_volume = get_labels(contours, ct_volume.shape, slices, roi_order)

    ct_volume = resample_volume(ct_volume, slices, order=1)
    mask_volume = resample_volume(mask_volume, slices, order=0)

    return ct_volume, mask_volume

data_root = Path(
    "/Users/caiogould/CS230project/data/LCTSC_v2_20190508/lctsc"
)

output_dir = Path("processed_data")
output_dir.mkdir(parents=True, exist_ok=True)

def patient_number(patient_path):
    return int(patient_path.name[-2:])

# Training data:
# first 10 training patients from each institution.
train_patient_paths = sorted(
    [
        p for p in data_root.iterdir()
        if p.is_dir()
        and "Train" in p.name
        and patient_number(p) <= 10
    ],
    key=lambda p: p.name
)

# Validation data:
# last 2 training patients from each institution.
validation_patient_paths = sorted(
    [
        p for p in data_root.iterdir()
        if p.is_dir()
        and "Train" in p.name
        and patient_number(p) > 10
    ],
    key=lambda p: p.name
)

# Test data: all 24 test patients.
test_patient_paths = sorted(
    [
        p for p in data_root.iterdir()
        if p.is_dir()
        and "Test" in p.name
    ],
    key=lambda p: p.name
)

def save_preprocessed_patients(patient_paths, split_name):
    """
    Save each patient as one 3D CT volume and one 3D mask.
    Shapes: (num_slices, height, width)
    """
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    for patient_path in patient_paths:
        image_path = split_dir / f"{patient_path.name}_images.npy"
        mask_path = split_dir / f"{patient_path.name}_masks.npy"
        if image_path.exists() and mask_path.exists():
            print(f"Skipping {patient_path.name}", flush=True)
            continue

        start = time.time()

        ct_volume, mask_volume = load_patient(
            patient_path,
            ROI_ORDER
        )

        np.save(
            split_dir / f"{patient_path.name}_images.npy",
            ct_volume
        )

        np.save(
            split_dir / f"{patient_path.name}_masks.npy",
            mask_volume
        )

        print(
            f"Preprocessed patient {patient_path.name} "
            f"in {time.time() - start:.1f} s",
            flush=True
        )

#save_preprocessed_patients(train_patient_paths, "train")
#save_preprocessed_patients(validation_patient_paths, "validation")
save_preprocessed_patients(test_patient_paths, "test")
