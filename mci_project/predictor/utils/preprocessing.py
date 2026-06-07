"""
Preprocessing utilities for NIfTI files.

Each experiment has different preprocessing requirements:
- Dual (Compact3DNet): Center crop to 96x96x96, z-score normalize
- Siamese: Center crop to 128x128x128
- ResNet18: Extract coronal slices, resize to 224x224
"""
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F


def load_nifti(filepath):
    """Load a NIfTI file and return the data as numpy array."""
    img = nib.load(filepath)
    data = img.get_fdata().astype(np.float32)
    return data


def z_score_normalize(volume):
    """Apply z-score normalization."""
    mean = np.mean(volume)
    std = np.std(volume)
    if std > 0:
        volume = (volume - mean) / std
    return volume


def center_crop_3d(volume, target_shape):
    """
    Center crop a 3D volume to target shape.

    Args:
        volume: 3D numpy array
        target_shape: tuple (D, H, W)

    Returns:
        Cropped volume
    """
    d, h, w = volume.shape
    td, th, tw = target_shape

    start_d = max(0, (d - td) // 2)
    start_h = max(0, (h - th) // 2)
    start_w = max(0, (w - tw) // 2)

    cropped = volume[
        start_d:start_d + td,
        start_h:start_h + th,
        start_w:start_w + tw
    ]

    # Pad if necessary (when volume is smaller than target)
    if cropped.shape != target_shape:
        pad_d = target_shape[0] - cropped.shape[0]
        pad_h = target_shape[1] - cropped.shape[1]
        pad_w = target_shape[2] - cropped.shape[2]

        cropped = np.pad(
            cropped,
            ((0, pad_d), (0, pad_h), (0, pad_w)),
            mode='constant',
            constant_values=0
        )

    return cropped


def preprocess_nifti_dual(t0_path, t12_path, device='cpu'):
    """
    Preprocess NIfTI files for Dual (Compact3DNet) model.

    Args:
        t0_path: Path to T0 NIfTI file
        t12_path: Path to T12 NIfTI file
        device: torch device

    Returns:
        input_tensor: (1, 2, 96, 96, 96) tensor
        volumes: dict with original volumes for visualization
    """
    target_shape = (96, 96, 96)

    # Load and preprocess T0
    vol_t0 = load_nifti(t0_path)
    vol_t0 = z_score_normalize(vol_t0)
    vol_t0_cropped = center_crop_3d(vol_t0, target_shape)

    # Load and preprocess T12
    vol_t12 = load_nifti(t12_path)
    vol_t12 = z_score_normalize(vol_t12)
    vol_t12_cropped = center_crop_3d(vol_t12, target_shape)

    # Stack as 2-channel input
    stacked = np.stack([vol_t0_cropped, vol_t12_cropped], axis=0)
    input_tensor = torch.from_numpy(stacked).unsqueeze(0).float().to(device)

    return input_tensor, {
        't0': vol_t0_cropped,
        't12': vol_t12_cropped
    }


def preprocess_nifti_siamese(t0_path, t12_path, device='cpu'):
    """
    Preprocess NIfTI files for Siamese model.

    Args:
        t0_path: Path to T0 NIfTI file
        t12_path: Path to T12 NIfTI file
        device: torch device

    Returns:
        t0_tensor: (1, 1, 128, 128, 128) tensor
        t12_tensor: (1, 1, 128, 128, 128) tensor
        volumes: dict with original volumes for visualization
    """
    target_shape = (128, 128, 128)

    # Load T0
    vol_t0 = load_nifti(t0_path)

    # Isotropic cropping if needed (218 -> 182 on Y)
    if vol_t0.shape == (182, 218, 182):
        vol_t0 = vol_t0[:, 18:-18, :]

    vol_t0_cropped = center_crop_3d(vol_t0, target_shape)

    # Load T12
    vol_t12 = load_nifti(t12_path)

    if vol_t12.shape == (182, 218, 182):
        vol_t12 = vol_t12[:, 18:-18, :]

    vol_t12_cropped = center_crop_3d(vol_t12, target_shape)

    # Convert to tensors with channel dim
    t0_tensor = torch.from_numpy(vol_t0_cropped).unsqueeze(0).unsqueeze(0).float().to(device)
    t12_tensor = torch.from_numpy(vol_t12_cropped).unsqueeze(0).unsqueeze(0).float().to(device)

    return t0_tensor, t12_tensor, {
        't0': vol_t0_cropped,
        't12': vol_t12_cropped
    }


def preprocess_nifti_resnet(t0_path, t1_path, t2_path, device='cpu',
                            max_slices=40, target_size=224):
    """
    Preprocess NIfTI files for ResNet18 model.

    Extracts coronal slices from 3 timepoints.

    Args:
        t0_path: Path to T0 NIfTI file
        t1_path: Path to T1 NIfTI file
        t2_path: Path to T2 NIfTI file
        device: torch device
        max_slices: Number of coronal slices to extract
        target_size: Target size for each slice

    Returns:
        batch: dict with 'coronal' key (1, 3, N, 1, 224, 224)
        slices_data: dict with slice data for visualization
    """

    def process_volume(filepath):
        """Load and extract coronal slices from a volume."""
        vol = load_nifti(filepath)

        # Transpose to get coronal slices (Y axis as slice dimension)
        # Standard: (X, Y, Z) -> (Y, X, Z)
        slices = np.transpose(vol, (1, 0, 2))

        # Center crop slices
        n_slices = slices.shape[0]
        if n_slices > max_slices:
            start = (n_slices - max_slices) // 2
            slices = slices[start:start + max_slices]

        # Convert to tensor and resize
        slices_tensor = torch.from_numpy(slices).unsqueeze(1)  # (N, 1, H, W)

        # Resize maintaining aspect ratio
        N, C, H, W = slices_tensor.shape
        scale = target_size / max(H, W)
        new_h, new_w = int(H * scale), int(W * scale)

        slices_tensor = F.interpolate(
            slices_tensor,
            size=(new_h, new_w),
            mode='bilinear',
            align_corners=False
        )

        # Pad to target size
        pad_h = target_size - new_h
        pad_w = target_size - new_w

        slices_tensor = F.pad(
            slices_tensor,
            (pad_w // 2, pad_w - pad_w // 2,
             pad_h // 2, pad_h - pad_h // 2),
            value=0.0
        )

        return slices_tensor  # (N, 1, 224, 224)

    # Process each timepoint
    t0_slices = process_volume(t0_path)
    t1_slices = process_volume(t1_path)
    t2_slices = process_volume(t2_path)

    # Stack timepoints: (T, N, 1, 224, 224)
    all_slices = torch.stack([t0_slices, t1_slices, t2_slices], dim=0)

    # Add batch dimension: (1, T, N, 1, 224, 224)
    batch_tensor = all_slices.unsqueeze(0).float().to(device)

    batch = {'coronal': batch_tensor}

    # Return middle slice for visualization
    mid_slice = max_slices // 2
    slices_data = {
        't0': t0_slices[mid_slice, 0].numpy(),
        't1': t1_slices[mid_slice, 0].numpy(),
        't2': t2_slices[mid_slice, 0].numpy(),
    }

    return batch, slices_data
