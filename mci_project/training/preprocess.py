import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    import nibabel as nib
except ModuleNotFoundError:
    nib = None


class MRIProcessor:
    """Loading, verification, cropping, normalization, and paired augmentation helpers."""

    def __init__(self, target_shape=(96, 96, 96), normalize=True):
        self.target_shape = tuple(target_shape)
        self.normalize = normalize

    @staticmethod
    def verify_dataset(csv_file, t0_col, t12_col):
        print(f"Verifying {csv_file}...")
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"CRITICAL: Cannot find {csv_file} in current directory.")

        df = pd.read_csv(csv_file)
        missing_files = 0

        for idx, row in df.iterrows():
            t0_path = row[t0_col]
            t12_path = row[t12_col]

            if not os.path.exists(t0_path):
                print(f"Missing T0 file at Row {idx}: {t0_path}")
                missing_files += 1
            if not os.path.exists(t12_path):
                print(f"Missing T12 file at Row {idx}: {t12_path}")
                missing_files += 1

        if missing_files > 0:
            print(f"WARNING: Found {missing_files} missing paths in {csv_file}. Please fix CSV paths before training.")
            return False

        print(f"SUCCESS: All {len(df) * 2} MRI files in {csv_file} exist and are accessible.")
        return True

    @staticmethod
    def verify_three_timepoint_dataset(csv_file, t0_col, t6_col, t12_col):
        print(f"Verifying {csv_file}...")
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"CRITICAL: Cannot find {csv_file} in current directory.")

        df = pd.read_csv(csv_file)
        missing_files = 0

        for idx, row in df.iterrows():
            for label, col in (("T0", t0_col), ("T6", t6_col), ("T12", t12_col)):
                path = row[col]
                if not os.path.exists(path):
                    print(f"Missing {label} file at Row {idx}: {path}")
                    missing_files += 1

        if missing_files > 0:
            print(f"WARNING: Found {missing_files} missing paths in {csv_file}. Please fix CSV paths before training.")
            return False

        print(f"SUCCESS: All {len(df) * 3} MRI files in {csv_file} exist and are accessible.")
        return True

    @staticmethod
    def load_nifti(filepath, dtype=np.float32):
        if nib is None:
            raise ModuleNotFoundError("nibabel is required to load NIfTI MRI files. Install it with: pip install nibabel")
        return nib.load(filepath).get_fdata().astype(dtype)

    @staticmethod
    def z_score(volume):
        std = np.std(volume)
        if std > 0:
            return (volume - np.mean(volume)) / std
        return volume

    @staticmethod
    def crop_center(data, target_shape):
        x, y, z = data.shape
        tx, ty, tz = target_shape
        start_x = max(0, (x - tx) // 2)
        start_y = max(0, (y - ty) // 2)
        start_z = max(0, (z - tz) // 2)
        return data[start_x:start_x + tx, start_y:start_y + ty, start_z:start_z + tz]

    @staticmethod
    def pad_or_crop_center(data, target_shape):
        pads = []
        for size, target in zip(data.shape, target_shape):
            total_pad = max(0, target - size)
            before = total_pad // 2
            after = total_pad - before
            pads.append((before, after))
        if any(before or after for before, after in pads):
            data = np.pad(data, pads, mode="constant", constant_values=0)
        return MRIProcessor.crop_center(data, target_shape)

    def load_compact_pair(self, t0_path, t12_path):
        img_t0 = self.load_nifti(t0_path)
        img_t12 = self.load_nifti(t12_path)

        if self.normalize:
            img_t0 = self.z_score(img_t0)
            img_t12 = self.z_score(img_t12)

        volume = np.stack(
            [
                self.crop_center(img_t0, self.target_shape),
                self.crop_center(img_t12, self.target_shape),
            ],
            axis=0,
        )
        return volume

    def load_single_volume(self, filepath):
        volume = self.load_nifti(filepath)
        if self.normalize:
            volume = self.z_score(volume)
        volume = self.pad_or_crop_center(volume, self.target_shape)
        return np.expand_dims(volume, axis=0)

    @staticmethod
    def process_siamese_volume(filepath, target_shape=(128, 128, 128)):
        if nib is None:
            raise ModuleNotFoundError("nibabel is required to load NIfTI MRI files. Install it with: pip install nibabel")
        img = nib.load(filepath)
        vol = img.get_fdata()

        if vol.shape == (182, 218, 182):
            vol = vol[:, 18:-18, :]

        if target_shape == (128, 128, 128) and vol.shape[0] >= 182:
            start = 27
            end = start + 128
            vol = vol[start:end, start:end, start:end]
        elif all(size >= target for size, target in zip(vol.shape, target_shape)):
            vol = MRIProcessor.crop_center(vol, target_shape)
        else:
            vol = MRIProcessor.pad_or_crop_center(vol, target_shape)

        return np.expand_dims(vol, axis=0)

    @staticmethod
    def augment_3d_pair(vol_t0, vol_t12):
        if random.random() > 0.5:
            vol_t0 = np.flip(vol_t0, axis=1).copy()
            vol_t12 = np.flip(vol_t12, axis=1).copy()

        if random.random() > 0.5:
            vol_t0 = np.flip(vol_t0, axis=2).copy()
            vol_t12 = np.flip(vol_t12, axis=2).copy()

        if random.random() > 0.5:
            noise_t0 = np.random.normal(0, 0.02, vol_t0.shape)
            noise_t12 = np.random.normal(0, 0.02, vol_t12.shape)
            vol_t0 = vol_t0 + noise_t0
            vol_t12 = vol_t12 + noise_t12

        return vol_t0, vol_t12

    @staticmethod
    def augment_3d_triplet(vol_t0, vol_t6, vol_t12):
        if random.random() > 0.5:
            vol_t0 = np.flip(vol_t0, axis=1).copy()
            vol_t6 = np.flip(vol_t6, axis=1).copy()
            vol_t12 = np.flip(vol_t12, axis=1).copy()

        if random.random() > 0.5:
            vol_t0 = np.flip(vol_t0, axis=2).copy()
            vol_t6 = np.flip(vol_t6, axis=2).copy()
            vol_t12 = np.flip(vol_t12, axis=2).copy()

        if random.random() > 0.5:
            vol_t0 = vol_t0 + np.random.normal(0, 0.02, vol_t0.shape)
            vol_t6 = vol_t6 + np.random.normal(0, 0.02, vol_t6.shape)
            vol_t12 = vol_t12 + np.random.normal(0, 0.02, vol_t12.shape)

        return vol_t0, vol_t6, vol_t12


class ADNIDataset(Dataset):
    """Dataset for the compact two-channel CNN."""

    def __init__(self, df, phase, target_shape=(96, 96, 96), strict=False):
        self.df = df.reset_index(drop=True)
        self.phase = phase
        self.processor = MRIProcessor(target_shape=target_shape)
        self.strict = strict

    def __len__(self):
        return len(self.df)

    def _paths_and_label(self, row):
        if self.phase == "phase1":
            return row["T0_PATH"], row["T2_PATH"], 1.0 if str(row["LABEL"]).strip().upper() == "AD" else 0.0
        if self.phase == "phase2":
            return row["path_t0"], row["path_t12"], 1.0 if str(row["label"]).strip().lower() == "pmci" else 0.0
        raise ValueError("phase must be 'phase1' or 'phase2'")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p_t0, p_t12, label = self._paths_and_label(row)

        try:
            volume = self.processor.load_compact_pair(p_t0, p_t12)
            return torch.from_numpy(volume).float(), torch.tensor(label, dtype=torch.float32)
        except Exception:
            if self.strict:
                raise
            return torch.zeros((2, *self.processor.target_shape)), torch.tensor(0.0)


class LongitudinalMRIDataset(Dataset):
    """Dataset for the Siamese longitudinal CNN."""

    def __init__(self, df, path_col_t0, path_col_t12, label_col, class_mapping, is_train=False):
        self.df = df.reset_index(drop=True)
        self.path_t0 = path_col_t0
        self.path_t12 = path_col_t12
        self.label_col = label_col
        self.class_mapping = class_mapping
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        vol_t0 = MRIProcessor.process_siamese_volume(row[self.path_t0])
        vol_t12 = MRIProcessor.process_siamese_volume(row[self.path_t12])

        if self.is_train:
            vol_t0, vol_t12 = MRIProcessor.augment_3d_pair(vol_t0, vol_t12)

        label_str = str(row[self.label_col]).strip().upper()
        label = self.class_mapping.get(label_str, -1)

        return (
            torch.tensor(vol_t0, dtype=torch.float32),
            torch.tensor(vol_t12, dtype=torch.float32),
            torch.tensor(label, dtype=torch.float32),
        )


class TriTemporalMRIDataset(Dataset):
    """Dataset for T0/T6/T12 longitudinal sMCI-vs-pMCI classification."""

    def __init__(
        self,
        df,
        path_col_t0,
        path_col_t6,
        path_col_t12,
        label_col,
        class_mapping,
        target_shape=(128, 128, 128),
        is_train=False,
        normalize=True,
        strict=True,
    ):
        self.df = df.reset_index(drop=True)
        self.path_t0 = path_col_t0
        self.path_t6 = path_col_t6
        self.path_t12 = path_col_t12
        self.label_col = label_col
        self.class_mapping = class_mapping
        self.is_train = is_train
        self.processor = MRIProcessor(target_shape=target_shape, normalize=normalize)
        self.strict = strict

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        try:
            vol_t0 = self.processor.load_single_volume(row[self.path_t0])
            vol_t6 = self.processor.load_single_volume(row[self.path_t6])
            vol_t12 = self.processor.load_single_volume(row[self.path_t12])

            if self.is_train:
                vol_t0, vol_t6, vol_t12 = MRIProcessor.augment_3d_triplet(vol_t0, vol_t6, vol_t12)

            label_str = str(row[self.label_col]).strip().upper()
            label = self.class_mapping.get(label_str, -1)

            return (
                torch.tensor(vol_t0, dtype=torch.float32),
                torch.tensor(vol_t6, dtype=torch.float32),
                torch.tensor(vol_t12, dtype=torch.float32),
                torch.tensor(label, dtype=torch.float32),
            )
        except Exception:
            if self.strict:
                raise
            empty = torch.zeros((1, *self.processor.target_shape), dtype=torch.float32)
            return empty, empty.clone(), empty.clone(), torch.tensor(0.0, dtype=torch.float32)
