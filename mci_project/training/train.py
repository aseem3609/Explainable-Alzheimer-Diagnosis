import os
import random
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import Compact3DNet, ModelFactory, Siamese3DCNN, TriTemporalModelConfig, TriTemporalProgressionNet
from plot import GradCAMVisualizer, TrainingPlotter
from preprocess import ADNIDataset, LongitudinalMRIDataset, MRIProcessor, TriTemporalMRIDataset


@dataclass
class TrainingConfig:
    seed: int = 42
    device: torch.device = field(default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_dir: str = "./checkpoints"
    plot_dir: str = "./plots"
    show_plots: bool = True

    phase1_csv: str = "dataset_ad_cn.csv"
    phase2_csv: str = "dataset_smci_pmci.csv"
    siamese_verify_mci_csv: str = "label_pmci_smci.csv"
    heldout_csv: str = "held_out_test_set.csv"

    compact_input_shape: tuple = (96, 96, 96)
    compact_p1_batch: int = 4
    compact_p1_lr: float = 1e-4
    compact_p1_epochs: int = 30
    compact_p2_batch: int = 4
    compact_p2_lr: float = 1e-5
    compact_p2_epochs: int = 50
    compact_p2_folds: int = 3
    compact_pretrained_path: str = "./checkpoints/pretrained_adcn.pth"
    compact_fold_template: str = "./checkpoints/mci_fold{fold}.pth"
    compact_best_folds: tuple = (1, 2, 3)

    siamese_batch: int = 4
    siamese_p1_lr: float = 1e-4
    siamese_p1_epochs: int = 50
    siamese_p1_weight_decay: float = 1e-3
    siamese_p1_patience: int = 15
    siamese_dropout: float = 0.5
    siamese_accumulation_steps: int = 4
    siamese_phase1_checkpoint: str = "phase1_adcn_pretrained.pth"

    siamese_p2_folds: int = 3
    siamese_p2_epochs: int = 50
    siamese_p2_head_lr: float = 1e-4
    siamese_p2_unfreeze_lr: float = 1e-5
    siamese_p2_weight_decay: float = 1e-2
    siamese_p2_patience: int = 20
    siamese_unfreeze_epoch: int = 10
    siamese_phase2_template: str = "phase2_fold{fold}.pth"
    siamese_best_folds: tuple = (1, 2, 3)
    siamese_eval_model_paths: tuple = ()
    save_heldout_split: bool = True

    tri_temporal_csv: str = "dataset_smci_pmci.csv"
    tri_t0_col: str = "path_t0"
    tri_t6_col: str = "path_t6"
    tri_t12_col: str = "path_t12"
    tri_label_col: str = "label"
    tri_target_shape: tuple = (128, 128, 128)
    tri_batch: int = 2
    tri_epochs: int = 60
    tri_folds: int = 3
    tri_lr: float = 1e-4
    tri_weight_decay: float = 1e-3
    tri_patience: int = 18
    tri_accumulation_steps: int = 4
    tri_checkpoint_template: str = "./checkpoints/tri_temporal_fold{fold}.pth"
    tri_best_folds: tuple = (1, 2, 3)
    tri_base_channels: int = 16
    tri_embedding_dim: int = 256
    tri_dropout: float = 0.35
    tri_group_norm_groups: int = 8


class Trainer:
    """Whole training, evaluation, and Grad-CAM pipeline with model-name switching."""

    def __init__(self, config=None):
        self.config = config or TrainingConfig()
        self.device = self.config.device
        self.plotter = TrainingPlotter(show=self.config.show_plots)
        self._setup()

    def _setup(self):
        warnings.filterwarnings("ignore")
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.plot_dir, exist_ok=True)
        print(f"Using device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    def run(self, model_name="siamese", phase="all", verify=False, gradcam=False):
        name = str(model_name).strip().lower()
        phase = str(phase).strip().lower()
        results = {}

        if name not in ModelFactory.names:
            raise ValueError(f"Unknown model '{model_name}'. Choose one of: {', '.join(ModelFactory.names)}")

        if verify and name == "siamese":
            self.verify_siamese_datasets()
        if verify and name in ("tri_temporal", "tri_temporal_progression"):
            self.verify_tri_temporal_dataset()

        if phase in ("all", "train", "phase1"):
            if name == "compact":
                results["phase1"] = self.train_compact_phase1()
            elif name in ("tri_temporal", "tri_temporal_progression"):
                if phase == "phase1":
                    print("Tri-temporal model is designed for sMCI vs pMCI and has no AD/CN phase1 pretraining step.")
            else:
                results["phase1"] = self.train_siamese_phase1()

        if phase in ("all", "train", "phase2"):
            if name == "compact":
                results["phase2"] = self.train_compact_phase2()
            elif name in ("tri_temporal", "tri_temporal_progression"):
                results["phase2"] = self.train_tri_temporal_phase2()
            else:
                results["phase2"] = self.train_siamese_phase2()

        if gradcam or phase in ("gradcam", "eval", "evaluate", "test"):
            results["gradcam"] = self.run_gradcam_report(name)

        return results

    def verify_siamese_datasets(self):
        adcn_ok = MRIProcessor.verify_dataset(self.config.phase1_csv, "T0_PATH", "T2_PATH")

        mci_csv = self.config.siamese_verify_mci_csv
        if not os.path.exists(mci_csv) and os.path.exists(self.config.phase2_csv):
            print(f"{mci_csv} not found; verifying {self.config.phase2_csv} instead.")
            mci_csv = self.config.phase2_csv

        mci_ok = MRIProcessor.verify_dataset(mci_csv, "path_t0", "path_t12")
        if not (adcn_ok and mci_ok):
            raise SystemExit("Data verification failed. Halting execution to prevent training crashes.")
        return True

    def verify_tri_temporal_dataset(self):
        ok = MRIProcessor.verify_three_timepoint_dataset(
            self.config.tri_temporal_csv,
            self.config.tri_t0_col,
            self.config.tri_t6_col,
            self.config.tri_t12_col,
        )
        if not ok:
            raise SystemExit("Tri-temporal data verification failed. Halting execution.")
        return True

    def _create_tri_temporal_model(self):
        config = TriTemporalModelConfig(
            base_channels=self.config.tri_base_channels,
            embedding_dim=self.config.tri_embedding_dim,
            dropout=self.config.tri_dropout,
            group_norm_groups=self.config.tri_group_norm_groups,
        )
        return TriTemporalProgressionNet(config)

    @staticmethod
    def calculate_metrics(y_true, y_pred_probs, threshold=0.5):
        y_true = np.array(y_true)
        y_pred_probs = np.array(y_pred_probs)
        y_pred_binary = (y_pred_probs > threshold).astype(int)

        try:
            auc_value = roc_auc_score(y_true, y_pred_probs)
        except ValueError:
            auc_value = 0.5

        return {
            "loss": 0.0,
            "auc": auc_value,
            "acc": accuracy_score(y_true, y_pred_binary),
            "f1": f1_score(y_true, y_pred_binary, zero_division=0),
            "prec": precision_score(y_true, y_pred_binary, zero_division=0),
            "rec": recall_score(y_true, y_pred_binary, zero_division=0),
        }

    def _run_compact_epoch(self, model, loader, criterion, optimizer=None, is_train=True):
        model.train() if is_train else model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []
        context = torch.enable_grad() if is_train else torch.no_grad()

        if is_train and optimizer is None:
            raise ValueError("optimizer is required for training")

        with context:
            for inputs, labels in tqdm(loader, desc="Train" if is_train else "Val", leave=False):
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                if is_train:
                    optimizer.zero_grad()

                outputs = model(inputs).squeeze(1)
                loss = criterion(outputs, labels)

                if is_train:
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item()
                all_preds.extend(torch.sigmoid(outputs).detach().cpu().numpy())
                all_labels.extend(labels.detach().cpu().numpy())

        metrics = self.calculate_metrics(all_labels, all_preds)
        metrics["loss"] = total_loss / max(1, len(loader))
        return metrics

    def _run_siamese_epoch(self, model, loader, criterion, optimizer=None, is_train=True, accumulation_steps=1):
        model.train() if is_train else model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []
        context = torch.enable_grad() if is_train else torch.no_grad()

        if is_train and optimizer is None:
            raise ValueError("optimizer is required for training")
        if is_train:
            optimizer.zero_grad()

        with context:
            for i, (t0, t12, labels) in enumerate(loader):
                t0 = t0.to(self.device)
                t12 = t12.to(self.device)
                labels = labels.to(self.device)

                logits = model(t0, t12)
                loss = criterion(logits, labels)

                if is_train:
                    scaled_loss = loss / accumulation_steps
                    scaled_loss.backward()
                    if (i + 1) % accumulation_steps == 0 or (i + 1) == len(loader):
                        optimizer.step()
                        optimizer.zero_grad()

                total_loss += loss.item()
                all_preds.extend(torch.sigmoid(logits).detach().cpu().numpy())
                all_labels.extend(labels.detach().cpu().numpy())

        metrics = self.calculate_metrics(all_labels, all_preds)
        metrics["loss"] = total_loss / max(1, len(loader))
        return metrics

    def _run_tri_temporal_epoch(self, model, loader, criterion, optimizer=None, is_train=True, accumulation_steps=1):
        model.train() if is_train else model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []
        context = torch.enable_grad() if is_train else torch.no_grad()

        if is_train and optimizer is None:
            raise ValueError("optimizer is required for training")
        if is_train:
            optimizer.zero_grad()

        with context:
            for i, (t0, t6, t12, labels) in enumerate(loader):
                t0 = t0.to(self.device)
                t6 = t6.to(self.device)
                t12 = t12.to(self.device)
                labels = labels.to(self.device)

                logits = model(t0, t6, t12)
                loss = criterion(logits, labels)

                if is_train:
                    scaled_loss = loss / accumulation_steps
                    scaled_loss.backward()
                    if (i + 1) % accumulation_steps == 0 or (i + 1) == len(loader):
                        optimizer.step()
                        optimizer.zero_grad()

                total_loss += loss.item()
                all_preds.extend(torch.sigmoid(logits).detach().cpu().numpy())
                all_labels.extend(labels.detach().cpu().numpy())

        metrics = self.calculate_metrics(all_labels, all_preds)
        metrics["loss"] = total_loss / max(1, len(loader))
        return metrics

    def train_compact_phase1(self):
        print("\n=== PHASE 1: Pretraining Compact3DNet (AD vs CN) ===")
        if not os.path.exists(self.config.phase1_csv):
            print(f"Skipping Phase 1; CSV not found: {self.config.phase1_csv}")
            return None

        df_p1 = pd.read_csv(self.config.phase1_csv)
        train_df, val_df = train_test_split(
            df_p1,
            test_size=0.2,
            stratify=df_p1["LABEL"],
            random_state=self.config.seed,
        )

        train_loader = DataLoader(
            ADNIDataset(train_df, "phase1", target_shape=self.config.compact_input_shape),
            batch_size=self.config.compact_p1_batch,
            shuffle=True,
        )
        val_loader = DataLoader(
            ADNIDataset(val_df, "phase1", target_shape=self.config.compact_input_shape),
            batch_size=self.config.compact_p1_batch,
            shuffle=False,
        )

        model = Compact3DNet().to(self.device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=self.config.compact_p1_lr)
        history = {"train_loss": [], "train_auc": [], "val_loss": [], "val_auc": []}
        best_auc = 0.0

        for epoch in range(self.config.compact_p1_epochs):
            train_metrics = self._run_compact_epoch(model, train_loader, criterion, optimizer, is_train=True)
            val_metrics = self._run_compact_epoch(model, val_loader, criterion, is_train=False)

            history["train_loss"].append(train_metrics["loss"])
            history["train_auc"].append(train_metrics["auc"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_auc"].append(val_metrics["auc"])

            print(
                f"Ep {epoch + 1:02d} | "
                f"T_Loss: {train_metrics['loss']:.3f} T_AUC: {train_metrics['auc']:.3f} | "
                f"V_Loss: {val_metrics['loss']:.3f} V_AUC: {val_metrics['auc']:.3f} "
                f"Acc: {val_metrics['acc']:.2f} F1: {val_metrics['f1']:.2f}"
            )

            if val_metrics["auc"] > best_auc:
                best_auc = val_metrics["auc"]
                torch.save(model.state_dict(), self.config.compact_pretrained_path)

        self.plotter.plot_history(
            history,
            "Phase 1: AD vs CN",
            os.path.join(self.config.plot_dir, "phase1_curves.png"),
        )
        return {"best_auc": best_auc, "history": history, "checkpoint": self.config.compact_pretrained_path}

    def train_compact_phase2(self):
        print("\n=== PHASE 2: Fine-Tuning Compact3DNet (sMCI vs pMCI) ===")
        if not os.path.exists(self.config.phase2_csv):
            print(f"Skipping Phase 2; CSV not found: {self.config.phase2_csv}")
            return None

        df_p2 = pd.read_csv(self.config.phase2_csv)
        skf = StratifiedKFold(n_splits=self.config.compact_p2_folds, shuffle=True, random_state=self.config.seed)
        fold_results = []
        fold_histories = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(df_p2, df_p2["label"]), start=1):
            print(f"\n--- FOLD {fold}/{self.config.compact_p2_folds} ---")
            train_loader = DataLoader(
                ADNIDataset(df_p2.iloc[train_idx], "phase2", target_shape=self.config.compact_input_shape),
                batch_size=self.config.compact_p2_batch,
                shuffle=True,
            )
            val_loader = DataLoader(
                ADNIDataset(df_p2.iloc[val_idx], "phase2", target_shape=self.config.compact_input_shape),
                batch_size=self.config.compact_p2_batch,
                shuffle=False,
            )

            model = Compact3DNet().to(self.device)
            if os.path.exists(self.config.compact_pretrained_path):
                model.load_state_dict(torch.load(self.config.compact_pretrained_path, map_location=self.device))

            criterion = nn.BCEWithLogitsLoss()
            optimizer = optim.Adam(model.parameters(), lr=self.config.compact_p2_lr)
            history = {"train_loss": [], "train_auc": [], "val_loss": [], "val_auc": []}
            best_fold_auc = 0.0

            for epoch in range(self.config.compact_p2_epochs):
                train_metrics = self._run_compact_epoch(model, train_loader, criterion, optimizer, is_train=True)
                val_metrics = self._run_compact_epoch(model, val_loader, criterion, is_train=False)

                history["train_loss"].append(train_metrics["loss"])
                history["train_auc"].append(train_metrics["auc"])
                history["val_loss"].append(val_metrics["loss"])
                history["val_auc"].append(val_metrics["auc"])

                if val_metrics["auc"] > best_fold_auc:
                    best_fold_auc = val_metrics["auc"]
                    torch.save(model.state_dict(), self.config.compact_fold_template.format(fold=fold))

                if (epoch + 1) % 5 == 0:
                    print(
                        f"Ep {epoch + 1:02d} | "
                        f"V_Loss: {val_metrics['loss']:.3f} "
                        f"V_AUC: {val_metrics['auc']:.3f} "
                        f"V_F1: {val_metrics['f1']:.2f}"
                    )

            self.plotter.plot_history(
                history,
                f"Phase 2 Fold {fold}",
                os.path.join(self.config.plot_dir, f"phase2_fold{fold}.png"),
            )
            fold_results.append(best_fold_auc)
            fold_histories.append(history)

        print(f"\nFinal Avg AUC: {np.mean(fold_results):.4f}")
        return {"fold_aucs": fold_results, "histories": fold_histories}

    def train_siamese_phase1(self):
        print("\n--- Initializing Phase 1: Pretraining Siamese3DCNN on AD vs CN ---")
        if not os.path.exists(self.config.phase1_csv):
            print(f"Skipping Phase 1; CSV not found: {self.config.phase1_csv}")
            return None

        adcn_df = pd.read_csv(self.config.phase1_csv)
        train_df, val_df = train_test_split(
            adcn_df,
            test_size=0.2,
            stratify=adcn_df["LABEL"],
            random_state=self.config.seed,
        )

        mapping_phase1 = {"CN": 0, "AD": 1}
        train_loader = DataLoader(
            LongitudinalMRIDataset(train_df, "T0_PATH", "T2_PATH", "LABEL", mapping_phase1, is_train=True),
            batch_size=self.config.siamese_batch,
            shuffle=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            LongitudinalMRIDataset(val_df, "T0_PATH", "T2_PATH", "LABEL", mapping_phase1, is_train=False),
            batch_size=self.config.siamese_batch,
            shuffle=False,
        )

        model = Siamese3DCNN(dropout_rate=self.config.siamese_dropout).to(self.device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.config.siamese_p1_lr,
            weight_decay=self.config.siamese_p1_weight_decay,
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10)

        best_val_auc = 0.0
        patience_counter = 0
        history = {"train_loss": [], "val_loss": [], "train_auc": [], "val_auc": []}

        for epoch in range(self.config.siamese_p1_epochs):
            train_metrics = self._run_siamese_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                is_train=True,
                accumulation_steps=self.config.siamese_accumulation_steps,
            )
            val_metrics = self._run_siamese_epoch(model, val_loader, criterion, is_train=False)

            history["train_loss"].append(train_metrics["loss"])
            history["val_loss"].append(val_metrics["loss"])
            history["train_auc"].append(train_metrics["auc"])
            history["val_auc"].append(val_metrics["auc"])
            scheduler.step(val_metrics["auc"])

            print(
                f"Epoch {epoch + 1:02d} | "
                f"T-Loss: {train_metrics['loss']:.4f} | "
                f"V-Loss: {val_metrics['loss']:.4f} | "
                f"T-AUC: {train_metrics['auc']:.4f} | "
                f"V-AUC: {val_metrics['auc']:.4f}"
            )

            if val_metrics["auc"] > best_val_auc:
                best_val_auc = val_metrics["auc"]
                torch.save(model.state_dict(), self.config.siamese_phase1_checkpoint)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.config.siamese_p1_patience:
                    print("Phase 1 Early stopping triggered.")
                    break

        print(f"Phase 1 Complete. Best Val AUC: {best_val_auc:.4f}")
        self.plotter.plot_history(
            history,
            "Siamese Phase 1: AD vs CN",
            os.path.join(self.config.plot_dir, "siamese_phase1_curves.png"),
        )
        return {"best_auc": best_val_auc, "history": history, "checkpoint": self.config.siamese_phase1_checkpoint}

    def train_siamese_phase2(self):
        print("\n--- Initializing Phase 2: Fine-Tuning Siamese3DCNN on sMCI vs pMCI ---")
        if not os.path.exists(self.config.phase2_csv):
            print(f"Skipping Phase 2; CSV not found: {self.config.phase2_csv}")
            return None

        mci_df = pd.read_csv(self.config.phase2_csv)
        mapping_phase2 = {"SMCI": 0, "PMCI": 1}
        train_val_df, test_df = train_test_split(
            mci_df,
            test_size=0.2,
            stratify=mci_df["label"],
            random_state=self.config.seed,
        )
        print(f"Training Pool: {len(train_val_df)} | Held-out Test: {len(test_df)}")

        if self.config.save_heldout_split:
            test_df.to_csv(self.config.heldout_csv, index=False)
            print(f"Held-out split saved to {self.config.heldout_csv}")

        skf = StratifiedKFold(n_splits=self.config.siamese_p2_folds, shuffle=True, random_state=self.config.seed)
        fold_aucs = []
        all_fold_histories = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(train_val_df, train_val_df["label"]), start=1):
            print(f"\n--- Starting Fold {fold}/{self.config.siamese_p2_folds} ---")
            train_sub_df = train_val_df.iloc[train_idx]
            val_sub_df = train_val_df.iloc[val_idx]

            train_loader = DataLoader(
                LongitudinalMRIDataset(train_sub_df, "path_t0", "path_t12", "label", mapping_phase2, is_train=True),
                batch_size=self.config.siamese_batch,
                shuffle=True,
                drop_last=True,
            )
            val_loader = DataLoader(
                LongitudinalMRIDataset(val_sub_df, "path_t0", "path_t12", "label", mapping_phase2, is_train=False),
                batch_size=self.config.siamese_batch,
                shuffle=False,
            )

            model = Siamese3DCNN(dropout_rate=self.config.siamese_dropout).to(self.device)
            if os.path.exists(self.config.siamese_phase1_checkpoint):
                model.load_state_dict(torch.load(self.config.siamese_phase1_checkpoint, map_location=self.device))
            else:
                print(f"Warning: {self.config.siamese_phase1_checkpoint} not found. Training fold {fold} from scratch.")

            for param in model.encoder.parameters():
                param.requires_grad = False

            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=self.config.siamese_p2_head_lr,
                weight_decay=self.config.siamese_p2_weight_decay,
            )
            criterion = nn.BCEWithLogitsLoss()
            best_fold_auc = 0.0
            patience = 0
            fold_history = {"train_loss": [], "val_loss": [], "train_auc": [], "val_auc": []}

            for epoch in range(self.config.siamese_p2_epochs):
                if epoch == self.config.siamese_unfreeze_epoch:
                    print("Epoch 10: Unfreezing encoder for deep fine-tuning...")
                    for param in model.encoder.parameters():
                        param.requires_grad = True
                    optimizer = optim.Adam(
                        model.parameters(),
                        lr=self.config.siamese_p2_unfreeze_lr,
                        weight_decay=self.config.siamese_p2_weight_decay,
                    )

                train_metrics = self._run_siamese_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    is_train=True,
                    accumulation_steps=self.config.siamese_accumulation_steps,
                )
                val_metrics = self._run_siamese_epoch(model, val_loader, criterion, is_train=False)

                fold_history["train_loss"].append(train_metrics["loss"])
                fold_history["val_loss"].append(val_metrics["loss"])
                fold_history["train_auc"].append(train_metrics["auc"])
                fold_history["val_auc"].append(val_metrics["auc"])

                if val_metrics["auc"] > best_fold_auc:
                    best_fold_auc = val_metrics["auc"]
                    torch.save(model.state_dict(), self.config.siamese_phase2_template.format(fold=fold))
                    patience = 0
                else:
                    patience += 1
                    if patience >= self.config.siamese_p2_patience:
                        break

            print(f"Fold {fold} Best Val AUC: {best_fold_auc:.4f}")
            fold_aucs.append(best_fold_auc)
            all_fold_histories.append(fold_history)

        print(f"\nPhase 2 Complete. 5-Fold Mean AUC: {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs):.4f}")

        if all_fold_histories:
            best_fold_idx = int(np.argmax(fold_aucs))
            self.plotter.plot_history(
                all_fold_histories[best_fold_idx],
                f"Siamese Phase 2 (Best Fold {best_fold_idx + 1})",
                os.path.join(self.config.plot_dir, "siamese_phase2_best_fold_curves.png"),
            )

        return {"fold_aucs": fold_aucs, "histories": all_fold_histories, "heldout": self.config.heldout_csv}

    def train_tri_temporal_phase2(self):
        print("\n--- Initializing Tri-Temporal Training: T0/T6/T12 sMCI vs pMCI ---")
        if not os.path.exists(self.config.tri_temporal_csv):
            print(f"Skipping tri-temporal training; CSV not found: {self.config.tri_temporal_csv}")
            return None

        df = pd.read_csv(self.config.tri_temporal_csv)
        required_cols = [
            self.config.tri_t0_col,
            self.config.tri_t6_col,
            self.config.tri_t12_col,
            self.config.tri_label_col,
        ]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise KeyError(
                f"Tri-temporal CSV is missing columns {missing_cols}. "
                f"Update TrainingConfig tri_*_col values to match your CSV."
            )

        mapping = {"SMCI": 0, "PMCI": 1}
        train_val_df, test_df = train_test_split(
            df,
            test_size=0.2,
            stratify=df[self.config.tri_label_col],
            random_state=self.config.seed,
        )
        print(f"Training Pool: {len(train_val_df)} | Held-out Test: {len(test_df)}")

        if self.config.save_heldout_split:
            test_df.to_csv(self.config.heldout_csv, index=False)
            print(f"Held-out split saved to {self.config.heldout_csv}")

        skf = StratifiedKFold(n_splits=self.config.tri_folds, shuffle=True, random_state=self.config.seed)
        fold_aucs = []
        fold_histories = []

        for fold, (train_idx, val_idx) in enumerate(
            skf.split(train_val_df, train_val_df[self.config.tri_label_col]),
            start=1,
        ):
            print(f"\n--- Starting Tri-Temporal Fold {fold}/{self.config.tri_folds} ---")
            train_sub_df = train_val_df.iloc[train_idx]
            val_sub_df = train_val_df.iloc[val_idx]

            train_loader = DataLoader(
                TriTemporalMRIDataset(
                    train_sub_df,
                    self.config.tri_t0_col,
                    self.config.tri_t6_col,
                    self.config.tri_t12_col,
                    self.config.tri_label_col,
                    mapping,
                    target_shape=self.config.tri_target_shape,
                    is_train=True,
                ),
                batch_size=self.config.tri_batch,
                shuffle=True,
                drop_last=True,
            )
            val_loader = DataLoader(
                TriTemporalMRIDataset(
                    val_sub_df,
                    self.config.tri_t0_col,
                    self.config.tri_t6_col,
                    self.config.tri_t12_col,
                    self.config.tri_label_col,
                    mapping,
                    target_shape=self.config.tri_target_shape,
                    is_train=False,
                ),
                batch_size=self.config.tri_batch,
                shuffle=False,
            )

            model = self._create_tri_temporal_model().to(self.device)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = optim.AdamW(
                model.parameters(),
                lr=self.config.tri_lr,
                weight_decay=self.config.tri_weight_decay,
            )
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=6)

            best_fold_auc = 0.0
            patience = 0
            history = {"train_loss": [], "val_loss": [], "train_auc": [], "val_auc": []}

            for epoch in range(self.config.tri_epochs):
                train_metrics = self._run_tri_temporal_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    is_train=True,
                    accumulation_steps=self.config.tri_accumulation_steps,
                )
                val_metrics = self._run_tri_temporal_epoch(model, val_loader, criterion, is_train=False)

                history["train_loss"].append(train_metrics["loss"])
                history["val_loss"].append(val_metrics["loss"])
                history["train_auc"].append(train_metrics["auc"])
                history["val_auc"].append(val_metrics["auc"])
                scheduler.step(val_metrics["auc"])

                print(
                    f"Epoch {epoch + 1:02d} | "
                    f"T-Loss: {train_metrics['loss']:.4f} | "
                    f"V-Loss: {val_metrics['loss']:.4f} | "
                    f"T-AUC: {train_metrics['auc']:.4f} | "
                    f"V-AUC: {val_metrics['auc']:.4f}"
                )

                if val_metrics["auc"] > best_fold_auc:
                    best_fold_auc = val_metrics["auc"]
                    torch.save(model.state_dict(), self.config.tri_checkpoint_template.format(fold=fold))
                    patience = 0
                else:
                    patience += 1
                    if patience >= self.config.tri_patience:
                        print("Tri-temporal early stopping triggered.")
                        break

            print(f"Tri-Temporal Fold {fold} Best Val AUC: {best_fold_auc:.4f}")
            self.plotter.plot_history(
                history,
                f"Tri-Temporal Phase 2 Fold {fold}",
                os.path.join(self.config.plot_dir, f"tri_temporal_fold{fold}.png"),
            )
            fold_aucs.append(best_fold_auc)
            fold_histories.append(history)

        print(f"\nTri-Temporal Complete. 5-Fold Mean AUC: {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs):.4f}")
        return {"fold_aucs": fold_aucs, "histories": fold_histories, "heldout": self.config.heldout_csv}

    def run_gradcam_report(self, model_name):
        name = str(model_name).strip().lower()
        if name == "compact":
            return self.run_compact_gradcam_report()
        if name == "siamese":
            return self.run_siamese_gradcam_report()
        if name in ("tri_temporal", "tri_temporal_progression"):
            return self.run_tri_temporal_gradcam_report()
        raise ValueError(f"Unknown model '{model_name}'")

    def run_compact_gradcam_report(self):
        if not os.path.exists(self.config.phase2_csv):
            raise FileNotFoundError(f"Cannot run compact Grad-CAM; missing {self.config.phase2_csv}")

        model_paths = [self.config.compact_fold_template.format(fold=fold) for fold in self.config.compact_best_folds]
        missing = [path for path in model_paths if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(f"Cannot run compact Grad-CAM; missing checkpoints: {missing}")

        df = pd.read_csv(self.config.phase2_csv)
        visualizer = GradCAMVisualizer(device=self.device, show=self.config.show_plots)
        return visualizer.compact_ensemble_report(
            df=df,
            dataset_cls=lambda random_df, phase: ADNIDataset(
                random_df,
                phase,
                target_shape=self.config.compact_input_shape,
            ),
            model_cls=Compact3DNet,
            model_paths=model_paths,
        )

    def run_siamese_gradcam_report(self):
        if not os.path.exists(self.config.heldout_csv):
            raise FileNotFoundError(f"Cannot run Siamese Grad-CAM; missing {self.config.heldout_csv}")

        model_paths = list(self.config.siamese_eval_model_paths)
        if not model_paths or not all(os.path.exists(path) for path in model_paths):
            model_paths = [self.config.siamese_phase2_template.format(fold=fold) for fold in self.config.siamese_best_folds]

        missing = [path for path in model_paths if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(f"Cannot run Siamese Grad-CAM; missing checkpoints: {missing}")

        test_df = pd.read_csv(self.config.heldout_csv)
        mapping_phase2 = {"SMCI": 0, "PMCI": 1}
        test_dataset = LongitudinalMRIDataset(test_df, "path_t0", "path_t12", "label", mapping_phase2)
        visualizer = GradCAMVisualizer(device=self.device, show=self.config.show_plots)
        return visualizer.siamese_ensemble_report(
            test_dataset=test_dataset,
            test_df=test_df,
            model_cls=Siamese3DCNN,
            model_paths=model_paths,
        )

    def run_tri_temporal_gradcam_report(self):
        if not os.path.exists(self.config.heldout_csv):
            raise FileNotFoundError(f"Cannot run tri-temporal Grad-CAM; missing {self.config.heldout_csv}")

        model_paths = [self.config.tri_checkpoint_template.format(fold=fold) for fold in self.config.tri_best_folds]
        missing = [path for path in model_paths if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(f"Cannot run tri-temporal Grad-CAM; missing checkpoints: {missing}")

        test_df = pd.read_csv(self.config.heldout_csv)
        mapping = {"SMCI": 0, "PMCI": 1}
        test_dataset = TriTemporalMRIDataset(
            test_df,
            self.config.tri_t0_col,
            self.config.tri_t6_col,
            self.config.tri_t12_col,
            self.config.tri_label_col,
            mapping,
            target_shape=self.config.tri_target_shape,
            is_train=False,
        )

        visualizer = GradCAMVisualizer(device=self.device, show=self.config.show_plots)
        return visualizer.tri_temporal_gradcam_report(
            test_dataset=test_dataset,
            test_df=test_df,
            model_cls=lambda: self._create_tri_temporal_model(),
            model_paths=model_paths,
            path_cols={
                "t0": self.config.tri_t0_col,
                "t6": self.config.tri_t6_col,
                "t12": self.config.tri_t12_col,
            },
            label_col=self.config.tri_label_col,
        )
