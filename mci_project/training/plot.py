import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from torch.utils.data import DataLoader

try:
    import nibabel as nib
except ModuleNotFoundError:
    nib = None


class TrainingPlotter:
    """Training curves, ROC curves, and confusion-matrix plotting."""

    def __init__(self, show=True):
        self.show = show

    def _finish(self, save_path=None):
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path)
            print(f"Plot saved to {save_path}")
        if self.show:
            plt.show()
        else:
            plt.close()

    def plot_history(self, history, title, save_path=None):
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        axes[0].plot(epochs, history["train_loss"], label="Train Loss")
        axes[0].plot(epochs, history["val_loss"], label="Validation Loss", linestyle="--")
        axes[0].set_title(f"{title} - Loss")
        axes[0].set_xlabel("Epochs")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(epochs, history["train_auc"], label="Train AUC")
        axes[1].plot(epochs, history["val_auc"], label="Validation AUC", linestyle="--")
        axes[1].set_title(f"{title} - AUC")
        axes[1].set_xlabel("Epochs")
        axes[1].set_ylabel("AUC")
        axes[1].legend()
        axes[1].grid(True)

        self._finish(save_path)
        return fig

    def plot_roc_and_confusion(self, y_true, y_probs, y_preds, title, display_labels, save_path=None):
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
        axes[0].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        axes[0].set_xlim([0.0, 1.0])
        axes[0].set_ylim([0.0, 1.05])
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].set_title(f"{title} ROC")
        axes[0].legend(loc="lower right")

        cm = confusion_matrix(y_true, y_preds, labels=[0, 1])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
        disp.plot(ax=axes[1], cmap=plt.cm.Blues, colorbar=False)
        axes[1].set_title(f"{title} Confusion Matrix")

        self._finish(save_path)
        return {"figure": fig, "auc": roc_auc, "confusion_matrix": cm}

    def print_binary_metrics(self, y_true, y_probs, y_preds, title):
        cm = confusion_matrix(y_true, y_preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        accuracy = accuracy_score(y_true, y_preds)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)

        print("\n" + "=" * 40)
        print(title)
        print("=" * 40)
        print(f"Accuracy:    {accuracy:.4f} ({accuracy * 100:.1f}%)")
        print(f"AUC Score:   {roc_auc:.4f}")
        print(f"Sensitivity: {sensitivity:.4f} (True Positive Rate)")
        print(f"Specificity: {specificity:.4f} (True Negative Rate)")
        print(f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
        print("=" * 40)
        return {
            "accuracy": accuracy,
            "auc": roc_auc,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }


class GradCAM:
    """3D Grad-CAM for single-input models such as Compact3DNet."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.forward_handle = self.target_layer.register_forward_hook(self.save_activation)
        self.backward_handle = self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def save_activation(self, module, inputs, output):
        self.activations = output

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()

    def __call__(self, x, score_fn=None):
        self.model.eval()
        output = self.model(x)
        self.model.zero_grad()

        score = output.max() if score_fn is None else score_fn(output)
        score.backward()

        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3, 4])
        activation = self.activations[0].detach().clone()
        for channel_idx in range(activation.shape[0]):
            activation[channel_idx, ...] *= pooled_gradients[channel_idx]

        heatmap = torch.mean(activation, dim=0)
        heatmap = F.relu(heatmap)
        max_value = torch.max(heatmap)
        if max_value > 0:
            heatmap = heatmap / max_value
        return heatmap.cpu().detach()


class EnsembleSiameseGradCAM3D:
    """Ensemble Grad-CAM for Siamese3DCNN, preserving both T0 and T12 heatmaps."""

    def __init__(self, models, target_layer_getter=None):
        self.models = models
        self.target_layers = [
            target_layer_getter(model) if target_layer_getter else model.encoder[12]
            for model in self.models
        ]
        self.activations = [[] for _ in self.models]
        self.gradients = [[] for _ in self.models]
        self.handles = []

        for i, layer in enumerate(self.target_layers):
            self.handles.append(layer.register_forward_hook(self.get_save_activation(i)))
            self.handles.append(layer.register_full_backward_hook(self.get_save_gradient(i)))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def get_save_activation(self, model_idx):
        def save_activation(module, inputs, output):
            self.activations[model_idx].append(output)

        return save_activation

    def get_save_gradient(self, model_idx):
        def save_gradient(module, grad_input, grad_output):
            self.gradients[model_idx].insert(0, grad_output[0])

        return save_gradient

    @staticmethod
    def _compute_heatmap(activation, gradient):
        pooled_grad = torch.mean(gradient, dim=[0, 2, 3, 4], keepdim=True)
        weighted_activation = activation * pooled_grad
        heatmap = torch.mean(weighted_activation, dim=1).squeeze()
        heatmap = torch.relu(heatmap)
        max_value = torch.max(heatmap)
        if max_value > 0:
            heatmap = heatmap / max_value
        return heatmap.cpu().detach().numpy()

    def generate_cam(self, t0, t12):
        probs = []
        with torch.no_grad():
            for model in self.models:
                logits = model(t0, t12)
                probs.append(torch.sigmoid(logits))

        ensemble_prob = torch.mean(torch.stack(probs))
        pred_label = int((ensemble_prob > 0.5).float().item())

        cam_t0_list, cam_t12_list = [], []

        for i, model in enumerate(self.models):
            self.activations[i] = []
            self.gradients[i] = []
            model.zero_grad()

            with torch.enable_grad():
                logits = model(t0, t12)
                target_score = logits if pred_label == 1 else -logits
                target_score.backward()

            cam_t0_list.append(self._compute_heatmap(self.activations[i][0], self.gradients[i][0]))
            cam_t12_list.append(self._compute_heatmap(self.activations[i][1], self.gradients[i][1]))

            self.activations[i] = []
            self.gradients[i] = []
            model.zero_grad()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ensemble_cam_t0 = np.mean(cam_t0_list, axis=0)
        ensemble_cam_t12 = np.mean(cam_t12_list, axis=0)
        return ensemble_cam_t0, ensemble_cam_t12, ensemble_prob.item(), pred_label


class TriTemporalGradCAM:
    """Grad-CAM for TriTemporalProgressionNet, producing T0, T6, and T12 heatmaps."""

    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or model.gradcam_target_layer()
        self.activations = []
        self.gradients = []
        self.handles = [
            self.target_layer.register_forward_hook(self.save_activation),
            self.target_layer.register_full_backward_hook(self.save_gradient),
        ]

    def save_activation(self, module, inputs, output):
        self.activations.append(output)

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients.insert(0, grad_output[0])

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    @staticmethod
    def _compute_heatmap(activation, gradient):
        pooled_grad = torch.mean(gradient, dim=[0, 2, 3, 4], keepdim=True)
        weighted_activation = activation * pooled_grad
        heatmap = torch.mean(weighted_activation, dim=1).squeeze()
        heatmap = torch.relu(heatmap)
        max_value = torch.max(heatmap)
        if max_value > 0:
            heatmap = heatmap / max_value
        return heatmap.cpu().detach().numpy()

    def generate_cam(self, t0, t6, t12, target_class=None):
        self.model.eval()
        self.model.zero_grad()
        self.activations = []
        self.gradients = []

        with torch.enable_grad():
            logits, attention_weights = self.model(t0, t6, t12, return_attention=True)
            prob = torch.sigmoid(logits)
            pred_label = int((prob > 0.5).float().item())
            class_to_explain = pred_label if target_class is None else int(target_class)
            target_score = logits if class_to_explain == 1 else -logits
            target_score.backward()

        if len(self.activations) != 3 or len(self.gradients) != 3:
            raise RuntimeError(
                f"Expected 3 activations and gradients for T0/T6/T12, got "
                f"{len(self.activations)} activations and {len(self.gradients)} gradients."
            )

        cams = {
            "t0": self._compute_heatmap(self.activations[0], self.gradients[0]),
            "t6": self._compute_heatmap(self.activations[1], self.gradients[1]),
            "t12": self._compute_heatmap(self.activations[2], self.gradients[2]),
        }
        return cams, prob.item(), pred_label, attention_weights.detach().cpu().numpy()[0]


class GradCAMVisualizer:
    """Grad-CAM reports and full-brain visualization helpers."""

    def __init__(self, device=None, show=True):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.show = show
        self.plotter = TrainingPlotter(show=show)

    @staticmethod
    def force_center_crop_128(tensor):
        _, _, d, h, w = tensor.shape
        d_start = max(0, (d - 128) // 2)
        h_start = max(0, (h - 128) // 2)
        w_start = max(0, (w - 128) // 2)
        return tensor[:, :, d_start:d_start + 128, h_start:h_start + 128, w_start:w_start + 128]

    def _finish(self, save_path=None):
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path)
        if self.show:
            plt.show()
        else:
            plt.close()

    def visualize_gradcam(self, mri_tensor, heatmap, subject_id, save_path=None):
        heatmap_3d = heatmap.unsqueeze(0).unsqueeze(0)
        heatmap_resized = F.interpolate(heatmap_3d, size=(96, 96, 96), mode="trilinear", align_corners=False)
        heatmap_resized = heatmap_resized.squeeze().numpy()
        mri_img = mri_tensor[1].detach().cpu().numpy()

        cx, cy, cz = 48, 48, 48
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(np.rot90(mri_img[cx, :, :]), cmap="gray")
        axes[0].imshow(np.rot90(heatmap_resized[cx, :, :]), cmap="jet", alpha=0.5)
        axes[0].set_title("Sagittal")
        axes[0].axis("off")

        axes[1].imshow(np.rot90(mri_img[:, cy, :]), cmap="gray")
        axes[1].imshow(np.rot90(heatmap_resized[:, cy, :]), cmap="jet", alpha=0.5)
        axes[1].set_title("Coronal")
        axes[1].axis("off")

        axes[2].imshow(np.rot90(mri_img[:, :, cz]), cmap="gray")
        axes[2].imshow(np.rot90(heatmap_resized[:, :, cz]), cmap="jet", alpha=0.5)
        axes[2].set_title("Axial")
        axes[2].axis("off")

        plt.suptitle(f"Correctly Predicted pMCI: {subject_id}", fontsize=14)
        self._finish(save_path)
        return fig

    def visualize_full_brain(self, full_mri_path, heatmap_crop, subject_id, crop_shape=(96, 96, 96), save_path=None):
        if nib is None:
            raise ModuleNotFoundError("nibabel is required to visualize NIfTI MRI files. Install it with: pip install nibabel")
        try:
            img_obj = nib.load(full_mri_path)
            full_mri = img_obj.get_fdata()
        except Exception as exc:
            print(f"Could not load original file at {full_mri_path}: {exc}")
            return None

        if isinstance(heatmap_crop, torch.Tensor):
            heatmap_tensor = heatmap_crop.detach().float().unsqueeze(0).unsqueeze(0)
        else:
            heatmap_tensor = torch.tensor(heatmap_crop, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        heatmap_resized = F.interpolate(heatmap_tensor, size=crop_shape, mode="trilinear", align_corners=False)
        heatmap_resized = heatmap_resized.squeeze().numpy()
        full_heatmap = np.zeros_like(full_mri)

        starts = [max(0, (size - crop) // 2) for size, crop in zip(full_mri.shape, crop_shape)]
        slices = tuple(slice(start, start + crop) for start, crop in zip(starts, crop_shape))
        full_heatmap[slices] = heatmap_resized

        cx, cy, cz = [size // 2 for size in full_mri.shape]
        alpha_val = 0.5 if np.max(full_heatmap) > 0 else 0.0
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(np.rot90(full_mri[cx, :, :]), cmap="gray")
        axes[0].imshow(np.rot90(full_heatmap[cx, :, :]), cmap="jet", alpha=alpha_val)
        axes[0].set_title("Sagittal (Full Brain)")
        axes[0].axis("off")

        axes[1].imshow(np.rot90(full_mri[:, cy, :]), cmap="gray")
        axes[1].imshow(np.rot90(full_heatmap[:, cy, :]), cmap="jet", alpha=alpha_val)
        axes[1].set_title("Coronal (Full Brain)")
        axes[1].axis("off")

        axes[2].imshow(np.rot90(full_mri[:, :, cz]), cmap="gray")
        axes[2].imshow(np.rot90(full_heatmap[:, :, cz]), cmap="jet", alpha=alpha_val)
        axes[2].set_title("Axial (Full Brain)")
        axes[2].axis("off")

        plt.suptitle(f"Subject: {subject_id} (Correctly Predicted pMCI)\nVisualized on Original Scan", fontsize=14)
        self._finish(save_path)
        return fig

    def visualize_full_brain_siamese(self, full_mri_path, cam_raw, title, save_path=None):
        if nib is None:
            raise ModuleNotFoundError("nibabel is required to visualize NIfTI MRI files. Install it with: pip install nibabel")
        try:
            img_obj = nib.load(full_mri_path)
            full_mri = img_obj.get_fdata()
        except Exception as exc:
            print(f"Could not load original file at {full_mri_path}: {exc}")
            return None

        cam_tensor = torch.tensor(cam_raw, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        heatmap_128 = F.interpolate(cam_tensor, size=(128, 128, 128), mode="trilinear", align_corners=False)
        heatmap_128 = heatmap_128.squeeze().numpy()
        full_heatmap = np.zeros_like(full_mri)

        starts = [max(0, (size - 128) // 2) for size in full_mri.shape]
        slices = tuple(slice(start, start + 128) for start in starts)
        full_heatmap[slices] = heatmap_128

        cx, cy, cz = [size // 2 for size in full_mri.shape]
        alpha_val = 0.5 if np.max(full_heatmap) > 0 else 0.0
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(np.rot90(full_mri[cx, :, :]), cmap="gray")
        axes[0].imshow(np.rot90(full_heatmap[cx, :, :]), cmap="jet", alpha=alpha_val)
        axes[0].set_title("Sagittal (Full Brain)")
        axes[0].axis("off")

        axes[1].imshow(np.rot90(full_mri[:, cy, :]), cmap="gray")
        axes[1].imshow(np.rot90(full_heatmap[:, cy, :]), cmap="jet", alpha=alpha_val)
        axes[1].set_title("Coronal (Full Brain)")
        axes[1].axis("off")

        axes[2].imshow(np.rot90(full_mri[:, :, cz]), cmap="gray")
        axes[2].imshow(np.rot90(full_heatmap[:, :, cz]), cmap="jet", alpha=alpha_val)
        axes[2].set_title("Axial (Full Brain)")
        axes[2].axis("off")

        plt.suptitle(title, fontsize=14, y=1.05)
        self._finish(save_path)
        return fig

    def visualize_tritemporal_stages(self, paths, cams, subject_id, prob=None, attention=None):
        labels = [("T0", "t0"), ("T6", "t6"), ("T12", "t12")]
        figures = []

        for idx, (label, key) in enumerate(labels):
            suffix = f" | pMCI Prob: {prob:.3f}" if prob is not None else ""
            if attention is not None:
                suffix += f" | Attention: {attention[idx]:.2f}"
            figures.append(
                self.visualize_full_brain_siamese(
                    paths[key],
                    cams[key],
                    f"Subject {subject_id} | {label} Stage{suffix}",
                )
            )

        early_change = np.abs(cams["t6"] - cams["t0"])
        late_change = np.abs(cams["t12"] - cams["t6"])
        overall_change = np.abs(cams["t12"] - cams["t0"])

        change_maps = [
            ("Early Grad-CAM Change T0 to T6", paths["t6"], early_change),
            ("Late Grad-CAM Change T6 to T12", paths["t12"], late_change),
            ("Overall Grad-CAM Change T0 to T12", paths["t12"], overall_change),
        ]
        for title, full_path, cam in change_maps:
            figures.append(
                self.visualize_full_brain_siamese(
                    full_path,
                    cam,
                    f"Subject {subject_id} | {title}",
                )
            )

        return figures

    def compact_ensemble_report(
        self,
        df,
        dataset_cls,
        model_cls,
        model_paths,
        best_model_index=1,
        sample_size=26,
        random_state=42,
        visualize_cropped=True,
        visualize_full=True,
    ):
        random_df = df.sample(n=min(sample_size, len(df)), random_state=random_state)
        test_loader = DataLoader(dataset_cls(random_df, phase="phase2"), batch_size=1, shuffle=False)

        models = []
        for path in model_paths:
            model = model_cls().to(self.device)
            model.load_state_dict(torch.load(path, map_location=self.device))
            model.eval()
            models.append(model)
        print(f"Loaded {len(models)} Ensemble Models.")

        y_true, y_probs, y_pred_binary = [], [], []
        gradcam_queue = []
        cam_model = models[best_model_index]
        grad_cam = GradCAM(cam_model, cam_model.conv4)

        with torch.no_grad():
            for i, (inputs, labels) in enumerate(test_loader):
                inputs = inputs.to(self.device)
                avg_prob = 0.0
                for model in models:
                    avg_prob += torch.sigmoid(model(inputs).squeeze(1)).item()
                avg_prob /= len(models)

                pred = 1 if avg_prob > 0.5 else 0
                actual = int(labels.item())
                y_true.append(actual)
                y_probs.append(avg_prob)
                y_pred_binary.append(pred)

                if actual == 1 and pred == 1:
                    with torch.enable_grad():
                        inputs.requires_grad = True
                        heatmap = grad_cam(inputs)
                    original_path = random_df.iloc[i]["path_t12"]
                    subject_id = random_df.iloc[i].get("Subject_ID", i)
                    gradcam_queue.append((heatmap, original_path, subject_id, inputs.detach().cpu()))

        cm = confusion_matrix(y_true, y_pred_binary)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["sMCI", "pMCI"])
        disp.plot(cmap=plt.cm.Blues, colorbar=False)
        plt.title(f"Ensemble Confusion Matrix (n={len(random_df)})")
        if self.show:
            plt.show()
        else:
            plt.close()

        print("\nClassification Report:")
        print(classification_report(y_true, y_pred_binary, target_names=["sMCI", "pMCI"]))
        print(f"\nVisualizing {len(gradcam_queue)} Correct pMCI cases on FULL ORIGINAL MRI...")
        for heatmap, full_path, subject_id, input_tensor in gradcam_queue:
            if visualize_cropped:
                self.visualize_gradcam(input_tensor.squeeze(0), heatmap, subject_id)
            if visualize_full:
                self.visualize_full_brain(full_path, heatmap, subject_id)

        grad_cam.close()
        return {
            "y_true": y_true,
            "y_probs": y_probs,
            "y_pred_binary": y_pred_binary,
            "confusion_matrix": cm,
            "gradcam_queue": gradcam_queue,
        }

    def siamese_ensemble_report(self, test_dataset, test_df, model_cls, model_paths, sample_size=43):
        ensemble_models = []
        for path in model_paths:
            model = model_cls().to(self.device)
            model.load_state_dict(torch.load(path, map_location=self.device))
            model.eval()
            ensemble_models.append(model)
        print(f"Successfully loaded {len(ensemble_models)} models for the ensemble.")

        y_true, y_probs, y_preds = [], [], []
        true_pmci_predicted_data = []
        ensemble_grad_cam = EnsembleSiameseGradCAM3D(ensemble_models)

        dataset_size = len(test_dataset)
        sample_size = min(sample_size, dataset_size)
        random_indices = random.sample(range(dataset_size), sample_size)
        print(f"Running inference and calculating metrics on {sample_size} test samples...")

        for idx in random_indices:
            t0, t12, label = test_dataset[idx]
            t0_path = test_df.iloc[idx]["path_t0"]
            t12_path = test_df.iloc[idx]["path_t12"]

            t0 = self.force_center_crop_128(t0.unsqueeze(0).to(self.device))
            t12 = self.force_center_crop_128(t12.unsqueeze(0).to(self.device))
            label_item = int(label.item())

            cam_t0, cam_t12, prob, pred = ensemble_grad_cam.generate_cam(t0, t12)
            y_true.append(label_item)
            y_probs.append(prob)
            y_preds.append(pred)

            if pred == 1 and label_item == 1:
                true_pmci_predicted_data.append(
                    {
                        "idx": idx,
                        "t0_path": t0_path,
                        "t12_path": t12_path,
                        "cam_t0": cam_t0,
                        "cam_t12": cam_t12,
                        "label": label_item,
                        "prob": prob,
                    }
                )

        y_true = np.array(y_true)
        y_probs = np.array(y_probs)
        y_preds = np.array(y_preds)

        metrics = self.plotter.print_binary_metrics(y_true, y_probs, y_preds, "ENSEMBLE TEST SET METRICS")
        self.plotter.plot_roc_and_confusion(
            y_true,
            y_probs,
            y_preds,
            "Ensemble",
            display_labels=["SMCI (0)", "PMCI (1)"],
        )
        print(f"Number of true PMCI predictions available for Grad-CAM: {len(true_pmci_predicted_data)}")

        if true_pmci_predicted_data:
            print("Visualizing all true predicted PMCI samples...")
            for data in true_pmci_predicted_data:
                self.visualize_full_brain_siamese(
                    data["t0_path"],
                    data["cam_t0"],
                    f"Sample {data['idx']} | T0 Scan | TRUE PMCI | Prob: {data['prob']:.3f}",
                )
                self.visualize_full_brain_siamese(
                    data["t12_path"],
                    data["cam_t12"],
                    f"Sample {data['idx']} | T12 Scan | TRUE PMCI | Prob: {data['prob']:.3f}",
                )
        else:
            print("No true predicted PMCI samples available to visualize.")

        ensemble_grad_cam.close()
        return {
            "metrics": metrics,
            "y_true": y_true,
            "y_probs": y_probs,
            "y_preds": y_preds,
            "true_pmci_predicted_data": true_pmci_predicted_data,
        }

    def tri_temporal_gradcam_report(
        self,
        test_dataset,
        test_df,
        model_cls,
        model_paths,
        path_cols,
        label_col="label",
        sample_size=43,
    ):
        models = []
        for path in model_paths:
            model = model_cls().to(self.device)
            model.load_state_dict(torch.load(path, map_location=self.device))
            model.eval()
            models.append(model)
        print(f"Successfully loaded {len(models)} tri-temporal models.")

        y_true, y_probs, y_preds = [], [], []
        true_pmci_predicted_data = []
        dataset_size = len(test_dataset)
        sample_size = min(sample_size, dataset_size)
        random_indices = random.sample(range(dataset_size), sample_size)
        gradcam = TriTemporalGradCAM(models[0])

        print(f"Running tri-temporal inference and Grad-CAM on {sample_size} test samples...")

        for idx in random_indices:
            t0, t6, t12, label = test_dataset[idx]
            t0 = t0.unsqueeze(0).to(self.device)
            t6 = t6.unsqueeze(0).to(self.device)
            t12 = t12.unsqueeze(0).to(self.device)

            probs = []
            attention = None
            with torch.no_grad():
                for model in models:
                    logits, weights = model(t0, t6, t12, return_attention=True)
                    probs.append(torch.sigmoid(logits))
                    if attention is None:
                        attention = weights.detach().cpu().numpy()[0]

            prob = torch.mean(torch.stack(probs)).item()
            pred = 1 if prob > 0.5 else 0
            label_item = int(label.item())
            y_true.append(label_item)
            y_probs.append(prob)
            y_preds.append(pred)

            if pred == 1 and label_item == 1:
                cams, cam_prob, cam_pred, cam_attention = gradcam.generate_cam(t0, t6, t12)
                row = test_df.iloc[idx]
                true_pmci_predicted_data.append(
                    {
                        "idx": idx,
                        "paths": {
                            "t0": row[path_cols["t0"]],
                            "t6": row[path_cols["t6"]],
                            "t12": row[path_cols["t12"]],
                        },
                        "cams": cams,
                        "label": label_item,
                        "prob": cam_prob,
                        "pred": cam_pred,
                        "attention": cam_attention,
                        "subject_id": row.get("Subject_ID", idx),
                    }
                )

        y_true = np.array(y_true)
        y_probs = np.array(y_probs)
        y_preds = np.array(y_preds)
        metrics = self.plotter.print_binary_metrics(y_true, y_probs, y_preds, "TRI-TEMPORAL TEST SET METRICS")
        self.plotter.plot_roc_and_confusion(
            y_true,
            y_probs,
            y_preds,
            "Tri-Temporal",
            display_labels=["SMCI (0)", "PMCI (1)"],
        )

        print(f"Number of true PMCI predictions available for staged Grad-CAM: {len(true_pmci_predicted_data)}")
        for data in true_pmci_predicted_data:
            self.visualize_tritemporal_stages(
                data["paths"],
                data["cams"],
                data["subject_id"],
                prob=data["prob"],
                attention=data["attention"],
            )

        gradcam.close()
        return {
            "metrics": metrics,
            "y_true": y_true,
            "y_probs": y_probs,
            "y_preds": y_preds,
            "true_pmci_predicted_data": true_pmci_predicted_data,
        }
