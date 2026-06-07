"""
Grad-CAM++ implementation for 3D and 2D models.

Grad-CAM++ improves upon Grad-CAM by using weighted combination of positive
partial derivatives, providing better localization for multiple instances.

Reference: Chattopadhay et al. "Grad-CAM++: Generalized Gradient-based Visual
Explanations for Deep Convolutional Networks" (2018)
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-GUI backend (safe for servers)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import io
import base64
from PIL import Image


class GradCAMPlusPlus3D:
    """
    Grad-CAM++ for 3D CNNs (Compact3DNet, Siamese3DCNN).
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM++ heatmap.

        Args:
            input_tensor: Input to model (varies by model type)
            target_class: Target class index (None = use predicted class)

        Returns:
            heatmap: numpy array of shape matching input spatial dims
        """
        self.model.eval()

        # Forward pass
        if isinstance(input_tensor, tuple):
            # Siamese model: (t0, t12)
            output = self.model(*input_tensor)
        else:
            output = self.model(input_tensor)

        if target_class is None:
            # Use the predicted class (for binary: sigmoid > 0.5)
            if output.dim() == 1 or output.shape[-1] == 1:
                target_class = (torch.sigmoid(output) > 0.5).long().item()
            else:
                target_class = output.argmax(dim=1).item()

        # Backward pass
        self.model.zero_grad()

        if output.dim() == 1 or output.shape[-1] == 1:
            # Binary classification
            score = output.squeeze()
        else:
            # Multi-class
            score = output[0, target_class]

        score.backward(retain_graph=True)

        # Get activations and gradients
        activations = self.activations  # (B, C, D, H, W)
        gradients = self.gradients      # (B, C, D, H, W)

        # Grad-CAM++ weights computation
        # alpha = grad^2 / (2*grad^2 + sum(A*grad^3))
        grad_2 = gradients ** 2
        grad_3 = gradients ** 3

        # Sum over spatial dimensions
        sum_activations = torch.sum(activations, dim=(2, 3, 4), keepdim=True)
        alpha_denom = 2 * grad_2 + sum_activations * grad_3
        alpha_denom = torch.where(
            alpha_denom != 0,
            alpha_denom,
            torch.ones_like(alpha_denom)
        )
        alpha = grad_2 / alpha_denom

        # Weights: sum of (alpha * ReLU(gradient))
        weights = torch.sum(alpha * F.relu(gradients), dim=(2, 3, 4), keepdim=True)

        # Weighted combination of activations
        heatmap = torch.sum(weights * activations, dim=1).squeeze()

        # ReLU and normalize
        heatmap = F.relu(heatmap)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap.cpu().numpy()


class GradCAMPlusPlusSiamese:
    """
    Grad-CAM++ for Siamese3DCNN that generates separate heatmaps for T0 and T12.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations_list = []
        self.gradients_list = []
        self.hooks = []

        self.hooks.append(self.target_layer.register_forward_hook(self._save_activation))
        self.hooks.append(self.target_layer.register_full_backward_hook(self._save_gradient))

    def _save_activation(self, module, input, output):
        self.activations_list.append(output)

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients_list.insert(0, grad_output[0])

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()

    def _compute_heatmap(self, activations, gradients):
        """Compute notebook-style Grad-CAM heatmap from activations and gradients."""
        pooled_grad = torch.mean(gradients, dim=(0, 2, 3, 4), keepdim=True)
        weighted_act = activations * pooled_grad
        heatmap = torch.mean(weighted_act, dim=1).squeeze()

        heatmap = torch.relu(heatmap)
        if torch.max(heatmap) != 0:
            heatmap = heatmap / torch.max(heatmap)

        return heatmap.detach().cpu().numpy()

    def generate_temporal(self, t0_tensor, t12_tensor, target_class=None):
        """
        Generate separate Grad-CAM++ heatmaps for T0 and T12.

        Returns:
            dict with 't0' and 't12' heatmaps
        """
        self.model.eval()
        self.activations_list = []
        self.gradients_list = []

        output = self.model(t0_tensor, t12_tensor)

        if target_class is None:
            target_class = int((torch.sigmoid(output) > 0.5).float().item())

        self.model.zero_grad()

        score = output
        if target_class == 0:
            score = -score

        score.backward()

        if len(self.activations_list) < 2 or len(self.gradients_list) < 2:
            raise RuntimeError("Failed to capture Siamese activations/gradients for both branches")

        heatmaps = {
            't0': self._compute_heatmap(self.activations_list[0], self.gradients_list[0]),
            't12': self._compute_heatmap(self.activations_list[1], self.gradients_list[1]),
        }

        return heatmaps


class GradCAMPlusPlusResNet18:
    """
    Grad-CAM++ for ResNet18-based slice model.
    Targets layer4 of the CNN backbone and generates heatmaps for individual slices.
    """
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self.hooks = []

        # Target layer4 of the ResNet18 backbone
        target_layer = model.cnn.layer3  # Use layer3 for better localization (higher resolution) --- IGNORE ---

        # Register hooks
        self.hooks.append(
            target_layer.register_forward_hook(self._save_activation)
        )
        self.hooks.append(
            target_layer.register_full_backward_hook(self._save_gradient)
        )

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()

    def generate_for_slice(self, slice_tensor, target_class):
        """
        Generate Grad-CAM++ heatmap for a single slice.

        Args:
            slice_tensor: (1, 1, H, W) tensor
            target_class: Target class index

        Returns:
            heatmap: 2D numpy array
        """
        self.model.zero_grad()

        # Forward pass through CNN only
        features = self.model.cnn(slice_tensor)  # (1, 512)

        # Create a simple score for backprop
        # We use the feature vector directly since we want gradients w.r.t. layer4
        score = features.sum()
        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            return None

        activations = self.activations  # (1, C, H, W)
        gradients = self.gradients      # (1, C, H, W)

        # Grad-CAM++ computation
        grad_2 = gradients ** 2
        grad_3 = gradients ** 3

        sum_activations = torch.sum(activations, dim=(2, 3), keepdim=True)
        alpha_denom = 2 * grad_2 + sum_activations * grad_3 + 1e-8
        alpha = grad_2 / alpha_denom

        weights = torch.sum(alpha * F.relu(gradients), dim=(2, 3), keepdim=True)
        heatmap = torch.sum(weights * activations, dim=1).squeeze()

        heatmap = F.relu(heatmap)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap.detach().cpu().numpy()

    def generate_for_batch(self, batch, target_class=None, top_k=10):
        """
        Generate Grad-CAM++ for the ResNet18 model.

        Args:
            batch: Dict with 'coronal' key containing (1, T, N, 1, H, W)
            target_class: Target class (None = use predicted)
            top_k: Number of top attention slices to return (default: 5)

        Returns:
            dict: Top K slices with highest attention across all timepoints
        """
        self.model.eval()

        # Get prediction first
        with torch.no_grad():
            output = self.model(batch)
            if target_class is None:
                target_class = output.argmax(dim=1).item()

        coronal = batch['coronal']  # (1, T, N, 1, H, W)
        B, T, N, C, H, W = coronal.shape

        timepoint_names = ['T0', 'T1', 'T2']

        # Collect attention scores for all slices across all timepoints
        all_slices = []

        for t in range(T):
            for slice_idx in range(N):
                slice_tensor = coronal[0, t, slice_idx:slice_idx+1, :, :, :]  # (1, 1, H, W)
                slice_tensor = slice_tensor.clone().requires_grad_(True)

                # Generate heatmap
                heatmap = self.generate_for_slice(slice_tensor, target_class)

                if heatmap is not None:
                    # Calculate attention score (sum of heatmap values)
                    attention_score = float(np.sum(heatmap))
                    all_slices.append({
                        'timepoint': timepoint_names[t],
                        'slice_idx': slice_idx,
                        'attention_score': attention_score,
                        'heatmap': heatmap,
                        'slice': coronal[0, t, slice_idx, 0].detach().cpu().numpy()
                    })

        # Sort by attention score descending and get top K
        all_slices.sort(key=lambda x: x['attention_score'], reverse=True)
        top_slices = all_slices[:top_k]

        return {'top_slices': top_slices}, target_class


class GradCAMPlusPlus2D:
    """
    Grad-CAM++ for generic 2D CNNs.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, batch, target_class=None):
        """
        Generate Grad-CAM++ for 2D model.

        Args:
            batch: Dict with 'coronal' key
            target_class: Target class (None = predicted)

        Returns:
            heatmap: 2D numpy array
        """
        self.model.eval()

        output = self.model(batch)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, target_class]
        score.backward(retain_graph=True)

        # 2D Grad-CAM++ computation
        activations = self.activations
        gradients = self.gradients

        grad_2 = gradients ** 2
        grad_3 = gradients ** 3

        sum_activations = torch.sum(activations, dim=(2, 3), keepdim=True)
        alpha_denom = 2 * grad_2 + sum_activations * grad_3
        alpha_denom = torch.where(
            alpha_denom != 0,
            alpha_denom,
            torch.ones_like(alpha_denom)
        )
        alpha = grad_2 / alpha_denom

        weights = torch.sum(alpha * F.relu(gradients), dim=(2, 3), keepdim=True)
        heatmap = torch.sum(weights * activations, dim=1).squeeze()

        heatmap = F.relu(heatmap)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap.cpu().numpy()


def create_visualization(volume, heatmap, title="", output_size=(96, 96, 96)):
    """
    Create visualization images showing 1 middle slice for each axis with localized heatmap.

    Args:
        volume: 3D numpy array (D, H, W)
        heatmap: 3D numpy array (smaller, will be upsampled)
        title: Title prefix for images
        output_size: Target size for heatmap upsampling

    Returns:
        dict with 'top_slices' key containing list of dicts with
        'view', 'slice_idx', 'original', 'overlay' keys
    """
    import scipy.ndimage

    # Upsample heatmap to match volume size (use cubic interpolation for smoother result)
    zoom_factors = [v / h for v, h in zip(volume.shape, heatmap.shape)]
    heatmap_upsampled = scipy.ndimage.zoom(heatmap, zoom_factors, order=3)

    # Make heatmap more localized by thresholding low values
    threshold = 0.5
    heatmap_upsampled = np.where(heatmap_upsampled > threshold, heatmap_upsampled, 0)

    # Re-normalize after thresholding
    if heatmap_upsampled.max() > 0:
        heatmap_upsampled = heatmap_upsampled / heatmap_upsampled.max()

    results = {'top_slices': []}

    # Get 1 middle slice for each axis
    views_config = [
        ('sagittal', 0, volume.shape[0]),
        ('coronal', 1, volume.shape[1]),
        ('axial', 2, volume.shape[2]),
    ]

    for view_name, axis, dim_size in views_config:
        mid = dim_size // 2
        slice_idx = mid

        # Extract the slice
        if view_name == 'sagittal':
            vol_slice = volume[slice_idx, :, :]
            heat_slice = heatmap_upsampled[slice_idx, :, :]
        elif view_name == 'coronal':
            vol_slice = volume[:, slice_idx, :]
            heat_slice = heatmap_upsampled[:, slice_idx, :]
        else:  # axial
            vol_slice = volume[:, :, slice_idx]
            heat_slice = heatmap_upsampled[:, :, slice_idx]

        # Rotate for proper orientation
        vol_slice = np.rot90(vol_slice)
        heat_slice = np.rot90(heat_slice)

        # Create original image
        fig_orig, ax_orig = plt.subplots(figsize=(4, 4))
        ax_orig.imshow(vol_slice, cmap='gray')
        ax_orig.set_title(f'{title} - {view_name.capitalize()}')
        ax_orig.axis('off')
        plt.tight_layout()

        buf = io.BytesIO()
        fig_orig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        original_b64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig_orig)

        # Create overlay image with more localized heatmap
        fig_overlay, ax_overlay = plt.subplots(figsize=(4, 4))
        ax_overlay.imshow(vol_slice, cmap='gray')
        # Use masked array to hide zero values
        masked_heat = np.ma.masked_where(heat_slice == 0, heat_slice)
        ax_overlay.imshow(masked_heat, cmap='jet', alpha=0.6, vmin=0, vmax=1)
        ax_overlay.set_title(f'{title} - {view_name.capitalize()} (Grad-CAM++)')
        ax_overlay.axis('off')
        plt.tight_layout()

        buf = io.BytesIO()
        fig_overlay.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        overlay_b64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig_overlay)

        results['top_slices'].append({
            'view': view_name,
            'slice_idx': slice_idx,
            'original': original_b64,
            'overlay': overlay_b64
        })

    return results


def create_temporal_visualization(volumes, heatmaps, timepoint_names):
    """
    Create temporal visualization for Siamese model showing both T0 and T12.
    Shows 1 middle slice per axis for each timepoint.

    Args:
        volumes: dict with 't0' and 't12' numpy arrays
        heatmaps: dict with 't0' and 't12' heatmap arrays
        timepoint_names: list of timepoint names ['T0', 'T12']

    Returns:
        dict with 'top_slices' key containing visualization data
    """
    import scipy.ndimage

    results = {'top_slices': []}

    for tp_key, tp_name in zip(['t0', 't12'], timepoint_names):
        volume = volumes[tp_key]
        heatmap = heatmaps[tp_key]

        # Upsample heatmap (cubic interpolation for smoother result)
        zoom_factors = [v / h for v, h in zip(volume.shape, heatmap.shape)]
        heatmap_upsampled = scipy.ndimage.zoom(heatmap, zoom_factors, order=3)

        # Make heatmap more localized with adaptive thresholding.
        # A fixed threshold can under/over-mask depending on scan intensity.
        threshold = 0.3
        positive_vals = heatmap_upsampled[heatmap_upsampled > 0]
        if positive_vals.size > 0:
            threshold = float(np.percentile(positive_vals, 70))
        heatmap_upsampled = np.where(heatmap_upsampled > threshold, heatmap_upsampled, 0)
        if heatmap_upsampled.max() > 0:
            heatmap_upsampled = heatmap_upsampled / heatmap_upsampled.max()

        # Get 1 middle slice for each axis
        views_config = [
            ('sagittal', 0, volume.shape[0]),
            ('coronal', 1, volume.shape[1]),
            ('axial', 2, volume.shape[2]),
        ]

        for view_name, axis, dim_size in views_config:
            mid = dim_size // 2
            slice_idx = mid

            if view_name == 'sagittal':
                vol_slice = volume[slice_idx, :, :]
                heat_slice = heatmap_upsampled[slice_idx, :, :]
            elif view_name == 'coronal':
                vol_slice = volume[:, slice_idx, :]
                heat_slice = heatmap_upsampled[:, slice_idx, :]
            else:
                vol_slice = volume[:, :, slice_idx]
                heat_slice = heatmap_upsampled[:, :, slice_idx]

            vol_slice = np.rot90(vol_slice)
            heat_slice = np.rot90(heat_slice)

            # Slice-wise contrast stretch helps color maps use full range
            # (blue->yellow->red) instead of appearing mostly blue.
            positive_slice = heat_slice[heat_slice > 0]
            if positive_slice.size > 0:
                p_low = float(np.percentile(positive_slice, 5))
                p_high = float(np.percentile(positive_slice, 99))
                if p_high > p_low:
                    heat_slice = np.clip((heat_slice - p_low) / (p_high - p_low), 0, 1)
                else:
                    heat_slice = np.clip(heat_slice, 0, 1)
                # Stronger gamma boost to make high-response regions pop more.
                heat_slice = np.power(heat_slice, 0.5)

            # Original image
            fig_orig, ax_orig = plt.subplots(figsize=(4, 4))
            ax_orig.imshow(vol_slice, cmap='gray')
            ax_orig.set_title(f'{tp_name} - {view_name.capitalize()}')
            ax_orig.axis('off')
            plt.tight_layout()

            buf = io.BytesIO()
            fig_orig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
            buf.seek(0)
            original_b64 = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(fig_orig)

            # Overlay with localized heatmap
            fig_overlay, ax_overlay = plt.subplots(figsize=(4, 4))
            ax_overlay.imshow(vol_slice, cmap='gray')
            masked_heat = np.ma.masked_where(heat_slice == 0, heat_slice)
            ax_overlay.imshow(masked_heat, cmap='jet', alpha=0.72, vmin=0, vmax=1)
            ax_overlay.set_title(f'{tp_name} - {view_name.capitalize()} (Grad-CAM++)')
            ax_overlay.axis('off')
            plt.tight_layout()

            buf = io.BytesIO()
            fig_overlay.savefig(buf, format='png', bbox_inches='tight', dpi=100)
            buf.seek(0)
            overlay_b64 = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(fig_overlay)

            results['top_slices'].append({
                'view': f'{tp_name} {view_name}',
                'slice_idx': slice_idx,
                'original': original_b64,
                'overlay': overlay_b64
            })

    return results


def create_visualization_2d(slice_2d, heatmap_2d, title=""):
    """
    Create visualization for a single 2D slice.

    Args:
        slice_2d: 2D numpy array (H, W)
        heatmap_2d: 2D heatmap (smaller, will be upsampled)
        title: Title for image

    Returns:
        dict with 'original' and 'overlay' base64 images
    """
    import scipy.ndimage

    # Upsample heatmap
    zoom_factors = [s / h for s, h in zip(slice_2d.shape, heatmap_2d.shape)]
    heatmap_upsampled = scipy.ndimage.zoom(heatmap_2d, zoom_factors, order=1)

    # Original
    fig_orig, ax_orig = plt.subplots(figsize=(4, 4))
    ax_orig.imshow(slice_2d, cmap='gray')
    ax_orig.set_title(f'{title} (Original)')
    ax_orig.axis('off')
    plt.tight_layout()

    buf = io.BytesIO()
    fig_orig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    original_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig_orig)

    # Overlay
    fig_overlay, ax_overlay = plt.subplots(figsize=(4, 4))
    ax_overlay.imshow(slice_2d, cmap='gray')
    ax_overlay.imshow(heatmap_upsampled, cmap='jet', alpha=0.5)
    ax_overlay.set_title(f'{title} (Grad-CAM++)')
    ax_overlay.axis('off')
    plt.tight_layout()

    buf = io.BytesIO()
    fig_overlay.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    overlay_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig_overlay)

    return {
        'original': original_b64,
        'overlay': overlay_b64
    }
