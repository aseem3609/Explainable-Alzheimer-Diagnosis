"""
Prediction service for MCI classification.

Handles model loading, ensemble prediction, and Grad-CAM++ generation.
Enhanced with multi-slice temporal visualization and LLM-based clinical reports.
"""
import os
import torch
import numpy as np
from django.conf import settings

from .models import Compact3DNet, Siamese3DCNN, Coronal_CNN_Only_AD
from .utils.gradcam import (
    GradCAMPlusPlus3D,
    GradCAMPlusPlusResNet18,
    GradCAMPlusPlusSiamese,
    create_visualization,
    create_visualization_2d,
    create_temporal_visualization,
)
from .utils.preprocessing import (
    preprocess_nifti_dual,
    preprocess_nifti_siamese,
    preprocess_nifti_resnet
)
from .utils.enhanced_visualization import (
    create_multi_slice_panel,
    create_temporal_progression_panel,
    create_difference_map,
    create_comprehensive_visualization,
    compute_ensemble_uncertainty,
    get_clinical_interpretation_data,
    identify_highlighted_regions,
    create_uncertainty_visualization,
)
from .utils.report_generator import report_generator


class PredictionService:
    """
    Service class for loading models and making predictions.
    """

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models_cache = {}  # Cache loaded models

    def _get_checkpoint_path(self, experiment, fold):
        """Get the path to a model checkpoint."""
        config = settings.EXPERIMENTS[experiment]
        prefix = config['model_prefix']
        filename = f"{prefix}{fold}.pth"
        return os.path.join(settings.CHECKPOINTS_DIR, filename)

    def _load_model(self, experiment, fold):
        """Load a single model for a given experiment and fold."""
        cache_key = f"{experiment}_fold{fold}"

        if cache_key in self.models_cache:
            return self.models_cache[cache_key]

        # Create model instance
        if experiment == 'dual':
            model = Compact3DNet()
        elif experiment == 'siamese':
            model = Siamese3DCNN()
        elif experiment == 'resnet18':
            model = Coronal_CNN_Only_AD()
        else:
            raise ValueError(f"Unknown experiment: {experiment}")

        # Load weights if available
        checkpoint_path = self._get_checkpoint_path(experiment, fold)

        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print(f"Loaded checkpoint: {checkpoint_path}")
        else:
            print(f"Warning: Checkpoint not found: {checkpoint_path}")
            print("Using randomly initialized model (placeholder)")

        model = model.to(self.device)
        model.eval()

        self.models_cache[cache_key] = model
        return model

    def load_ensemble(self, experiment, folds=None):
        """Load ensemble of models for an experiment."""
        config = settings.EXPERIMENTS[experiment]
        num_folds = config['num_folds']

        if folds is None:
            folds = range(1, num_folds + 1)

        models = []
        for fold in folds:
            model = self._load_model(experiment, fold)
            models.append(model)

        return models

    def predict_dual(self, t0_path, t12_path, generate_report=True):
        """
        Run prediction for Dual (Compact3DNet) experiment.

        Returns:
            dict with prediction, confidence, gradcam images, enhanced visuals, and clinical report
        """
        # Load ensemble
        models = self.load_ensemble('dual')

        # Preprocess
        input_tensor, volumes = preprocess_nifti_dual(
            t0_path, t12_path, device=self.device
        )

        # Ensemble prediction with individual probabilities for uncertainty
        probs = []
        for model in models:
            with torch.no_grad():
                logits = model(input_tensor)
                prob = torch.sigmoid(logits).item()
                probs.append(prob)

        avg_prob = np.mean(probs)
        prediction = 'pMCI' if avg_prob > 0.5 else 'sMCI'
        confidence = avg_prob if prediction == 'pMCI' else 1 - avg_prob

        # Compute uncertainty metrics
        uncertainty_metrics = compute_ensemble_uncertainty(probs)

        # Generate Grad-CAM++ for both timepoints
        heatmaps = {}

        # T0 heatmap
        model = models[0]
        target_layer = model.get_target_layer()
        gradcam = GradCAMPlusPlus3D(model, target_layer)
        input_tensor.requires_grad = True
        heatmap_combined = gradcam.generate(input_tensor)

        # For dual model, we use the same heatmap for both (model sees both channels)
        # but we can create separate visualization contexts
        heatmaps['t0'] = heatmap_combined
        heatmaps['t12'] = heatmap_combined

        # Basic visualizations (backward compatible)
        gradcam_images = create_visualization(
            volumes['t12'], heatmap_combined, title='T12 Scan'
        )

        # Enhanced multi-slice visualizations
        enhanced_visuals = {}
        try:
            # Multi-slice panel for each timepoint
            enhanced_visuals['t0_multi_slice'] = create_multi_slice_panel(
                volumes['t0'], heatmaps['t0'], 'Baseline (T0)', num_slices=5
            )
            enhanced_visuals['t12_multi_slice'] = create_multi_slice_panel(
                volumes['t12'], heatmaps['t12'], 'Follow-up (T12)', num_slices=5
            )

            # Temporal progression panel
            enhanced_visuals['temporal_progression'] = create_temporal_progression_panel(
                volumes, heatmaps, ['Baseline (T0)', 'Follow-up (T12)'], num_slices=5
            )

            # Difference map
            enhanced_visuals['difference_map'] = create_difference_map(
                volumes['t0'], volumes['t12'],
                heatmaps['t0'], heatmaps['t12'],
                'Baseline (T0)', 'Follow-up (T12)'
            )

            # Uncertainty visualization
            enhanced_visuals['uncertainty'] = create_uncertainty_visualization(uncertainty_metrics)

        except Exception as e:
            import traceback
            print(f"Warning: Enhanced visualization failed: {e}")
            traceback.print_exc()

        # Generate clinical report
        clinical_report = None
        if generate_report:
            try:
                interpretation_data = get_clinical_interpretation_data(
                    volumes, heatmaps, prediction, confidence, uncertainty_metrics
                )
                clinical_report = report_generator.generate_report(
                    interpretation_data, 'dual', use_llm=True
                )
            except Exception as e:
                print(f"Warning: Report generation failed: {e}")

        return {
            'prediction': prediction,
            'confidence': float(confidence),
            'probability': float(avg_prob),
            'gradcam_images': gradcam_images,
            'enhanced_visuals': enhanced_visuals,
            'uncertainty_metrics': uncertainty_metrics,
            'clinical_report': clinical_report
        }

    def predict_siamese(self, t0_path, t12_path, generate_report=True):
        """
        Run prediction for Siamese experiment.

        Returns:
            dict with prediction, confidence, gradcam images, enhanced visuals, and clinical report
        """
        models = self.load_ensemble('siamese')

        # Preprocess
        t0_tensor, t12_tensor, volumes = preprocess_nifti_siamese(
            t0_path, t12_path, device=self.device
        )

        # Ensemble prediction with individual probabilities
        probs = []
        for model in models:
            with torch.no_grad():
                logits = model(t0_tensor, t12_tensor)
                prob = torch.sigmoid(logits).item()
                probs.append(prob)

        avg_prob = np.mean(probs)
        prediction = 'pMCI' if avg_prob > 0.5 else 'sMCI'
        confidence = avg_prob if prediction == 'pMCI' else 1 - avg_prob
        target_class = 1 if avg_prob > 0.5 else 0

        # Compute uncertainty metrics
        uncertainty_metrics = compute_ensemble_uncertainty(probs)

        # Use a single model for Siamese Grad-CAM (generates separate T0/T12 heatmaps)
        model = models[0]
        target_layer = model.get_target_layer()
        gradcam = GradCAMPlusPlusSiamese(model, target_layer)
        try:
            heatmaps = gradcam.generate_temporal(t0_tensor, t12_tensor, target_class=target_class)
        finally:
            gradcam.remove_hooks()

        # Basic temporal visualizations (backward compatible)
        gradcam_images = create_temporal_visualization(
            volumes, heatmaps, ['T0 (Baseline)', 'T12 (Follow-up)']
        )

        # Enhanced multi-slice visualizations
        enhanced_visuals = {}
        try:
            # Multi-slice panel for each timepoint
            enhanced_visuals['t0_multi_slice'] = create_multi_slice_panel(
                volumes['t0'], heatmaps['t0'], 'Baseline (T0)', num_slices=5
            )
            enhanced_visuals['t12_multi_slice'] = create_multi_slice_panel(
                volumes['t12'], heatmaps['t12'], 'Follow-up (T12)', num_slices=5
            )

            # Temporal progression panel
            enhanced_visuals['temporal_progression'] = create_temporal_progression_panel(
                volumes, heatmaps, ['Baseline (T0)', 'Follow-up (T12)'], num_slices=4
            )

            # Difference map (shows where attention increased over time)
            enhanced_visuals['difference_map'] = create_difference_map(
                volumes['t0'], volumes['t12'],
                heatmaps['t0'], heatmaps['t12'],
                'Baseline (T0)', 'Follow-up (T12)'
            )

            # Uncertainty visualization
            enhanced_visuals['uncertainty'] = create_uncertainty_visualization(uncertainty_metrics)

        except Exception as e:
            import traceback
            print(f"Warning: Enhanced visualization failed: {e}")
            traceback.print_exc()

        # Generate clinical report
        clinical_report = None
        if generate_report:
            try:
                interpretation_data = get_clinical_interpretation_data(
                    volumes, heatmaps, prediction, confidence, uncertainty_metrics
                )
                clinical_report = report_generator.generate_report(
                    interpretation_data, 'siamese', use_llm=True
                )
            except Exception as e:
                print(f"Warning: Report generation failed: {e}")

        return {
            'prediction': prediction,
            'confidence': float(confidence),
            'probability': float(avg_prob),
            'gradcam_images': gradcam_images,
            'enhanced_visuals': enhanced_visuals,
            'uncertainty_metrics': uncertainty_metrics,
            'clinical_report': clinical_report
        }

    def predict_resnet(self, t0_path, t1_path, t2_path, generate_report=True):
        """
        Run prediction for ResNet18 experiment.

        Returns:
            dict with prediction, confidence, gradcam images, enhanced visuals, and clinical report
        """
        models = self.load_ensemble('resnet18')

        # Preprocess
        batch, slices_data = preprocess_nifti_resnet(
            t0_path, t1_path, t2_path, device=self.device
        )

        # Ensemble prediction with individual probabilities
        probs = []
        for model in models:
            with torch.no_grad():
                logits = model(batch)
                prob = torch.softmax(logits, dim=1)[0, 1].item()  # pMCI probability
                probs.append(prob)

        avg_prob = np.mean(probs)
        prediction = 'pMCI' if avg_prob > 0.5 else 'sMCI'
        confidence = avg_prob if prediction == 'pMCI' else 1 - avg_prob
        target_class = 1 if avg_prob > 0.5 else 0

        # Compute uncertainty metrics
        uncertainty_metrics = compute_ensemble_uncertainty(probs)

        # Ensemble Grad-CAM for ResNet18: average per-slice heatmaps/scores
        _, _, num_slices, _, _, _ = batch['coronal'].shape
        total_slice_slots = 3 * num_slices  # T0/T1/T2 times slice count
        aggregated = {}

        for model in models:
            gradcam = GradCAMPlusPlusResNet18(model)
            try:
                heatmap_data, _ = gradcam.generate_for_batch(
                    batch,
                    target_class=target_class,
                    top_k=total_slice_slots,
                )

                for slice_data in heatmap_data['top_slices']:
                    key = (slice_data['timepoint'], slice_data['slice_idx'])
                    if key not in aggregated:
                        aggregated[key] = {
                            'timepoint': slice_data['timepoint'],
                            'slice_idx': slice_data['slice_idx'],
                            'slice': slice_data['slice'],
                            'heatmap_sum': np.array(slice_data['heatmap'], dtype=np.float32),
                            'score_sum': float(slice_data['attention_score']),
                            'count': 1,
                        }
                    else:
                        aggregated[key]['heatmap_sum'] += slice_data['heatmap']
                        aggregated[key]['score_sum'] += float(slice_data['attention_score'])
                        aggregated[key]['count'] += 1
            finally:
                gradcam.remove_hooks()

        averaged_slices = []
        for data in aggregated.values():
            count = max(1, data['count'])
            averaged_slices.append({
                'timepoint': data['timepoint'],
                'slice_idx': data['slice_idx'],
                'slice': data['slice'],
                'heatmap': data['heatmap_sum'] / count,
                'attention_score': data['score_sum'] / count,
            })

        averaged_slices.sort(key=lambda x: x['attention_score'], reverse=True)
        top_slices = averaged_slices[:10]

        # Create basic visualizations for ensemble top slices (backward compatible)
        gradcam_images = {'top_slices': []}
        for slice_data in top_slices:
            vis = create_visualization_2d(
                slice_data['slice'],
                slice_data['heatmap'],
                title=f"{slice_data['timepoint']} Slice {slice_data['slice_idx']}"
            )
            gradcam_images['top_slices'].append({
                'view': f"{slice_data['timepoint']}",
                'slice_idx': slice_data['slice_idx'],
                'attention_score': float(slice_data['attention_score']),
                'original': vis['original'],
                'overlay': vis['overlay']
            })

        # Enhanced visualizations for ResNet18 (timepoint-based)
        enhanced_visuals = {}
        try:
            # Group slices by timepoint for multi-timepoint visualization
            timepoint_slices = {'T0': [], 'T1': [], 'T2': []}
            for slice_data in averaged_slices:
                tp = slice_data['timepoint']
                if tp in timepoint_slices:
                    timepoint_slices[tp].append(slice_data)

            # Create timepoint comparison panels
            for tp, slices in timepoint_slices.items():
                if slices:
                    # Sort by attention and take top 5
                    top_tp_slices = sorted(slices, key=lambda x: x['attention_score'], reverse=True)[:5]
                    enhanced_visuals[f'{tp}_top_slices'] = self._create_resnet_slice_panel(top_tp_slices, tp)

            # Create temporal comparison (returns dict with 'top_attention' and 'same_position')
            temporal_comparisons = self._create_resnet_temporal_comparison(timepoint_slices)
            enhanced_visuals['temporal_comparison'] = temporal_comparisons.get('top_attention')
            enhanced_visuals['temporal_same_position'] = temporal_comparisons.get('same_position')

            # Uncertainty visualization
            enhanced_visuals['uncertainty'] = create_uncertainty_visualization(uncertainty_metrics)

        except Exception as e:
            print(f"Warning: Enhanced visualization failed: {e}")

        # Generate clinical report (for ResNet, we need to create pseudo-volumes from slices)
        clinical_report = None
        if generate_report:
            try:
                # Create interpretation data from slice-based analysis
                interpretation_data = self._get_resnet_interpretation_data(
                    averaged_slices, prediction, confidence, uncertainty_metrics
                )
                clinical_report = report_generator.generate_report(
                    interpretation_data, 'resnet18', use_llm=True
                )
            except Exception as e:
                print(f"Warning: Report generation failed: {e}")

        return {
            'prediction': prediction,
            'confidence': float(confidence),
            'probability': float(avg_prob),
            'gradcam_images': gradcam_images,
            'enhanced_visuals': enhanced_visuals,
            'uncertainty_metrics': uncertainty_metrics,
            'clinical_report': clinical_report
        }

    def _create_resnet_slice_panel(self, slices_data, timepoint_name):
        """Create a panel showing top attention slices for a timepoint."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import io
        import base64

        num_slices = len(slices_data)
        if num_slices == 0:
            return None

        fig, axes = plt.subplots(2, num_slices, figsize=(4 * num_slices, 8))
        if num_slices == 1:
            axes = axes.reshape(2, 1)

        for col, slice_data in enumerate(slices_data):
            # Original
            axes[0, col].imshow(slice_data['slice'], cmap='gray')
            axes[0, col].set_title(f"Slice {slice_data['slice_idx']}\nScore: {slice_data['attention_score']:.3f}")
            axes[0, col].axis('off')

            # Overlay
            axes[1, col].imshow(slice_data['slice'], cmap='gray')
            import scipy.ndimage
            heatmap = slice_data['heatmap']
            if heatmap.shape != slice_data['slice'].shape:
                zoom = [s / h for s, h in zip(slice_data['slice'].shape, heatmap.shape)]
                heatmap = scipy.ndimage.zoom(heatmap, zoom, order=1)
            masked = np.ma.masked_where(heatmap < 0.1, heatmap)
            axes[1, col].imshow(masked, cmap='jet', alpha=0.6, vmin=0, vmax=1)
            axes[1, col].axis('off')

        fig.suptitle(f'{timepoint_name} - Top Attention Slices', fontsize=14, fontweight='bold')
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
        buf.seek(0)
        result = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)

        return result

    def _create_resnet_temporal_comparison(self, timepoint_slices):
        """
        Create temporal comparison panels for ResNet18.
        Returns a dict with two visualizations:
        - 'top_attention': Shows highest attention slice from each timepoint (may be different positions)
        - 'same_position': Shows the same slice position across all timepoints for direct comparison
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import io
        import base64
        import scipy.ndimage

        results = {}
        timepoints = ['T0', 'T1', 'T2']

        # 1. Top Attention Comparison (existing behavior)
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))

        for col, tp in enumerate(timepoints):
            slices = timepoint_slices.get(tp, [])
            if slices:
                top_slice = max(slices, key=lambda x: x['attention_score'])

                axes[0, col].imshow(top_slice['slice'], cmap='gray')
                axes[0, col].set_title(f'{tp}\nSlice {top_slice["slice_idx"]}')
                axes[0, col].axis('off')

                axes[1, col].imshow(top_slice['slice'], cmap='gray')
                heatmap = top_slice['heatmap']
                if heatmap.shape != top_slice['slice'].shape:
                    zoom = [s / h for s, h in zip(top_slice['slice'].shape, heatmap.shape)]
                    heatmap = scipy.ndimage.zoom(heatmap, zoom, order=1)
                masked = np.ma.masked_where(heatmap < 0.1, heatmap)
                axes[1, col].imshow(masked, cmap='jet', alpha=0.6, vmin=0, vmax=1)
                axes[1, col].set_title(f'Attention: {top_slice["attention_score"]:.3f}')
                axes[1, col].axis('off')
            else:
                axes[0, col].axis('off')
                axes[1, col].axis('off')

        fig.suptitle('Top Attention Slices (Different Positions per Timepoint)',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
        buf.seek(0)
        results['top_attention'] = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)

        # 2. Same Position Comparison (for direct anatomical comparison)
        # Find the slice index with highest total attention across all timepoints
        slice_scores = {}
        for tp in timepoints:
            for s in timepoint_slices.get(tp, []):
                idx = s['slice_idx']
                if idx not in slice_scores:
                    slice_scores[idx] = {'total': 0, 'count': 0}
                slice_scores[idx]['total'] += s['attention_score']
                slice_scores[idx]['count'] += 1

        # Get the slice index with highest average attention
        best_idx = None
        best_avg = 0
        for idx, scores in slice_scores.items():
            if scores['count'] == 3:  # Present in all timepoints
                avg = scores['total'] / 3
                if avg > best_avg:
                    best_avg = avg
                    best_idx = idx

        # Fallback to middle slice (index 20 for 40 slices)
        if best_idx is None:
            all_indices = list(slice_scores.keys())
            if all_indices:
                best_idx = all_indices[len(all_indices) // 2]
            else:
                best_idx = 20

        # Create same-position comparison
        fig2, axes2 = plt.subplots(2, 3, figsize=(12, 8))

        for col, tp in enumerate(timepoints):
            slices = timepoint_slices.get(tp, [])
            matching = [s for s in slices if s['slice_idx'] == best_idx]

            if matching:
                slice_data = matching[0]

                axes2[0, col].imshow(slice_data['slice'], cmap='gray')
                axes2[0, col].set_title(f'{tp} - Slice {best_idx}')
                axes2[0, col].axis('off')

                axes2[1, col].imshow(slice_data['slice'], cmap='gray')
                heatmap = slice_data['heatmap']
                if heatmap.shape != slice_data['slice'].shape:
                    zoom = [s / h for s, h in zip(slice_data['slice'].shape, heatmap.shape)]
                    heatmap = scipy.ndimage.zoom(heatmap, zoom, order=1)
                masked = np.ma.masked_where(heatmap < 0.1, heatmap)
                axes2[1, col].imshow(masked, cmap='jet', alpha=0.6, vmin=0, vmax=1)
                axes2[1, col].set_title(f'Attention: {slice_data["attention_score"]:.3f}')
                axes2[1, col].axis('off')
            else:
                axes2[0, col].set_title(f'{tp} - Slice {best_idx}\n(Not available)')
                axes2[0, col].axis('off')
                axes2[1, col].axis('off')

        fig2.suptitle(f'Same Anatomical Position (Slice {best_idx}) Across Timepoints',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()

        buf2 = io.BytesIO()
        fig2.savefig(buf2, format='png', bbox_inches='tight', dpi=120)
        buf2.seek(0)
        results['same_position'] = base64.b64encode(buf2.read()).decode('utf-8')
        plt.close(fig2)

        return results

    def _get_resnet_interpretation_data(self, slices_data, prediction, confidence, uncertainty):
        """Generate interpretation data for ResNet18 from slice analysis."""
        # Group slices by timepoint
        timepoint_data = {'t0': [], 't1': [], 't2': []}

        for slice_data in slices_data:
            tp_key = slice_data['timepoint'].lower()
            if tp_key in timepoint_data:
                timepoint_data[tp_key].append({
                    'region': f"Coronal Slice {slice_data['slice_idx']}",
                    'mean_activation': float(slice_data['attention_score']),
                    'max_activation': float(slice_data['attention_score']),
                    'activated_fraction': float(slice_data['attention_score'])
                })

        # Compute temporal changes from T0 to T2
        temporal_changes = {}
        t0_scores = {s['slice_idx']: s['attention_score'] for s in slices_data if s['timepoint'] == 'T0'}
        t2_scores = {s['slice_idx']: s['attention_score'] for s in slices_data if s['timepoint'] == 'T2'}

        for idx in set(t0_scores.keys()) & set(t2_scores.keys()):
            change = t2_scores[idx] - t0_scores[idx]
            if abs(change) > 0.05:
                temporal_changes[f'Coronal Slice {idx}'] = {
                    'baseline_activation': t0_scores[idx],
                    'followup_activation': t2_scores[idx],
                    'change': change,
                    'direction': 'increased' if change > 0 else 'decreased'
                }

        return {
            'prediction': prediction,
            'confidence': confidence,
            'highlighted_regions': timepoint_data,
            'temporal_changes': temporal_changes,
            'uncertainty': uncertainty
        }


# Global service instance
prediction_service = PredictionService()
