"""
Enhanced multi-slice temporal visualization for MRI analysis.
Simplified and robust implementation.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.ndimage
import io
import base64
from typing import Dict, List, Tuple, Optional


BRAIN_REGIONS = {
    'Hippocampus': {'sagittal': (40, 60), 'coronal': (35, 55), 'axial': (25, 45)},
    'Temporal Lobe': {'sagittal': (30, 70), 'coronal': (20, 50), 'axial': (20, 50)},
    'Frontal Lobe': {'sagittal': (30, 70), 'coronal': (60, 90), 'axial': (40, 70)},
    'Parietal Lobe': {'sagittal': (30, 70), 'coronal': (40, 70), 'axial': (50, 80)},
    'Entorhinal Cortex': {'sagittal': (35, 55), 'coronal': (25, 45), 'axial': (20, 40)},
    'Posterior Cingulate': {'sagittal': (40, 55), 'coronal': (45, 65), 'axial': (45, 65)},
}


def _fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100, facecolor='white')
    buf.seek(0)
    result = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return result


def _upsample_heatmap(heatmap: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Upsample heatmap to match volume dimensions."""
    if heatmap.shape == target_shape:
        return heatmap

    zoom_factors = [t / h for t, h in zip(target_shape, heatmap.shape)]
    upsampled = scipy.ndimage.zoom(heatmap, zoom_factors, order=1)

    # Threshold and normalize
    threshold = 0.3
    positive_vals = upsampled[upsampled > 0]
    if positive_vals.size > 0:
        adaptive_thresh = max(threshold, float(np.percentile(positive_vals, 50)))
        upsampled = np.where(upsampled > adaptive_thresh, upsampled, 0)

    if upsampled.max() > 0:
        upsampled = upsampled / upsampled.max()

    return upsampled


def _get_slices(dim_size: int, num_slices: int) -> List[int]:
    """Get evenly spaced slice indices from central region."""
    start = int(dim_size * 0.25)
    end = int(dim_size * 0.75)
    if num_slices == 1:
        return [dim_size // 2]
    step = max(1, (end - start) // (num_slices - 1))
    return [min(start + i * step, dim_size - 1) for i in range(num_slices)]


def _extract_slice(volume: np.ndarray, axis: int, idx: int) -> np.ndarray:
    """Extract 2D slice from 3D volume."""
    idx = max(0, min(idx, volume.shape[axis] - 1))
    if axis == 0:
        return np.rot90(volume[idx, :, :])
    elif axis == 1:
        return np.rot90(volume[:, idx, :])
    else:
        return np.rot90(volume[:, :, idx])


def create_multi_slice_panel(
    volume: np.ndarray,
    heatmap: np.ndarray,
    timepoint_label: str,
    num_slices: int = 5
) -> str:
    """Create multi-slice visualization for one timepoint."""
    try:
        heatmap_up = _upsample_heatmap(heatmap, volume.shape)

        fig, axes = plt.subplots(3, num_slices, figsize=(num_slices * 2.5, 8))
        axis_names = ['Sagittal', 'Coronal', 'Axial']

        for row, (axis_name, axis_dim) in enumerate(zip(axis_names, [0, 1, 2])):
            slice_indices = _get_slices(volume.shape[axis_dim], num_slices)

            for col, slice_idx in enumerate(slice_indices):
                vol_slice = _extract_slice(volume, axis_dim, slice_idx)
                heat_slice = _extract_slice(heatmap_up, axis_dim, slice_idx)

                ax = axes[row, col]
                ax.imshow(vol_slice, cmap='gray')

                # Overlay heatmap
                masked = np.ma.masked_where(heat_slice < 0.1, heat_slice)
                ax.imshow(masked, cmap='jet', alpha=0.5, vmin=0, vmax=1)
                ax.axis('off')

                if col == 0:
                    ax.set_ylabel(axis_name, fontsize=9)
                if row == 0:
                    ax.set_title(f'{slice_idx}', fontsize=8)

        fig.suptitle(f'{timepoint_label}', fontsize=12, fontweight='bold')
        plt.tight_layout()
        return _fig_to_base64(fig)

    except Exception as e:
        print(f"Error in create_multi_slice_panel: {e}")
        raise


def create_temporal_progression_panel(
    volumes: Dict[str, np.ndarray],
    heatmaps: Dict[str, np.ndarray],
    timepoint_names: List[str],
    num_slices: int = 4
) -> str:
    """Create temporal progression panel showing slices across timepoints."""
    try:
        timepoint_keys = list(volumes.keys())
        num_tp = len(timepoint_keys)

        # Smaller figure for efficiency
        fig, axes = plt.subplots(3, num_slices * num_tp, figsize=(num_slices * num_tp * 2, 7))

        # Upsample heatmaps
        heatmaps_up = {}
        for key in timepoint_keys:
            heatmaps_up[key] = _upsample_heatmap(heatmaps[key], volumes[key].shape)

        ref_volume = volumes[timepoint_keys[0]]
        axis_names = ['Sagittal', 'Coronal', 'Axial']

        for row, (axis_name, axis_dim) in enumerate(zip(axis_names, [0, 1, 2])):
            slice_indices = _get_slices(ref_volume.shape[axis_dim], num_slices)

            for tp_idx, (tp_key, tp_name) in enumerate(zip(timepoint_keys, timepoint_names)):
                volume = volumes[tp_key]
                heatmap_up = heatmaps_up[tp_key]

                for s_idx, slice_idx in enumerate(slice_indices):
                    col = tp_idx * num_slices + s_idx

                    vol_slice = _extract_slice(volume, axis_dim, slice_idx)
                    heat_slice = _extract_slice(heatmap_up, axis_dim, slice_idx)

                    ax = axes[row, col]
                    ax.imshow(vol_slice, cmap='gray')
                    masked = np.ma.masked_where(heat_slice < 0.1, heat_slice)
                    ax.imshow(masked, cmap='jet', alpha=0.5, vmin=0, vmax=1)
                    ax.axis('off')

                    if row == 0 and s_idx == num_slices // 2:
                        ax.set_title(tp_name, fontsize=10, fontweight='bold')
                    if col == 0:
                        ax.set_ylabel(axis_name, fontsize=9)

        fig.suptitle('Temporal Progression', fontsize=12, fontweight='bold')
        plt.tight_layout()
        return _fig_to_base64(fig)

    except Exception as e:
        print(f"Error in create_temporal_progression_panel: {e}")
        raise


def create_difference_map(
    volume_t0: np.ndarray,
    volume_t1: np.ndarray,
    heatmap_t0: np.ndarray,
    heatmap_t1: np.ndarray,
    label_t0: str = "Baseline",
    label_t1: str = "Follow-up"
) -> str:
    """Create difference map showing changes between timepoints."""
    try:
        heatmap_t0_up = _upsample_heatmap(heatmap_t0, volume_t0.shape)
        heatmap_t1_up = _upsample_heatmap(heatmap_t1, volume_t1.shape)

        # Compute difference (where attention increased)
        diff = heatmap_t1_up - heatmap_t0_up
        diff_positive = np.clip(diff, 0, None)
        if diff_positive.max() > 0:
            diff_positive = diff_positive / diff_positive.max()

        fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        axis_names = ['Sagittal', 'Coronal', 'Axial']
        row_labels = [label_t0, label_t1, 'Change']

        for col, (axis_name, axis_dim) in enumerate(zip(axis_names, [0, 1, 2])):
            mid_idx = volume_t0.shape[axis_dim] // 2

            # Baseline
            vol_t0_slice = _extract_slice(volume_t0, axis_dim, mid_idx)
            heat_t0_slice = _extract_slice(heatmap_t0_up, axis_dim, mid_idx)

            ax0 = axes[0, col]
            ax0.imshow(vol_t0_slice, cmap='gray')
            masked = np.ma.masked_where(heat_t0_slice < 0.1, heat_t0_slice)
            ax0.imshow(masked, cmap='jet', alpha=0.5, vmin=0, vmax=1)
            ax0.axis('off')
            ax0.set_title(axis_name, fontsize=10, fontweight='bold')
            if col == 0:
                ax0.set_ylabel(row_labels[0], fontsize=9)

            # Follow-up
            vol_t1_slice = _extract_slice(volume_t1, axis_dim, mid_idx)
            heat_t1_slice = _extract_slice(heatmap_t1_up, axis_dim, mid_idx)

            ax1 = axes[1, col]
            ax1.imshow(vol_t1_slice, cmap='gray')
            masked = np.ma.masked_where(heat_t1_slice < 0.1, heat_t1_slice)
            ax1.imshow(masked, cmap='jet', alpha=0.5, vmin=0, vmax=1)
            ax1.axis('off')
            if col == 0:
                ax1.set_ylabel(row_labels[1], fontsize=9)

            # Difference
            diff_slice = _extract_slice(diff_positive, axis_dim, mid_idx)

            ax2 = axes[2, col]
            ax2.imshow(vol_t1_slice, cmap='gray')
            masked_diff = np.ma.masked_where(diff_slice < 0.15, diff_slice)
            ax2.imshow(masked_diff, cmap='hot', alpha=0.6, vmin=0, vmax=1)
            ax2.axis('off')
            if col == 0:
                ax2.set_ylabel(row_labels[2], fontsize=9)

        fig.suptitle('Change Analysis (Increased Attention)', fontsize=12, fontweight='bold')
        plt.tight_layout()
        return _fig_to_base64(fig)

    except Exception as e:
        print(f"Error in create_difference_map: {e}")
        raise


def compute_ensemble_uncertainty(probabilities: List[float]) -> Dict[str, float]:
    """Compute uncertainty metrics from ensemble predictions."""
    probs = np.array(probabilities)

    mean_prob = float(np.mean(probs))
    std_prob = float(np.std(probs))

    # Consensus ratio
    prediction = 1 if mean_prob > 0.5 else 0
    individual_preds = (probs > 0.5).astype(int)
    consensus_ratio = float(np.mean(individual_preds == prediction))

    # Calibrated confidence (distance from decision boundary)
    calibrated_conf = float(abs(mean_prob - 0.5) * 2)

    # Reliability score
    reliability = consensus_ratio * 0.4 + calibrated_conf * 0.3 + (1 - min(std_prob, 1)) * 0.3

    return {
        'mean_probability': round(mean_prob, 4),
        'std_probability': round(std_prob, 4),
        'consensus_ratio': round(consensus_ratio, 4),
        'calibrated_confidence': round(calibrated_conf, 4),
        'reliability_score': round(reliability, 4),
        'individual_predictions': [round(p, 4) for p in probs.tolist()]
    }


def create_uncertainty_visualization(uncertainty: Dict) -> str:
    """Create uncertainty visualization."""
    try:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

        probs = uncertainty['individual_predictions']

        # Individual predictions
        ax1 = axes[0]
        colors = ['#e74c3c' if p > 0.5 else '#27ae60' for p in probs]
        ax1.bar(range(len(probs)), probs, color=colors)
        ax1.axhline(y=0.5, color='gray', linestyle='--', linewidth=1.5)
        ax1.set_xlabel('Model Fold')
        ax1.set_ylabel('pMCI Probability')
        ax1.set_title('Individual Predictions')
        ax1.set_ylim(0, 1)
        ax1.set_xticks(range(len(probs)))

        # Consensus
        ax2 = axes[1]
        consensus = uncertainty['consensus_ratio']
        ax2.pie([consensus, 1 - consensus], colors=['#27ae60', '#e0e0e0'],
                startangle=90, wedgeprops={'width': 0.4})
        ax2.set_title(f'Consensus: {consensus * 100:.0f}%')

        # Reliability
        ax3 = axes[2]
        reliability = uncertainty['reliability_score']
        color = '#27ae60' if reliability > 0.7 else '#f39c12' if reliability > 0.5 else '#e74c3c'
        ax3.barh(['Reliability'], [reliability], color=color, height=0.3)
        ax3.set_xlim(0, 1)
        ax3.set_title(f'Reliability: {reliability:.2f}')
        ax3.axvline(x=0.7, color='#27ae60', linestyle='--', alpha=0.5)
        ax3.axvline(x=0.5, color='#f39c12', linestyle='--', alpha=0.5)

        plt.tight_layout()
        return _fig_to_base64(fig)

    except Exception as e:
        print(f"Error in create_uncertainty_visualization: {e}")
        raise


def identify_highlighted_regions(
    heatmap: np.ndarray,
    volume_shape: tuple,
    threshold: float = 0.4
) -> List[Dict]:
    """Identify brain regions highlighted in the heatmap."""
    heatmap_up = _upsample_heatmap(heatmap, volume_shape)

    regions = []
    for region_name, bounds in BRAIN_REGIONS.items():
        sag = bounds['sagittal']
        cor = bounds['coronal']
        ax = bounds['axial']

        # Normalize ranges
        s_idx = (int(sag[0] * volume_shape[0] / 100), int(sag[1] * volume_shape[0] / 100))
        c_idx = (int(cor[0] * volume_shape[1] / 100), int(cor[1] * volume_shape[1] / 100))
        a_idx = (int(ax[0] * volume_shape[2] / 100), int(ax[1] * volume_shape[2] / 100))

        region_heat = heatmap_up[s_idx[0]:s_idx[1], c_idx[0]:c_idx[1], a_idx[0]:a_idx[1]]

        if region_heat.size > 0:
            mean_act = float(np.mean(region_heat))
            max_act = float(np.max(region_heat))
            frac = float(np.sum(region_heat > threshold) / region_heat.size)

            if mean_act > 0.1 or max_act > 0.3:
                regions.append({
                    'region': region_name,
                    'mean_activation': round(mean_act, 3),
                    'max_activation': round(max_act, 3),
                    'activated_fraction': round(frac, 3)
                })

    regions.sort(key=lambda x: x['mean_activation'], reverse=True)
    return regions


def get_clinical_interpretation_data(
    volumes: Dict[str, np.ndarray],
    heatmaps: Dict[str, np.ndarray],
    prediction: str,
    confidence: float,
    uncertainty: Optional[Dict] = None
) -> Dict:
    """Gather data for clinical report generation."""
    data = {
        'prediction': prediction,
        'confidence': confidence,
        'highlighted_regions': {},
        'temporal_changes': {}
    }

    # Identify regions per timepoint
    for key, vol in volumes.items():
        if key in heatmaps:
            regions = identify_highlighted_regions(heatmaps[key], vol.shape)
            data['highlighted_regions'][key] = regions

    # Temporal changes
    keys = list(volumes.keys())
    if len(keys) > 1:
        first_key, last_key = keys[0], keys[-1]
        first_regions = {r['region']: r for r in data['highlighted_regions'].get(first_key, [])}
        last_regions = {r['region']: r for r in data['highlighted_regions'].get(last_key, [])}

        for region in set(first_regions.keys()) | set(last_regions.keys()):
            first_act = first_regions.get(region, {}).get('mean_activation', 0)
            last_act = last_regions.get(region, {}).get('mean_activation', 0)
            change = last_act - first_act

            if abs(change) > 0.05:
                data['temporal_changes'][region] = {
                    'baseline_activation': first_act,
                    'followup_activation': last_act,
                    'change': round(change, 3),
                    'direction': 'increased' if change > 0 else 'decreased'
                }

    if uncertainty:
        data['uncertainty'] = uncertainty

    return data


def create_comprehensive_visualization(
    volumes: Dict[str, np.ndarray],
    heatmaps: Dict[str, np.ndarray],
    timepoint_names: List[str],
    uncertainty_metrics: Optional[Dict] = None,
    num_slices: int = 4
) -> Dict[str, str]:
    """Create comprehensive set of visualizations."""
    result = {}
    keys = list(volumes.keys())

    # Multi-slice for each timepoint
    for key, name in zip(keys, timepoint_names):
        try:
            result[f'multi_slice_{key}'] = create_multi_slice_panel(
                volumes[key], heatmaps[key], name, num_slices
            )
        except Exception as e:
            print(f"Error creating multi_slice_{key}: {e}")

    # Temporal progression
    if len(keys) > 1:
        try:
            result['temporal_progression'] = create_temporal_progression_panel(
                volumes, heatmaps, timepoint_names, num_slices
            )
        except Exception as e:
            print(f"Error creating temporal_progression: {e}")

        try:
            result['difference_map'] = create_difference_map(
                volumes[keys[0]], volumes[keys[-1]],
                heatmaps[keys[0]], heatmaps[keys[-1]],
                timepoint_names[0], timepoint_names[-1]
            )
        except Exception as e:
            print(f"Error creating difference_map: {e}")

    # Uncertainty
    if uncertainty_metrics:
        try:
            result['uncertainty'] = create_uncertainty_visualization(uncertainty_metrics)
        except Exception as e:
            print(f"Error creating uncertainty: {e}")

    return result
