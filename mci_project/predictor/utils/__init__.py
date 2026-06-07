"""
Utilities package for MCI predictor.
"""
from .gradcam import (
    GradCAMPlusPlus3D,
    GradCAMPlusPlus2D,
    GradCAMPlusPlusResNet18,
    GradCAMPlusPlusSiamese,
    create_visualization,
    create_visualization_2d,
    create_temporal_visualization,
)
from .preprocessing import preprocess_nifti_dual, preprocess_nifti_siamese, preprocess_nifti_resnet
from .enhanced_visualization import (
    create_multi_slice_panel,
    create_temporal_progression_panel,
    create_difference_map,
    create_comprehensive_visualization,
    compute_ensemble_uncertainty,
    get_clinical_interpretation_data,
    identify_highlighted_regions,
    create_uncertainty_visualization,
)
from .report_generator import ClinicalReportGenerator, report_generator

__all__ = [
    'GradCAMPlusPlus3D',
    'GradCAMPlusPlus2D',
    'GradCAMPlusPlusResNet18',
    'GradCAMPlusPlusSiamese',
    'create_visualization',
    'create_visualization_2d',
    'create_temporal_visualization',
    'preprocess_nifti_dual',
    'preprocess_nifti_siamese',
    'preprocess_nifti_resnet',
    # Enhanced visualization
    'create_multi_slice_panel',
    'create_temporal_progression_panel',
    'create_difference_map',
    'create_comprehensive_visualization',
    'compute_ensemble_uncertainty',
    'get_clinical_interpretation_data',
    'identify_highlighted_regions',
    'create_uncertainty_visualization',
    # Report generation
    'ClinicalReportGenerator',
    'report_generator',
]
