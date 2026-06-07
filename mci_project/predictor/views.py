"""
Django views for MCI Predictor.
"""
import os
import json
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
from django.core.files.storage import FileSystemStorage

from .services import prediction_service
from .utils.report_generator import report_generator


def index(request):
    """Render the main page."""
    experiments = settings.EXPERIMENTS
    return render(request, 'predictor/index.html', {
        'experiments': experiments
    })


def get_experiments(request):
    """API endpoint to get available experiments."""
    return JsonResponse({
        'experiments': settings.EXPERIMENTS
    })


@csrf_exempt
@require_http_methods(["POST"])
def predict(request):
    """
    API endpoint for prediction.

    Expects:
        - experiment: 'dual', 'siamese', or 'resnet18'
        - files: NIfTI files (t0, t12 for dual/siamese; t0, t1, t2 for resnet18)

    Returns:
        - success: bool
        - redirect_url: URL to results page
    """
    try:
        experiment = request.POST.get('experiment')

        if not experiment:
            return JsonResponse({
                'error': 'Experiment type is required'
            }, status=400)

        if experiment not in settings.EXPERIMENTS:
            return JsonResponse({
                'error': f'Unknown experiment: {experiment}'
            }, status=400)

        # Get required files for the experiment
        required_files = settings.EXPERIMENTS[experiment]['required_files']

        # Save uploaded files temporarily
        fs = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, 'uploads'))
        saved_paths = {}

        for file_key in required_files:
            if file_key not in request.FILES:
                return JsonResponse({
                    'error': f'Missing required file: {file_key}'
                }, status=400)

            uploaded_file = request.FILES[file_key]
            filename = fs.save(uploaded_file.name, uploaded_file)
            saved_paths[file_key] = fs.path(filename)

        # Run prediction based on experiment type
        try:
            if experiment == 'dual':
                result = prediction_service.predict_dual(
                    saved_paths['t0'],
                    saved_paths['t12']
                )
            elif experiment == 'siamese':
                result = prediction_service.predict_siamese(
                    saved_paths['t0'],
                    saved_paths['t12']
                )
            elif experiment == 'resnet18':
                result = prediction_service.predict_resnet(
                    saved_paths['t0'],
                    saved_paths['t1'],
                    saved_paths['t2']
                )
            else:
                return JsonResponse({
                    'error': f'Experiment {experiment} not implemented'
                }, status=400)

        finally:
            # Clean up uploaded files
            for path in saved_paths.values():
                if os.path.exists(path):
                    os.remove(path)

        # Store results in session for the results page
        request.session['prediction_result'] = {
            'experiment': experiment,
            'experiment_name': settings.EXPERIMENTS[experiment]['name'],
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'probability': result['probability'],
            'gradcam_images': result['gradcam_images'],
            'enhanced_visuals': result.get('enhanced_visuals', {}),
            'uncertainty_metrics': result.get('uncertainty_metrics', {}),
            'clinical_report': result.get('clinical_report'),
        }

        return JsonResponse({
            'success': True,
            'redirect_url': '/results/'
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JsonResponse({
            'error': str(e)
        }, status=500)


def results(request):
    """Render the results page with enhanced visualizations and clinical report."""
    # Get results from session
    result = request.session.get('prediction_result')

    if not result:
        # No results in session, redirect to home
        return redirect('index')

    # Format uncertainty metrics for display
    uncertainty_metrics = result.get('uncertainty_metrics', {})
    if uncertainty_metrics:
        # Convert to percentages for display
        uncertainty_metrics['consensus_ratio'] = round(uncertainty_metrics.get('consensus_ratio', 0) * 100, 0)

    # Prepare context for template
    context = {
        'experiment_name': result['experiment_name'],
        'prediction': result['prediction'],
        'confidence_percent': round(result['confidence'] * 100, 1),
        'probability_percent': round(result['probability'] * 100, 1),
        'gradcam_images': result['gradcam_images'],
        'enhanced_visuals': result.get('enhanced_visuals', {}),
        'uncertainty_metrics': uncertainty_metrics,
        'clinical_report': result.get('clinical_report'),
    }

    # Use enhanced template if available, fallback to basic
    return render(request, 'predictor/results_enhanced.html', context)


def health_check(request):
    """Health check endpoint."""
    return JsonResponse({
        'status': 'ok',
        'device': str(prediction_service.device)
    })


@csrf_exempt
@require_http_methods(["POST"])
def chat(request):
    """
    API endpoint for LLM chat about prediction results.

    Expects JSON body:
        - message: User's question/message
        - chat_history: Optional list of previous messages [{role, content}]

    Returns:
        - response: AI assistant's response
        - error: Error message if any
    """
    try:
        data = json.loads(request.body)
        user_message = data.get('message', '').strip()

        if not user_message:
            return JsonResponse({
                'error': 'Message is required'
            }, status=400)

        # Get prediction data from session
        prediction_result = request.session.get('prediction_result')

        if not prediction_result:
            return JsonResponse({
                'error': 'No prediction results available. Please run a prediction first.'
            }, status=400)

        # Get chat history from request
        chat_history = data.get('chat_history', [])

        # Build prediction data for context
        prediction_data = {
            'prediction': prediction_result.get('prediction'),
            'confidence': prediction_result.get('confidence'),
            'probability': prediction_result.get('probability'),
            'experiment_name': prediction_result.get('experiment_name'),
            'uncertainty_metrics': prediction_result.get('uncertainty_metrics', {})
        }

        # Call the chat method
        response_text = report_generator.chat(
            user_message=user_message,
            prediction_data=prediction_data,
            chat_history=chat_history
        )

        return JsonResponse({
            'response': response_text,
            'llm_available': report_generator.use_llm
        })

    except json.JSONDecodeError:
        return JsonResponse({
            'error': 'Invalid JSON in request body'
        }, status=400)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JsonResponse({
            'error': str(e)
        }, status=500)
