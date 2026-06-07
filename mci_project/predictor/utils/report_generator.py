"""
Clinical report generator for MCI classification.
Generates detailed, professional reports with ensemble and anatomical analysis.
Uses Groq API with Llama 3.3-70B for LLM-powered insights.
"""
import os
import requests
from typing import Dict, List, Optional
from datetime import datetime

# Groq API configuration
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


class ClinicalReportGenerator:
    """Generates clinical reports from MCI classification results."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get('GROQ_API_KEY')
        self.model = os.environ.get('GROQ_MODEL', 'llama-3.3-70b-versatile')
        self.use_llm = self.api_key is not None and len(self.api_key) > 0

    def _get_region_significance(self, region: str) -> str:
        """Get clinical significance of brain regions."""
        significance = {
            'Hippocampus': 'Critical for memory formation and consolidation. Hippocampal atrophy is one of the earliest and most reliable biomarkers of AD progression.',
            'Temporal Lobe': 'Contains structures essential for memory and language processing. Medial temporal atrophy strongly correlates with cognitive decline.',
            'Frontal Lobe': 'Responsible for executive function, planning, and behavior. Typically affected in moderate to severe AD stages.',
            'Parietal Lobe': 'Processes spatial awareness and sensory integration. Involvement indicates spreading neurodegeneration.',
            'Entorhinal Cortex': 'Gateway to the hippocampus and among the first regions affected in AD. Early changes here precede clinical symptoms.',
            'Posterior Cingulate': 'Important for memory retrieval and emotional processing. Shows early metabolic changes detectable on PET imaging.',
        }
        return significance.get(region, 'Neural tissue relevant to cognitive function')

    def _interpret_confidence(self, confidence: float, uncertainty: Optional[Dict] = None) -> Dict:
        """Interpret confidence level with clinical context."""
        if confidence >= 0.85:
            level = 'High'
            desc = 'The model demonstrates strong certainty in this prediction.'
            note = 'Results may warrant clinical follow-up and additional evaluation.'
        elif confidence >= 0.70:
            level = 'Moderate'
            desc = 'The model shows reasonable certainty in this prediction.'
            note = 'Consider additional biomarkers (CSF, PET) for confirmation.'
        elif confidence >= 0.55:
            level = 'Low'
            desc = 'The model shows limited certainty in this prediction.'
            note = 'Results should be interpreted with caution. Recommend re-evaluation.'
        else:
            level = 'Very Low'
            desc = 'The model cannot confidently distinguish between outcomes.'
            note = 'Insufficient evidence for reliable prediction. Clinical judgment essential.'

        result = {'level': level, 'description': desc, 'clinical_note': note, 'value': round(confidence * 100, 1)}

        if uncertainty:
            consensus = uncertainty.get('consensus_ratio', 1.0)
            if consensus < 0.6:
                result['ensemble_warning'] = 'Warning: Ensemble models show significant disagreement.'
            elif consensus < 0.8:
                result['ensemble_warning'] = 'Note: Some disagreement exists among ensemble models.'
            else:
                result['ensemble_warning'] = None

        return result

    def _format_ensemble_details(self, uncertainty: Dict) -> str:
        """Format ensemble prediction details."""
        lines = []

        individual = uncertainty.get('individual_predictions', [])
        if individual:
            lines.append(f"Number of Models: {len(individual)}")
            lines.append(f"Individual Predictions (pMCI probability):")
            for i, prob in enumerate(individual, 1):
                pred_label = "pMCI" if prob > 0.5 else "sMCI"
                lines.append(f"  - Fold {i}: {prob*100:.1f}% ({pred_label})")

            # Agreement analysis
            pmci_votes = sum(1 for p in individual if p > 0.5)
            smci_votes = len(individual) - pmci_votes
            lines.append(f"Voting: {pmci_votes} pMCI / {smci_votes} sMCI")

        lines.append(f"Mean Probability: {uncertainty.get('mean_probability', 0)*100:.1f}%")
        lines.append(f"Standard Deviation: {uncertainty.get('std_probability', 0)*100:.1f}%")
        lines.append(f"Consensus Ratio: {uncertainty.get('consensus_ratio', 0)*100:.0f}%")
        lines.append(f"Reliability Score: {uncertainty.get('reliability_score', 0):.3f}")

        return "\n".join(lines)

    def _format_anatomical_regions(self, regions_data: Dict) -> str:
        """Format anatomical region analysis."""
        lines = []

        all_regions = {}
        for timepoint, regions in regions_data.items():
            for r in regions:
                region_name = r['region']
                if region_name not in all_regions:
                    all_regions[region_name] = {'timepoints': {}, 'significance': self._get_region_significance(region_name)}
                all_regions[region_name]['timepoints'][timepoint] = r

        if not all_regions:
            return "No significantly activated anatomical regions detected.\nModel attention appears diffuse across multiple areas."

        # Sort by max activation
        sorted_regions = sorted(
            all_regions.items(),
            key=lambda x: max(tp.get('mean_activation', 0) for tp in x[1]['timepoints'].values()),
            reverse=True
        )

        for region_name, data in sorted_regions[:6]:  # Top 6 regions
            lines.append(f"\n{region_name.upper()}")
            lines.append("-" * len(region_name))

            for tp, tp_data in data['timepoints'].items():
                mean_act = tp_data.get('mean_activation', 0)
                max_act = tp_data.get('max_activation', 0)
                frac = tp_data.get('activated_fraction', 0)

                # Only show if meaningful activation
                if mean_act > 0.1:
                    lines.append(f"  {tp.upper()}: Mean={mean_act:.2f}, Max={max_act:.2f}, Coverage={frac*100:.0f}%")

            lines.append(f"  Clinical Relevance: {data['significance']}")

        return "\n".join(lines)

    def _format_temporal_changes(self, changes: Dict) -> str:
        """Format temporal change analysis."""
        if not changes:
            return "No significant changes in model attention detected between timepoints."

        lines = []
        increased = [(r, d) for r, d in changes.items() if d['direction'] == 'increased']
        decreased = [(r, d) for r, d in changes.items() if d['direction'] == 'decreased']

        if increased:
            lines.append("Regions with INCREASED attention over time:")
            for region, data in sorted(increased, key=lambda x: abs(x[1]['change']), reverse=True)[:4]:
                lines.append(f"  - {region}: {data['baseline_activation']:.2f} -> {data['followup_activation']:.2f} (+{abs(data['change']):.2f})")

        if decreased:
            lines.append("Regions with DECREASED attention over time:")
            for region, data in sorted(decreased, key=lambda x: abs(x[1]['change']), reverse=True)[:4]:
                lines.append(f"  - {region}: {data['baseline_activation']:.2f} -> {data['followup_activation']:.2f} ({data['change']:.2f})")

        return "\n".join(lines)

    def _build_llm_prompt(self, data: Dict, experiment_type: str) -> str:
        """Build prompt for LLM report generation."""
        prediction = data['prediction']
        confidence = data['confidence']
        regions = data.get('highlighted_regions', {})
        temporal = data.get('temporal_changes', {})
        uncertainty = data.get('uncertainty', {})

        # Architecture-specific context
        arch_context = self._get_architecture_context(experiment_type)

        prompt = f"""Generate a clinical decision support report for MCI progression prediction.

INPUT DATA:
- Prediction: {prediction} ({'Progressive MCI - likely to convert to AD' if prediction == 'pMCI' else 'Stable MCI - less likely to progress'})
- Confidence: {confidence * 100:.1f}%
- Model Architecture: {experiment_type}

ARCHITECTURE DETAILS:
{arch_context}

ENSEMBLE ANALYSIS:
{self._format_ensemble_details(uncertainty) if uncertainty else 'Single model prediction'}

ANATOMICAL REGIONS HIGHLIGHTED:
{self._format_anatomical_regions(regions)}

TEMPORAL CHANGES:
{self._format_temporal_changes(temporal)}

REPORT REQUIREMENTS:
Generate a professional clinical report with these sections:
1. SUMMARY (2-3 sentences with key findings)
2. PREDICTION DETAILS (interpretation of the result)
3. ENSEMBLE ANALYSIS (model agreement and reliability)
4. ANATOMICAL FINDINGS (which brain regions were highlighted and why they matter)
5. TEMPORAL ANALYSIS (changes observed between timepoints if applicable)
6. CONFIDENCE ASSESSMENT (honest assessment of prediction reliability)
7. LIMITATIONS (key limitations to consider)
8. RECOMMENDATIONS (next clinical steps)

Guidelines:
- Be professional and clinically appropriate
- Be honest about uncertainty
- Use plain text formatting with section headers
- No emojis or special symbols
- Include specific numbers and percentages
- Always recommend physician review"""

        return prompt

    def _get_architecture_context(self, experiment_type: str) -> str:
        """Get architecture-specific context for LLM interpretation."""
        if 'ResNet18' in experiment_type or 'resnet' in experiment_type.lower():
            return """This model uses a 2D ResNet18 architecture with slice attention mechanism.
- Processes 40 coronal slices extracted from the CENTER of each brain volume
- These middle 40 slices capture the most diagnostically relevant brain regions
- Analyzes 3 timepoints (T0, T1, T2) to capture disease progression over time
- Uses attention mechanism to weight importance of each slice
- GradCAM++ visualizations show attention on individual 2D coronal slices, NOT 3D volumes
- High attention slices indicate regions the model found most predictive
- Different timepoints may highlight different slice positions based on where changes occur"""

        elif 'Siamese' in experiment_type or 'siamese' in experiment_type.lower():
            return """This model uses a Siamese 3D CNN architecture with temporal difference learning.
- Processes full 3D brain volumes at two timepoints (T0 baseline, T12 follow-up)
- Twin networks with shared weights process each timepoint independently
- Learns to detect meaningful differences between paired temporal scans
- GradCAM++ shows 3D attention maps overlaid on brain volumes
- Visualizations compare the SAME anatomical locations across timepoints"""

        elif 'Early Fusion' in experiment_type or 'Compact' in experiment_type or 'dual' in experiment_type.lower():
            return """This model uses an Early Fusion 3D CNN architecture.
- Concatenates two MRI scans (T0, T12) at the input level as channels
- Single 3D CNN processes the combined input to learn joint spatiotemporal features
- Captures both structural patterns and temporal changes in one pass
- GradCAM++ shows 3D attention maps on the fused volume representation
- Simpler architecture that learns features from both timepoints simultaneously"""

        return "Standard deep learning classification model for MCI progression prediction."

    def _call_llm(self, prompt: str, system_prompt: Optional[str] = None) -> Optional[str]:
        """Call Groq API with Llama 3.3-70B model."""
        if not self.api_key:
            return None

        default_system = (
            "You are a clinical decision support assistant generating professional medical reports. "
            "Be thorough but concise. Always be honest about limitations. "
            "Remember: This is a research tool, not a diagnostic device."
        )

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt or default_system},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 2000,
                "temperature": 0.3
            }

            response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)
            response.raise_for_status()

            result = response.json()
            return result['choices'][0]['message']['content']
        except Exception as e:
            print(f"Groq API error: {e}")
            return None

    def _generate_template_report(self, data: Dict, experiment_type: str) -> str:
        """Generate comprehensive template-based report."""
        prediction = data['prediction']
        confidence = data['confidence']
        regions = data.get('highlighted_regions', {})
        temporal = data.get('temporal_changes', {})
        uncertainty = data.get('uncertainty', {})

        conf_info = self._interpret_confidence(confidence, uncertainty)

        lines = []

        # Header
        lines.append("=" * 60)
        lines.append("MCI PROGRESSION PREDICTION - CLINICAL DECISION SUPPORT REPORT")
        lines.append("=" * 60)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Model: {experiment_type}")
        lines.append("")

        # Summary
        lines.append("SUMMARY")
        lines.append("-" * 40)
        if prediction == 'pMCI':
            lines.append(f"The deep learning ensemble predicts PROGRESSIVE MCI (pMCI)")
            lines.append(f"with {conf_info['value']}% confidence ({conf_info['level'].lower()} certainty).")
            lines.append("This suggests elevated risk for progression to Alzheimer's Disease.")
        else:
            lines.append(f"The deep learning ensemble predicts STABLE MCI (sMCI)")
            lines.append(f"with {conf_info['value']}% confidence ({conf_info['level'].lower()} certainty).")
            lines.append("This suggests lower near-term risk of progression to AD.")
        lines.append(f"\n{conf_info['clinical_note']}")
        lines.append("")

        # Ensemble Analysis
        lines.append("ENSEMBLE ANALYSIS")
        lines.append("-" * 40)
        if uncertainty:
            lines.append(self._format_ensemble_details(uncertainty))
            if conf_info.get('ensemble_warning'):
                lines.append(f"\n{conf_info['ensemble_warning']}")
        else:
            lines.append("Ensemble metrics not available.")
        lines.append("")

        # Anatomical Findings
        lines.append("ANATOMICAL FINDINGS")
        lines.append("-" * 40)
        lines.append("Brain regions showing elevated model attention (Grad-CAM++ analysis):")
        lines.append(self._format_anatomical_regions(regions))
        lines.append("")

        # Temporal Analysis
        lines.append("TEMPORAL ANALYSIS")
        lines.append("-" * 40)
        lines.append("Changes in model attention between baseline and follow-up scans:")
        lines.append(self._format_temporal_changes(temporal))

        if prediction == 'pMCI' and temporal:
            increased = [r for r, d in temporal.items() if d['direction'] == 'increased']
            if increased:
                lines.append("\nNote: Increased attention in medial temporal structures over time")
                lines.append("may correlate with progressive atrophy patterns seen in AD conversion.")
        lines.append("")

        # Confidence Assessment
        lines.append("CONFIDENCE ASSESSMENT")
        lines.append("-" * 40)
        lines.append(f"Confidence Level: {conf_info['level']}")
        lines.append(f"Confidence Value: {conf_info['value']}%")
        lines.append(f"Interpretation: {conf_info['description']}")

        if uncertainty:
            reliability = uncertainty.get('reliability_score', 0)
            if reliability >= 0.7:
                lines.append("Reliability Assessment: HIGH - Prediction appears reliable")
            elif reliability >= 0.5:
                lines.append("Reliability Assessment: MODERATE - Some caution advised")
            else:
                lines.append("Reliability Assessment: LOW - Significant uncertainty present")

        if confidence < 0.65:
            lines.append("\nCAUTION: This prediction has limited confidence.")
            lines.append("Results should be interpreted with significant caution.")
        lines.append("")

        # Limitations
        lines.append("LIMITATIONS")
        lines.append("-" * 40)
        lines.append("1. This is a research prototype, not a validated clinical diagnostic tool")
        lines.append("2. Model trained on specific population demographics and imaging protocols")
        lines.append("3. Structural MRI alone may miss early functional/metabolic changes")
        lines.append("4. Grad-CAM++ highlights correlation patterns, not causal mechanisms")
        lines.append("5. Individual patient factors may affect prediction accuracy")
        lines.append("6. Longitudinal tracking recommended for monitoring progression")
        lines.append("")

        # Recommendations
        lines.append("RECOMMENDATIONS")
        lines.append("-" * 40)
        lines.append("1. Review findings with qualified neurologist or geriatric psychiatrist")
        lines.append("2. Consider additional biomarkers (CSF amyloid/tau, PET imaging) if indicated")
        lines.append("3. Recommend comprehensive neuropsychological evaluation")
        lines.append("4. Schedule follow-up imaging (12-18 months) to monitor changes")
        lines.append("5. Discuss findings and prognosis with patient/family as appropriate")
        lines.append("6. Consider enrollment in clinical trials if eligible")
        lines.append("")

        # Disclaimer
        lines.append("=" * 60)
        lines.append("DISCLAIMER")
        lines.append("=" * 60)
        lines.append("This report is generated by an AI-based clinical decision support")
        lines.append("system developed for research purposes. It is NOT intended to")
        lines.append("replace clinical judgment, provide medical diagnosis, or guide")
        lines.append("treatment decisions independently. All findings must be reviewed")
        lines.append("and validated by qualified healthcare professionals.")
        lines.append("=" * 60)

        return "\n".join(lines)

    def _build_chat_context(self, prediction_data: Dict) -> str:
        """Build context string for chat from prediction data."""
        prediction = prediction_data.get('prediction', 'Unknown')
        confidence = prediction_data.get('confidence', 0)
        probability = prediction_data.get('probability', 0)
        experiment_name = prediction_data.get('experiment_name', 'Unknown Model')
        uncertainty = prediction_data.get('uncertainty_metrics', {})

        context = f"""CURRENT PATIENT ANALYSIS CONTEXT:

Prediction Result: {prediction} ({'Progressive MCI - higher risk of AD conversion' if prediction == 'pMCI' else 'Stable MCI - lower risk of progression'})
Confidence: {confidence * 100:.1f}%
pMCI Probability: {probability * 100:.1f}%
Model Used: {experiment_name}
"""
        if uncertainty:
            context += f"""
Ensemble Metrics:
- Consensus Ratio: {uncertainty.get('consensus_ratio', 0) * 100:.0f}%
- Reliability Score: {uncertainty.get('reliability_score', 0):.3f}
"""
        return context

    def chat(self, user_message: str, prediction_data: Dict, chat_history: List[Dict] = None) -> str:
        """
        Handle chat with context-aware responses about the prediction.

        Args:
            user_message: The user's question
            prediction_data: Current prediction results for context
            chat_history: Previous messages in conversation

        Returns:
            AI response string
        """
        context = self._build_chat_context(prediction_data)

        system_prompt = f"""You are a knowledgeable and empathetic AI assistant specializing in Alzheimer's disease, Mild Cognitive Impairment (MCI), and brain health. You have access to the user's MCI prediction results.

{context}

YOUR CAPABILITIES - You can freely discuss:
1. PREDICTION RESULTS: Explain what pMCI/sMCI means, confidence levels, what the brain visualizations show
2. ALZHEIMER'S DISEASE: Stages, symptoms, progression, risk factors, what causes it, statistics
3. MCI INFORMATION: Types of MCI, how it differs from normal aging, conversion rates to dementia
4. LIFESTYLE RECOMMENDATIONS: Diet (MIND diet, Mediterranean), exercise, sleep, cognitive activities, social engagement
5. RISK REDUCTION: Evidence-based strategies to potentially slow progression
6. TREATMENT OPTIONS: Current medications (cholinesterase inhibitors, memantine), emerging therapies, clinical trials
7. CAREGIVING: Tips for family members, resources, communication strategies, planning ahead
8. BRAIN HEALTH: How the brain changes with age, neuroplasticity, protective factors
9. MEDICAL TESTS: Other diagnostic tests (PET scans, CSF biomarkers, cognitive assessments)
10. EMOTIONAL SUPPORT: Coping strategies, addressing fears and anxiety about diagnosis
11. HOW THIS AI WORKS: Deep learning, Grad-CAM++, ensemble models, why you can trust or question results
12. CLINICAL DECISION SUPPORT: How AI tools fit into healthcare, their role alongside physicians

RESPONSE STYLE:
- Be warm, supportive, and conversational
- Provide detailed, educational information
- Use clear language avoiding excessive medical jargon
- Give practical, actionable advice when appropriate
- Share relevant statistics and research findings
- Be honest about what is known vs unknown in the field

IMPORTANT NOTES:
- You CAN provide general health recommendations and lifestyle advice
- You CAN discuss treatment options that exist (while noting they should discuss with their doctor)
- You CAN offer emotional support and reassurance
- Always recommend consulting healthcare providers for personalized medical decisions
- This prediction tool is for research/educational purposes, not FDA-approved diagnosis

Remember: Users may be anxious or scared. Be compassionate while being informative. Answer ANY question they have about Alzheimer's, MCI, brain health, or their results."""

        if not self.use_llm:
            return self._get_fallback_chat_response(user_message, prediction_data)

        messages = [{"role": "system", "content": system_prompt}]

        if chat_history:
            for msg in chat_history[-8:]:
                messages.append({
                    "role": msg.get('role', 'user'),
                    "content": msg.get('content', '')
                })

        messages.append({"role": "user", "content": user_message})

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": self.model,
                "messages": messages,
                "max_tokens": 1200,
                "temperature": 0.6
            }

            response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)
            response.raise_for_status()

            result = response.json()
            return result['choices'][0]['message']['content']
        except Exception as e:
            print(f"Chat API error: {e}")
            return self._get_fallback_chat_response(user_message, prediction_data)

    def _get_fallback_chat_response(self, user_message: str, prediction_data: Dict) -> str:
        """Provide fallback responses when API is unavailable."""
        prediction = prediction_data.get('prediction', 'Unknown')
        confidence = prediction_data.get('confidence', 0)

        user_lower = user_message.lower()

        # Results and prediction questions
        if any(word in user_lower for word in ['result', 'prediction', 'pmci', 'smci', 'mean']):
            if prediction == 'pMCI':
                return f"""Your scan analysis shows Progressive MCI (pMCI) with {confidence*100:.1f}% confidence.

WHAT THIS MEANS:
The AI identified patterns suggesting a higher statistical likelihood of progression from MCI to Alzheimer's Disease. This is based on comparing your brain scans to thousands of cases where the actual outcome was later known.

IMPORTANT CONTEXT:
- This is a probability, not a certainty - many people with similar predictions remain stable
- Lifestyle factors, medications, and other interventions may influence actual outcomes
- This should be one piece of information among many in your healthcare decisions

WHAT YOU CAN DO:
- Discuss these results with your neurologist
- Ask about additional testing (PET, CSF biomarkers) for more information
- Focus on modifiable risk factors (exercise, diet, sleep, cognitive engagement)
- Consider participating in clinical trials if eligible

Would you like to know more about lifestyle recommendations or treatment options?"""
            else:
                return f"""Your scan analysis shows Stable MCI (sMCI) with {confidence*100:.1f}% confidence.

WHAT THIS MEANS:
The AI identified patterns suggesting a lower likelihood of near-term progression to Alzheimer's Disease. Many people with MCI remain stable for years or may even improve.

ENCOURAGING NEWS:
- sMCI predictions are associated with better outcomes
- Continuing healthy lifestyle habits may help maintain stability
- Regular monitoring can catch any changes early

RECOMMENDED ACTIONS:
- Continue regular follow-up with your healthcare provider
- Maintain physical exercise (150+ minutes/week of moderate activity)
- Stay socially and cognitively engaged
- Address cardiovascular risk factors (blood pressure, diabetes, cholesterol)

Would you like specific recommendations for brain-healthy activities?"""

        # Lifestyle and diet recommendations
        elif any(word in user_lower for word in ['diet', 'food', 'eat', 'nutrition', 'mind diet', 'mediterranean']):
            return """BRAIN-HEALTHY DIET RECOMMENDATIONS:

THE MIND DIET (shown to reduce Alzheimer's risk by up to 53%):

FOODS TO EMPHASIZE:
- Green leafy vegetables: 6+ servings/week (spinach, kale, salad)
- Other vegetables: 1+ serving/day
- Berries: 2+ servings/week (especially blueberries, strawberries)
- Nuts: 5+ servings/week (walnuts are especially good)
- Whole grains: 3+ servings/day
- Fish: 1+ serving/week (salmon, sardines, mackerel)
- Beans/legumes: 3+ servings/week
- Poultry: 2+ servings/week
- Olive oil: Use as primary cooking oil

FOODS TO LIMIT:
- Red meat: Less than 4 servings/week
- Butter/margarine: Less than 1 tablespoon/day
- Cheese: Less than 1 serving/week
- Pastries and sweets: Less than 5 servings/week
- Fried/fast food: Less than 1 serving/week

KEY NUTRIENTS FOR BRAIN HEALTH:
- Omega-3 fatty acids (fish, walnuts, flaxseed)
- Antioxidants (colorful fruits and vegetables)
- Vitamin E (nuts, seeds, leafy greens)
- B vitamins (whole grains, legumes, eggs)

Would you like exercise recommendations or other lifestyle tips?"""

        # Exercise recommendations
        elif any(word in user_lower for word in ['exercise', 'physical', 'workout', 'fitness', 'activity']):
            return """EXERCISE RECOMMENDATIONS FOR BRAIN HEALTH:

AEROBIC EXERCISE (Most Important):
Research shows aerobic exercise can increase hippocampal volume and improve memory.

Recommendations:
- 150+ minutes/week of moderate activity (brisk walking, swimming, cycling)
- Or 75+ minutes/week of vigorous activity
- Ideally 30 minutes, 5 days per week

STRENGTH TRAINING:
- 2-3 sessions per week
- Helps maintain muscle mass and independence
- May have additional cognitive benefits

BALANCE AND COORDINATION:
- Tai chi, yoga, or balance exercises
- Reduces fall risk
- May improve cognitive function

WHAT THE RESEARCH SHOWS:
- Regular exercisers have 30-40% lower risk of cognitive decline
- Exercise increases BDNF (brain-derived neurotrophic factor)
- Even starting exercise late in life provides benefits
- Social exercise (group classes, walking with friends) adds extra benefit

PRACTICAL TIPS:
- Start slowly and gradually increase
- Find activities you enjoy
- Walk after meals (helps blood sugar and brain)
- Consider a fitness tracker for motivation

Would you like information about cognitive exercises or other lifestyle factors?"""

        # Treatment and medication questions
        elif any(word in user_lower for word in ['treatment', 'medication', 'drug', 'medicine', 'therapy', 'cure']):
            return """CURRENT TREATMENT LANDSCAPE FOR MCI AND ALZHEIMER'S:

MEDICATIONS FOR SYMPTOM MANAGEMENT:
1. Cholinesterase Inhibitors (for mild-moderate AD):
   - Donepezil (Aricept)
   - Rivastigmine (Exelon)
   - Galantamine (Razadyne)
   - May modestly improve or stabilize symptoms

2. Memantine (Namenda):
   - For moderate-severe Alzheimer's
   - Can be combined with cholinesterase inhibitors

NEWER TREATMENTS:
- Lecanemab (Leqembi) and Donanemab: Anti-amyloid antibodies
- These target the underlying disease process
- Show modest slowing of decline in early AD
- Discuss eligibility with your neurologist

IMPORTANT: There is currently no cure, but treatments can help manage symptoms and potentially slow progression.

NON-DRUG APPROACHES (Very Important):
- Cognitive rehabilitation therapy
- Physical exercise programs
- Social engagement activities
- Music and art therapy
- Occupational therapy for daily living skills

CLINICAL TRIALS:
- New treatments are constantly being tested
- Consider asking your doctor about trial eligibility
- ClinicalTrials.gov lists current studies

Would you like information about specific treatments or clinical trials?"""

        # Cognitive activities
        elif any(word in user_lower for word in ['cognitive', 'brain game', 'mental', 'memory exercise', 'brain training']):
            return """COGNITIVE ACTIVITIES FOR BRAIN HEALTH:

WHAT RESEARCH SUPPORTS:
The key is engaging in NEW, CHALLENGING activities that require learning - not just passive entertainment.

HIGHLY RECOMMENDED ACTIVITIES:

1. LEARNING NEW SKILLS:
   - Learn a musical instrument
   - Study a new language (even basics help)
   - Take up a new hobby (painting, photography, gardening)

2. SOCIAL ENGAGEMENT:
   - Regular social activities with friends/family
   - Join clubs or community groups
   - Volunteer work
   - Social interaction is one of the strongest protective factors

3. MENTALLY STIMULATING ACTIVITIES:
   - Reading (especially challenging material)
   - Puzzles (crosswords, Sudoku, jigsaw)
   - Strategy games (chess, bridge, card games)
   - Writing or journaling

4. PHYSICAL-COGNITIVE COMBO (Best of both):
   - Dancing (learning choreography)
   - Tai chi or yoga
   - Sports requiring strategy

WHAT TO AVOID:
- Passive TV watching for hours
- Repetitive activities that don't challenge you
- Social isolation

TIPS:
- Variety is important - rotate different activities
- Challenge yourself progressively
- Make it enjoyable so you'll stick with it
- Social activities provide extra benefit

Would you like more specific suggestions based on your interests?"""

        # Emotional support and coping
        elif any(word in user_lower for word in ['scared', 'worried', 'anxious', 'fear', 'cope', 'stress', 'emotional', 'depression']):
            return """IT'S COMPLETELY NORMAL TO FEEL WORRIED

Receiving an MCI diagnosis or seeing these prediction results can bring up many emotions - fear, anxiety, sadness, even anger. These feelings are valid and understandable.

IMPORTANT PERSPECTIVE:
- MCI is NOT dementia - many people remain stable for years
- Even with a pMCI prediction, nothing is certain
- There are things you can do to potentially influence outcomes
- You are not alone in this

COPING STRATEGIES:

1. STAY INFORMED (But Not Overwhelmed):
   - Knowledge can reduce anxiety
   - Limit late-night internet searches
   - Get information from reliable sources

2. FOCUS ON WHAT YOU CAN CONTROL:
   - Lifestyle factors (exercise, diet, sleep, social connection)
   - Regular medical follow-up
   - Planning and preparation

3. MAINTAIN MEANINGFUL ACTIVITIES:
   - Continue hobbies and interests
   - Stay socially connected
   - Set achievable goals

4. SEEK SUPPORT:
   - Talk to family and friends
   - Consider counseling or therapy
   - Join a support group (Alzheimer's Association has many)

5. PRACTICE STRESS REDUCTION:
   - Mindfulness or meditation
   - Deep breathing exercises
   - Gentle yoga or tai chi

RESOURCES:
- Alzheimer's Association 24/7 Helpline: 1-800-272-3900
- Online support communities
- Local memory care support groups

Remember: Your mental health matters. Taking care of emotional well-being is part of brain health.

Would you like to talk about anything specific that's worrying you?"""

        # How the AI/model works
        elif any(word in user_lower for word in ['how', 'work', 'model', 'ai', 'algorithm', 'learn', 'train']):
            return """HOW THIS AI PREDICTION SYSTEM WORKS:

1. MRI PREPROCESSING:
   Your brain scans are normalized to a standard brain template, ensuring consistent analysis across different scanners and patient head positions.

2. DEEP LEARNING ANALYSIS:
   A 3D Convolutional Neural Network (CNN) examines patterns throughout your entire brain volume. It looks at subtle differences in brain structure that might not be visible to the human eye.

3. TEMPORAL COMPARISON:
   By comparing your baseline scan to follow-up scans, the model detects changes over time - a key indicator of progressive vs. stable MCI.

4. ENSEMBLE VOTING:
   Multiple models (trained on different subsets of data) independently analyze your scans. This "wisdom of crowds" approach reduces individual model errors and provides consensus-based predictions.

5. ATTENTION MAPPING (Grad-CAM++):
   The heatmaps show which brain regions most influenced the prediction. Typically, these highlight:
   - Hippocampus (memory center)
   - Temporal lobes (language and memory)
   - Entorhinal cortex (early AD indicator)

6. CONFIDENCE CALCULATION:
   Based on model agreement and how far the probability is from 50/50.

WHY YOU CAN TRUST IT (WITH CAVEATS):
- Trained on ADNI dataset (gold standard in AD research)
- Validated against known outcomes
- Transparent about which brain regions drive predictions

IMPORTANT LIMITATIONS:
- This is a research tool, not FDA-approved for diagnosis
- AI predictions are probabilities, not certainties
- Should complement (not replace) clinical evaluation
- Accuracy varies by population and imaging quality

Is there a specific aspect you'd like me to explain further?"""

        # Caregiving questions
        elif any(word in user_lower for word in ['caregiver', 'family', 'care', 'help', 'support', 'loved one']):
            return """GUIDANCE FOR FAMILIES AND CAREGIVERS:

FOR THOSE SUPPORTING SOMEONE WITH MCI:

COMMUNICATION TIPS:
- Be patient - allow extra time for responses
- Use simple, clear sentences
- Avoid correcting or arguing
- Focus on feelings, not facts
- Maintain eye contact and calm tone

PRACTICAL SUPPORT:
- Help with medication management
- Assist with appointments and notes
- Simplify daily routines
- Use calendars, lists, and reminders
- Create a safe, organized home environment

PLANNING AHEAD:
- Discuss wishes while they can still participate
- Consider legal/financial planning (power of attorney, advance directives)
- Research future care options
- Build a support network

CAREGIVER SELF-CARE (Essential):
- You cannot pour from an empty cup
- Take regular breaks (respite care)
- Maintain your own health and social connections
- Join a caregiver support group
- Consider counseling for yourself
- Accept help when offered

RESOURCES:
- Alzheimer's Association: alz.org
- Family Caregiver Alliance: caregiver.org
- Local Area Agency on Aging
- Adult day programs for respite

WARNING SIGNS OF CAREGIVER BURNOUT:
- Exhaustion, anxiety, depression
- Withdrawal from friends/activities
- Health problems
- Irritability or resentment

Remember: Taking care of yourself is not selfish - it's necessary to provide good care.

What specific aspect of caregiving would you like more information about?"""

        # General/catch-all response
        else:
            return f"""I'm here to help you with any questions about your MCI prediction results, Alzheimer's disease, or brain health.

YOUR CURRENT RESULTS:
Prediction: {prediction}
Confidence: {confidence*100:.1f}%

I CAN HELP WITH:
- Understanding what your results mean
- Diet and nutrition for brain health (MIND diet)
- Exercise recommendations
- Cognitive activities and brain training
- Current treatments and medications
- Clinical trials and new research
- Emotional support and coping strategies
- How this AI technology works
- Caregiving resources and tips
- Planning for the future

Feel free to ask me anything - whether it's about the science of Alzheimer's, practical lifestyle tips, emotional concerns, or questions about your specific results.

What would you like to know more about?"""

    def generate_report(self, data: Dict, experiment_type: str, use_llm: bool = True) -> Dict:
        """Generate clinical report."""
        exp_names = {
            'dual': 'Compact3D Network (Early Fusion)',
            'siamese': 'Siamese 3D CNN (Temporal Difference Learning)',
            'resnet18': 'ResNet18 Slice-Attention Network (2D+Temporal)'
        }
        exp_name = exp_names.get(experiment_type, experiment_type)

        report_text = None
        method = 'template'

        if use_llm and self.use_llm:
            prompt = self._build_llm_prompt(data, exp_name)
            report_text = self._call_llm(prompt)
            if report_text:
                method = 'llm'

        if not report_text:
            report_text = self._generate_template_report(data, exp_name)

        conf_info = self._interpret_confidence(data['confidence'], data.get('uncertainty'))

        # Collect top regions for metadata
        top_regions = []
        for tp_data in data.get('highlighted_regions', {}).values():
            for r in tp_data[:3]:
                if r['mean_activation'] > 0.1:
                    top_regions.append({
                        'name': r['region'],
                        'activation': r['mean_activation'],
                        'significance': self._get_region_significance(r['region'])
                    })

        # Deduplicate regions
        seen = set()
        unique_regions = []
        for r in top_regions:
            if r['name'] not in seen:
                seen.add(r['name'])
                unique_regions.append(r)

        return {
            'report_text': report_text,
            'generation_method': method,
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'experiment_type': experiment_type,
                'prediction': data['prediction'],
                'confidence': data['confidence'],
                'confidence_level': conf_info['level'],
                'top_regions': unique_regions[:5],
                'uncertainty': data.get('uncertainty', {})
            }
        }


report_generator = ClinicalReportGenerator()
