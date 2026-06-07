# Explainable-Alzheimer-Diagnosis
### Early Diagnosis and Prognosis of Alzheimer’s Disease using Longitudinal MRI and 3D CNN with XAI

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue.svg"/>
  <img src="https://img.shields.io/badge/PyTorch-DeepLearning-red.svg"/>
  <img src="https://img.shields.io/badge/Django-WebApp-success.svg"/>
  <img src="https://img.shields.io/badge/XAI-GradCAM++-orange.svg"/>
</p>

---

# Overview

NeuroLens-AD is a deep learning framework for the **diagnosis and prognosis of Alzheimer’s Disease (AD)** using **longitudinal MRI scans**.

The project combines:

- 3D CNN architectures
- Siamese temporal learning
- Transfer learning
- Grad-CAM++ explainability
- LLM-generated clinical reports
- Django-based deployment

The system predicts progression from:
- **sMCI** → Stable Mild Cognitive Impairment
- **pMCI** → Progressive Mild Cognitive Impairment

---

# Models Used

## 1. Compact3DNet
- Early-fusion 3D CNN
- Uses T0 + T12 MRI volumes
- Learns volumetric brain representations

## 2. Siamese3DCNN
- Twin shared-weight encoders
- Learns structural brain changes over time
- Temporal difference learning

## 3. ResNet18 Coronal CNN
- ImageNet-pretrained ResNet18
- Coronal slice attention mechanism
- Multi-timepoint MRI analysis

---

# Explainable AI

The framework integrates **Grad-CAM++** for interpretable predictions.

Highlighted regions include:
- Hippocampus
- Medial temporal lobe
- Cortical atrophy regions

---

# System Pipeline

```text
MRI Scans → Preprocessing → Deep Learning Models
          → Ensemble Prediction → Grad-CAM++
          → Clinical Report Generation → Web Interface
```

---

# Dataset

Dataset Used:
- **ADNI (Alzheimer’s Disease Neuroimaging Initiative)**

MRI Timepoints:
- T0
- T6
- T12

Clinical Labels:
- CN
- MCI
- AD
- sMCI
- pMCI

> Dataset not included due to licensing restrictions.

---

# Technologies Used

| Category | Tools |
|---|---|
| Deep Learning | PyTorch |
| Web Framework | Django |
| MRI Processing | NiBabel, OpenCV |
| Visualization | Matplotlib |
| Explainability | Grad-CAM++ |
| LLM Integration | Groq API |

---

# Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/NeuroLens-AD.git
cd NeuroLens-AD
```

## Create Environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/macOS
```bash
python -m venv venv
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Run Project

## Run Django Server

```bash
python manage.py runserver
```

Open:
```text
http://127.0.0.1:8000
```

---

# Training

## Phase 1 — AD vs CN

```bash
python train.py --phase 1
```

## Phase 2 — sMCI vs pMCI

```bash
python train.py --phase 2
```

---

# Project Structure

```text
NeuroLens-AD/
│
├── checkpoints/
├── training/
├── predictor/
├── utils/
├── templates/
├── media/
└── README.md
```

---

# Features

- Longitudinal MRI analysis
- 3D CNN-based classification
- Siamese temporal learning
- Ensemble prediction
- Grad-CAM++ visualization
- AI-generated clinical reports
- Web-based interface

---

# Future Work

- PET + MRI multimodal learning
- Transformer-based architectures
- Federated learning
- Clinical deployment

---

# Authors

- Amrita Shahi
- Ashim Bhattarai
- Ashim Tiwari
- Yubraj Basnet

Institute of Engineering (IOE)  
Thapathali Campus  
Tribhuvan University, Nepal

---

# Supervisor

**Er. Kobid Karkee**

---

# Disclaimer

This project is intended for academic and research purposes only.

---

# Citation

```bibtex
@project{neurolensad2026,
  title={Early Diagnosis and Prognosis of Alzheimer's Disease from Longitudinal MRI using 3D CNN with XAI},
  author={Shahi, Amrita and Bhattarai, Ashim and Tiwari, Ashim and Basnet, Yubraj},
  year={2026}
}
```