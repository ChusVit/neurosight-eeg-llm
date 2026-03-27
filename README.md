# NeuroSight: AI-Powered EEG Analysis & LLM Treatment Recommendation 

An end-to-end integrated healthcare AI system designed to analyze continuous Electroencephalography (EEG) signals, classify neurological states, and leverage Large Language Models (LLMs) to generate personalized medical treatment regimens.

## System Overview

This project is divided into three core subsystems, seamlessly orchestrated by a unified pipeline:
1. **EEG Signal Processing & Modeling:** Processes raw EDF files, segments sleep stages, handles severe class imbalances, and trains deep learning models for sequence classification.
2. **Clinical Diagnosis:** Extracts statistical features from biomedical data to train diagnostic machine learning models (e.g., Random Forest).
3. **LLM Fine-Tuning for Healthcare:** Custom fine-tunes state-of-the-art Generative AI models (**GPT-2, LLaMA, T5**) on electronic health records (EHR) to output tailored clinical recommendations.

## Repository Architecture

```text
eeg2llm-sleep-main/
├── results/                                 # Pre-trained models and optimal parameters
│   ├── best_model.weights.h5                # Deep Learning EEG model weights
│   ├── optimal_thresholds.npy               # Thresholds for handling class imbalance
│   └── random_forest_model.pkl              # ML Diagnostic model
├── src/                                     # Core source code
│   ├── model_diagnose/                      # ML-based diagnosis module
│   │   ├── diagnosis_model_training.py      # Classifier training pipeline
│   │   ├── prepare_features.py              # Feature extraction
│   │   └── prepare_labels.py                # Ground truth processing
│   ├── model_eeg/                           # EEG Deep Learning module
│   │   ├── class_balancing.py               # Imbalanced-learn / SMOTE implementation
│   │   ├── model.py                         # Deep Learning architecture definition
│   │   ├── prepare_sleepedf.py              # EDF parsing and epoch segmentation
│   │   ├── run_all_folds.py                 # k-Fold Cross-Validation execution
│   │   ├── train.py & trainer.py            # Model training and evaluation loops
│   │   └── utils.py                         # Signal processing utilities
│   └── model_finetune/                      # LLM Finetuning module
│       ├── finetune_llm_GPT2.py             # GPT-2 fine-tuning script
│       ├── finetune_llm_llama.py            # LLaMA fine-tuning script
│       ├── finetune_llm_T5.py               # T5 fine-tuning script
│       ├── make_input_output.py             # Prompt engineering & dataset formatting
│       └── split_data.py                    # Train/Val/Test data splitting
├── pipeline.py                              # Main execution orchestrator
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation