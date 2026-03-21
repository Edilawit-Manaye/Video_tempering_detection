# Video Tampering Detection (CNN-LSTM)

A deep learning project designed to identify facial manipulation (Deepfakes) by analyzing spatial artifacts and temporal inconsistencies in video sequences.

## Project structure

```
Video_Tempering-detection/
├── Notebook/
│   └── Scale_to_Cloud_Video_Forensics_v2.ipynb 
├── data/
│   ├── raw/             # Local sample videos (Real/Fake)
│   └── processed/       # Extracted frames (.npy)
├── src/                 # Core Source Code (Local Baseline)
│   ├── models/          # CNN & CNN-LSTM Architectures
│   ├── config.py        # Configuration & Hyperparameters
│   ├── dataset.py       # Data Loading & Augmentation
│   ├── preprocess.py    # Frame Extraction Logic
│   ├── train.py         # Local Training Script
│   └── evaluate.py      # Metric Calculation
├── outputs/             # Models, Figures, and Logs
├── requirements.txt     # Dependency list
└── README.md
```

## The engineering journey: local vs. cloud

This project demonstrates a professional software engineering workflow: starting with a local architectural baseline and scaling to a high-performance cloud environment.

### 1. Local development (baseline)

The files in the `src/` folder represent the initial development phase. Due to local hardware constraints (16GB disk), this phase utilized a small subset of 600 whole-frame videos.

**Result:** Established a functional end-to-end pipeline.

**Baseline accuracy:** ~60%.

### 2. Cloud optimization (production)

The file `Notebook/Scale_to_Cloud_Video_Forensics_v2.ipynb` represents the optimized production phase. By migrating to the Kaggle cloud environment, the hardware bottleneck was removed and accuracy improved to **86.6%**.

**Key improvements in the cloud version:**

| Area | Detail |
|------|--------|
| **Data scale** | Increased from 600 videos to 2,000 balanced videos (1,000 Real / 1,000 Fake). |
| **Forensic integrity** | OpenCV face-cropping so the model learns biometric artifacts rather than background noise. |
| **Subject-independent split** | Data partitioned by Person ID so the model generalizes to unseen faces. |
| **Mixed forgery detection** | Seven forgery types (Deepfakes, FaceSwap, etc.) shuffled for broader forensic coverage. |

## Final performance metrics

| Model | Accuracy | Precision | Recall (catch rate) | F1-score |
|-------|----------|-----------|---------------------|----------|
| CNN-only | 86.67% | 0.8716 | 0.8600 | 0.8658 |
| CNN-LSTM | 85.67% | 0.8591 | 0.8533 | 0.8562 |

## Technologies used

| Category | Stack |
|----------|--------|
| **Language** | Python 3.12 |
| **Framework** | PyTorch (deep learning) |
| **Computer vision** | OpenCV (face detection & frame processing) |
| **Cloud** | Kaggle GPU T4 ×2 (high-performance computing) |
| **Visualization** | Matplotlib & Seaborn (confusion matrices) |

<img width="800" height="600" alt="confusion_matrix_cnn_only" src="https://github.com/user-attachments/assets/4fa14677-6350-488d-aaab-9f599a7b93c7" />
<img width="800" height="600" alt="confusion_matrix_cnn_lstm" src="https://github.com/user-attachments/assets/51b48ec8-cb69-435c-acc1-3393500369d8" />


