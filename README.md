# BTL-Machine-learning — Facial Attribute Classification on CelebA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kortav0103/BTL-Machine-learning/blob/main/notebooks/run_vision.ipynb)

## Course & Group Information

- **Course:** Machine Learning (`CO3117`)
- **Semester / Academic Year:** Semester I, Academic Year 2026–2027
- **Institution:** Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (HCMUT), VNU-HCM
- **Instructor:** Prof. Trương Vĩnh Lân
- **Group:** Group 4

| Full Name | Student ID | Email | Contribution |
|---|---|---|---|
| Dương Đăng Khoa | 2352551 | `khoa.duongdang@hcmut.edu.vn` | 100% |
| Lê Nguyên Khang | 2352470 | `lenguyenkhang27@gmail.com` | 100% |
| Lê Hữu Triều | 2353219 | `trieu.lemon@hcmut.edu.vn` | 100% |

## Quick Links

- **GitHub Repository:** https://github.com/kortav0103/BTL-Machine-learning
- **Google Colab Notebook:** [Open `notebooks/run_vision.ipynb` in Colab](https://colab.research.google.com/github/kortav0103/BTL-Machine-learning/blob/main/notebooks/run_vision.ipynb)
- **PDF Report:** [report/Group4.pdf](report/Group4.pdf)
- **Extracted Feature Matrices (`.npy`):** [results/features/](results/features/) (`resnet18.npy` and `mobilenetv3-large-ckpt.zip` containing `mobilenet_v3_large.npy`)
- **Teamwork Evidence:** [meetings/MEETINGS.md](meetings/MEETINGS.md) and [meetings/images/](meetings/images/)

## Assignment Objectives

This project implements an end-to-end machine learning pipeline for **Task 3: Machine Learning with Image Data** on the [CelebA](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) facial attribute dataset (public mirror: [`flwrlabs/celeba`](https://huggingface.co/datasets/flwrlabs/celeba)):

1. **Exploratory Data Analysis (EDA):** Inspect image resolutions, color channels, official split partitions, landmark/bounding-box integrity, and class imbalance across all 40 facial attributes.
2. **Configurable Preprocessing & Feature Extraction:** Extract frozen ImageNet-pretrained CNN embeddings (`ResNet-18`, 512-d; `MobileNetV3-Large`, 960-d) with configurable resize dimensions and save extracted features in `.npy` / `.npz` formats.
3. **Model Training & Validation Selection:** Train classical classifiers (`Majority` baseline, `LogisticRegression`, `LinearSVC`) with leakage-free `StandardScaler` pipelines and regularization tuning on the official validation split (selecting by positive-class F1).
4. **Quantitative & Qualitative Evaluation:** Compare backbones and classifiers on the held-out official test split using Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices, Grad-CAM visualizations, and error galleries.

## Notebook Execution Guidelines (Google Colab & Local)

### Google Colab (`Runtime -> Run all`)
1. Open [notebooks/run_vision.ipynb](https://colab.research.google.com/github/kortav0103/BTL-Machine-learning/blob/main/notebooks/run_vision.ipynb) in Google Colab (GPU runtime recommended for faster feature extraction, e.g., T4).
2. Click **`Runtime -> Run all`**.
3. The notebook automatically:
   - Clones this public GitHub repository if not already present in the working directory.
   - Installs required Python packages (`requirements.txt`).
   - Downloads the CelebA dataset from the public Hugging Face mirror (`flwrlabs/celeba`) directly into the Colab environment (no Google Drive or personal cloud mount required).
   - Runs EDA, preprocessing, feature extraction, classifier training, test evaluation, inference, and visualization.

### Local Setup & Running from the Terminal

Install dependencies (listed in `requirements.txt`):

```bash
uv sync            # or: python3 -m venv .venv && pip install -r requirements.txt
```

Open the notebook locally:

```bash
uv run --with jupyterlab jupyter lab notebooks/run_vision.ipynb
```

Or run the full pipeline from the terminal using the public Hugging Face CelebA mirror (`flwrlabs/celeba`):

```bash
uv run python scripts/download_celeba.py --data-dir data
uv run python -m modules.vision.run --config configs/vision/celeba.json \
  --results-dir results_repro --export-bundle
```

To predict on a new aligned face crop using a saved classifier:

```bash
uv run python -m modules.vision.predict \
  results_repro/Smiling/mobilenet_v3_large/logistic_regression face.jpg
```

Run unit tests:

```bash
uv run pytest tests -q
```

## Project Folder Structure

```text
BTL-Machine-learning/
├── notebooks/
│   └── run_vision.ipynb          # Google Colab / Jupyter end-to-end notebook
├── modules/vision/               # Modular ML pipeline (data, EDA, features, models, training, evaluation)
├── configs/                      # JSON experiment config and matplotlib manuscript styles
├── scripts/                      # Public CelebA downloader (flwrlabs/celeba), Grad-CAM & GPU runner scripts
├── report/
│   ├── Group4.pdf                # Final PDF report (pilot + 40-attribute comparison in Appendix D)
│   └── main.tex                  # LaTeX source and figures
├── results/
│   ├── features/                 # Extracted .npy feature matrices & metadata
│   ├── comparison.csv            # Quantitative comparison across backbones and classifiers
│   └── figures/                  # Publication figures and error galleries
├── meetings/                     # Weekly meeting minutes (MEETINGS.md) and teamwork evidence images
├── tests/                        # Unit tests (including test-split leakage checks)
├── requirements.txt              # Python package dependencies
└── pyproject.toml                # Project configuration
```

The [final report (Group4.pdf)](report/Group4.pdf) discusses the three-attribute pilot and gives the
full 40-attribute comparison in Appendix D.
