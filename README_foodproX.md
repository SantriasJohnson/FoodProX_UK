# FoodProX UK Feasibility Dissertation

**Title:** Evaluating the Feasibility of Applying the FoodProX Machine Learning Model to UK Retail Food Data for Consumer Food Transparency

**Student:** Santrias Johnson — MSc Artificial Intelligence and Machine Learning, University of Birmingham  
**Supervisor:** Dr Mubashir Ali  
**Industry Partner:** Fiona Pitt, The Food Investors Society Ltd (foodXchange)  
**Technical Collaborator:** Prof. Giulia Menichetti, Harvard University (FoodProX author)  
**Deadline:** 20 August 2026

---

## Overview

FoodProX is a machine learning model that predicts food processing levels (NOVA 1–4) from nutrient composition data, producing a continuous Food Processing Score (FPro). Developed and validated on US food data, this project evaluates its feasibility on UK retail food data and explores how its outputs can inform consumer guidance on the foodXchange platform.

The central finding: UK nutrition labelling law mandates only 7 nutrients, while FoodProX requires 11 — reducing viable UK products from 187,101 to 317. This is a regulatory barrier, not a data quality issue.

---

## Repository Structure

```
Testing_AI4FoodProcessing/
│
├── notebooks/
│   ├── Data_explore.ipynb                  # UK filtering and dataset construction
│   ├── fpro_nutriscore_dual_axis.ipynb     # Enhanced FPro + Nutri-Score framework
│   ├── confidence_analysis.ipynb           # V-shaped confidence analysis
│   └── cofid_imputation_attempt.ipynb      # CoFID imputation (documented negative result)
│
├── Scripts/
│   ├── Make_UK_splits.py                   # Generate reproducible train/test splits
│   ├── Explanatory_model_num_of_additives.py
│   ├── Explanatory_model_num_of_ingredients.py
│   ├── FoodProX_model_11_nutrients.py      # Baseline FoodProX (adapted for UK)
│   ├── FoodProX_model_11_nutrients_and_additives.py
│   ├── splits_and_hyperparameters.py
│   ├── UK_Transfer_FoodProX.py             # RF transfer: global -> UK
│   ├── BERT_UK_transfer.py                 # BERT + XGBoost transfer
│   └── BioBERT_XGB_Transfer.py             # BioBERT + XGBoost transfer
│
├── transfer_learning/
│   ├── BERT_results/                       # BERT model params and results
│   └── BioBERT_results/                    # BioBERT model params and results
│
├── Models/                                 # Saved model params and results (.pkl)
├── Metrics/                                # AUC/AUP scores per experiment
├── Logs/                                   # Timestamped experiment logs
├── results/                                # Figures and CSV outputs
├── Data/                                   # Processed datasets (large files excluded)
├── .gitignore
└── README.md
```

---

## Experiments and Results

All models evaluated on the same held-out test set of 317 UK products.

| Model | Train Data | NOVA1 AUC | NOVA2 AUC | NOVA3 AUC | NOVA4 AUC |
|---|---|---|---|---|---|
| Ingredient count | UK 316 | 0.505 | NaN | 0.505 | 0.507 |
| Additive count | UK 316 | 0.848 | NaN | 0.739 | 0.882 |
| FoodProX 11 nutrients | UK 316 | 0.841 | 0.944 | 0.749 | 0.782 |
| FoodProX 11N + additives | UK 316 | 0.925 | 0.965 | 0.840 | 0.898 |
| XGBoost native NaN | UK 40,963 | 0.964 | 0.944 | 0.883 | 0.928 |
| RF transfer | Global 149k | 0.942 | 0.935 | 0.912 | 0.950 |
| **BERT + XGBoost** | **Global 250k** | **0.965** | **0.985** | **0.897** | **0.948** |
| BioBERT + XGBoost | Global 250k | 0.955 | 0.966 | 0.869 | 0.952 |
| Giulia benchmark | Global 149k | 0.989 | 0.984 | 0.926 | 0.947 |

BERT + XGBoost exceeds Giulia's benchmark on NOVA 2 and NOVA 4.

---

## Novel Contributions

**1. Enhanced FPro formula**
```
FPro_enhanced = 0·p1 + 0.33·p2 + 0.66·p3 + 1.0·p4
```
Improves NOVA 2 vs NOVA 3 separation: Cohen's d 0.844 → 3.736. ANOVA F-statistic 112,998 → 131,507 (+16.4%).

**2. Model confidence framework**
V-shaped relationship between FPro score and prediction certainty. Lowest confidence in FPro range 0.45–0.65 (NOVA 3). Directly informs uncertainty display on foodXchange.

**3. Dual-axis consumer framework**
Combines enhanced FPro with Nutri-Score as separate dimensions. Key finding: no UK food category simultaneously achieves low processing and good nutritional quality.

---

## How to Replicate

### Prerequisites

Python 3.11 is required. Python 3.12+ has compatibility issues with some dependencies.

```bash
git clone git@git.cs.bham.ac.uk:sxn505/dissertation-foodprox.git
cd dissertation-foodprox/Testing_AI4FoodProcessing

python3.11 -m venv foodprox_env
source foodprox_env/bin/activate        # Mac/Linux
# foodprox_env\Scripts\activate         # Windows

pip install pandas pyarrow scikit-learn numpy scipy matplotlib seaborn \
            jupyter ipykernel xgboost imbalanced-learn joblib tqdm \
            tqdm-joblib rapidfuzz
```

### Data

Download the Open Food Facts Parquet file from HuggingFace:

```bash
wget "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet" \
     -O Data/food.parquet
```

This file is excluded from the repository via `.gitignore` due to size (~2GB).

### Step 1 — Build the UK dataset

Run `notebooks/Data_explore.ipynb` top to bottom. Produces:

- `Data/UK_Filtered_test_data_40k.csv` — 41,280 UK products (pragmatic filter, 7 nutrients)
- `Data/uk_strict_filtered.parquet` — 317 UK products (strict filter, 11 nutrients)

### Step 2 — Generate train/test splits

```bash
python Scripts/Make_UK_splits.py
```

Outputs `Models/tuning_data_indexes.csv` and `Models/training_splits.pkl`. All model scripts load these to ensure identical data partitions across experiments.

### Step 3 — Run baseline models

```bash
python Scripts/Explanatory_model_num_of_ingredients.py
python Scripts/Explanatory_model_num_of_additives.py
```

### Step 4 — Run FoodProX nutrient models

```bash
python Scripts/FoodProX_model_11_nutrients.py
python Scripts/FoodProX_model_11_nutrients_and_additives.py
```

### Step 5 — XGBoost with native missing value handling

```bash
python Scripts/splits_and_hyperparameters.py
```

Trains on 40,963 UK products with NaN values handled natively by XGBoost.

### Step 6 — Transfer learning (Random Forest)

```bash
python Scripts/UK_Transfer_FoodProX.py
```

Trains on Giulia's global 149k products (`Data/Filtered_OFF.csv`), evaluates on UK 317. Requires cloning the AI4FoodProcessing repository (see External Repositories below).

### Step 7 — BERT and BioBERT embeddings

Embedding generation requires a GPU. These were generated on University of Birmingham vLab (Tesla T4, ~3.5 hours for 250k products).

```bash
pip install transformers torch
```

Run `notebooks/embedding_generator.ipynb` on a GPU machine. Generates:

```
Global_2026_bert_embeddings.tsv      (~1.5GB)
UK_2026_bert_embeddings.tsv
Global_2026_biobert_embeddings.tsv   (~1.5GB)
UK_2026_biobert_embeddings.tsv
```

Place these in `Data/` before running the transfer scripts.

### Step 8 — BERT + XGBoost and BioBERT + XGBoost transfer

```bash
python Scripts/BERT_UK_transfer.py
python Scripts/BioBERT_XGB_Transfer.py
```

Results saved to `Models/` and `transfer_learning/`.

### Step 9 — Consumer framework and confidence analysis

Run in order:

```bash
jupyter notebook notebooks/fpro_nutriscore_dual_axis.ipynb
jupyter notebook notebooks/confidence_analysis.ipynb
```

Produces all figures in `results/` including the dual-axis scatter plot, category bubble chart, confidence distribution, and V-shape plot.

---

## What Is Not in This Repository

```
food.parquet                         # 2GB+ raw OFF download
Data/Global_2026_*.tsv               # BERT/BioBERT embeddings (~1.5GB each)
Data/Global_2026_Filtered.csv        # 500MB filtered global dataset
Data/Filtered_OFF.csv                # Giulia's global dataset
Models/*_GlobalModel.pkl             # Large trained model files
*.npy                                # Embedding generation checkpoints
foodprox_env/                        # Virtual environment
```

All experiment results are saved as small `.pkl` files and are included.

---

## External Repositories

Clone these alongside the project for full replication:

```bash
git clone https://github.com/menicgiulia/AI4FoodProcessing
git clone https://github.com/menicgiulia/FoodProX-FPro-Score-Generation
```

`AI4FoodProcessing` provides `Data/Filtered_OFF.csv` and the pre-trained model scripts used as baselines. `FoodProX-FPro-Score-Generation` provides the original FPro scoring pipeline and FNDDS training data.

---

## Branches

```
main                                      # Stable submission state
results/transfer-experiment               # RF and nutrient transfer experiments
results/bert-xgb-transfer                 # BERT + XGBoost results
results/biobert-xgb-transfer              # BioBERT + XGBoost results
results/xgb-native-missing-uk             # XGBoost native NaN on 40k UK
results/consumer-framework-and-imputation # Dual-axis framework and CoFID attempt
```

---

## References

- Menichetti et al. (2023). Machine learning prediction of the degree of food processing. *Nature Communications*, 14(1).
- Ispirova, Šebek & Menichetti (2025). Informatics for Food Processing. *AgriFood Informatics*, Royal Society of Chemistry.
- Arora et al. (2024). Machine learning and NLP models to predict the extent of food processing. arXiv:2412.17217.
- Food Standards Agency. (2024). Nutrition Labelling. https://www.food.gov.uk/business-guidance/nutrition-labelling
- Public Health England. (2021). CoFID. https://www.gov.uk/government/publications/composition-of-foods-integrated-dataset-cofid
