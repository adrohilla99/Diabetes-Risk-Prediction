# CDC Diabetes Health Indicators - FAIDM Individual Assignment

**Module:** WM9QG-15 Fundamentals of AI and Data Mining (FAIDM)  
**Dataset:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015  
**Methodology:** CRISP-DM

---

## Project Overview

This project performs a comprehensive data mining analysis on the CDC Diabetes Health Indicators Dataset (BRFSS 2015). Following the **CRISP-DM** methodology, the analysis spans exploratory data analysis, unsupervised clustering, association rule mining, binary classification, and multi-class classification to identify diabetes risk patterns and develop predictive models for public health intervention.

## Dataset

**Source:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015  
**Size:** 253,680 survey responses with 22 features (all `float64`)  
**Target Variable:** `Diabetes_012` (0 = No Diabetes, 1 = Prediabetes, 2 = Diabetes)

## Project Structure

```
├── .gitignore
├── README.md
├── requirements.txt               # Python dependencies
└── cdc-diabetes-analysis/
    ├── data/
    │   ├── raw/                    # Original CDC dataset
    │   └── processed/              # Cleaned, transformed, and exported datasets
    ├── models/                     # Saved model artifacts (pickle)
    ├── notebooks/
    │   ├── 01_eda_and_preparation.ipynb       # Data understanding, EDA, and feature engineering
    │   ├── 02_clustering_and_association.ipynb # Unsupervised learning and association rule mining
    │   ├── 03_binary_classification.ipynb     # Binary classification pipeline
    │   └── 04_multiclass_classification.ipynb # Multi-class classification and explainability
    └── outputs/
        └── figures/               # Exported visualisations
```

## Notebooks

### 1. Data Understanding, EDA & Preparation (`01_eda_and_preparation.ipynb`)

- Statistical profiling (`.describe().T`, `.dtypes`, unique value counts per column)
- Kolmogorov–Smirnov normality testing (all 6 continuous/ordinal features failed, p < 0.001)
- Target variable distribution and class imbalance assessment (46.1:1 majority-to-minority ratio)
- Correlation analysis (Pearson heatmap, top 10 feature–target correlations)
- Variance Inflation Factor (VIF) analysis — all features below VIF 2, no multicollinearity
- Univariate and bivariate analysis of key risk factors
- Data quality audit (0 missing values; 23,899 duplicates / 9.42% removed; IQR-based BMI outlier analysis — 2.45% retained)
- Feature engineering — 4 composite health indices + discretised categorical features
- Feature scaling (StandardScaler vs. RobustScaler comparison; StandardScaler selected)
- PCA dimensionality reduction (95% variance threshold → all 7 components retained; no reduction achieved)
- SMOTE preview (before/after class distribution demonstration)
- Transaction matrix creation for Apriori (229,781 × 32)
- Export of 4 processed datasets for downstream notebooks

### 2. Clustering & Association Rule Mining (`02_clustering_and_association.ipynb`)

- K-Means clustering with Elbow method (k = 2–10) and Silhouette analysis
- DBSCAN density-based clustering (eps/min_samples grid search on 15k sample)
- Hierarchical clustering — dendrogram analysis + Agglomerative (Ward linkage, 20k sample)
- Three-method comparison (Silhouette, Calinski-Harabasz, Davies-Bouldin)
- **K-Means (k=2) selected** as best segmentation based on clinical balance, scalability, and interpretability
- Cluster profiling — Healthy Active (62.9%, 6.82% diabetes rate) vs. High-Risk Chronic (37.1%, 29.60% diabetes rate)
- Association rule mining (Apriori: min_support=0.10, max_len=4 → 2,015 frequent itemsets, 7,785 rules, 1,746 strong rules)
- Zero rules predict Prediabetes (1.83% prevalence below support threshold)
- Export of enriched dataset with cluster labels and patient personas

### 3. Binary Classification (`03_binary_classification.ipynb`)

- Binary target: `Diabetes_Binary` (0 = Healthy, 1 = Prediabetes or Diabetes); positive rate 17.29%
- Train/test split (80/20, stratified, random_state=42)
- SMOTE on training data only (152,043 per class)
- Alternative resampling strategies discussed (ADASYN, Borderline-SMOTE, undersampling, cost-sensitive learning) — SMOTE retained
- Feature selection with RFECV (optimal 9 features identified; full 25-feature set retained for modelling)
- Baseline models: Logistic Regression, Decision Tree, Random Forest
- Hyperparameter tuning with GridSearchCV (5-fold stratified CV, scoring=recall)
- Threshold optimisation (0.10–0.90 range, precision ≥ 0.30 constraint)
- ROC-AUC analysis with per-model curves (LR: 0.8045, RF: 0.8027, DT: 0.5907)
- Cross-validation stability — standard CV vs. leak-free SMOTE CV (imblearn Pipeline); LR showed minimal leakage (Δ = +0.015) while tree models showed significant inflation (Δ > 0.5)
- Confusion matrix analysis
- **Best model: Logistic Regression (tuned) at threshold 0.40** — 83.91% Diabetes recall, AUC 0.8045

### 4. Multi-Class Classification & Explainability (`04_multiclass_classification.ipynb`)

- Three-class prediction (Healthy 82.71%, Prediabetes 2.01%, Diabetes 15.27% post-dedup)
- SMOTE (`sampling_strategy='not majority'`) — all classes equalised to 152,043
- Baseline models: Logistic Regression, Decision Tree, Random Forest
- Ensemble methods: Bagging, AdaBoost, Gradient Boosting, Stacking, Voting (Soft)
- XGBoost with multi-class objective (`multi:softprob`) — default and GridSearchCV-tuned variants
- 10-model leaderboard comparison by F1-weighted and per-class recall
- Confusion matrix analysis (XGBoost Tuned, Stacking, Voting)
- Permutation importance — top features: BMI, GenHlth, Age, Cardiovascular_Risk_Score, HighBP
- LIME local explanations — 3 instances: correctly classified Diabetes, misclassified Prediabetes, correctly classified Healthy
- SHAP global importance — top features: Age, GenHlth, Income, BMI, Education, Cardiovascular_Risk_Score
- SHAP beeswarm (Diabetes class) and force plot analysis
- Binary vs multi-class comparison and two-stage deployment recommendation
- Ethical considerations: temporal drift, self-report bias, fairness/equity concerns (Income/Education as top SHAP features), responsible deployment safeguards
- **Best model: Voting Classifier (Soft)** — F1-weighted 0.808, Diabetes recall 0.413
- **Best Diabetes recall: AdaBoost** — 0.644 (at lower F1-weighted 0.77)

## Key Techniques

- **CRISP-DM** methodology throughout
- **Composite Health Indices:** `Cardiovascular_Risk_Score`, `Lifestyle_Balance_Score`, `Healthcare_Access_Barrier`, `Total_Distress_Ratio`
- **Dimensionality Reduction:** PCA with 95% cumulative variance threshold
- **Class Imbalance Handling:** SMOTE resampling (with leak-free CV validation)
- **Feature Selection:** Filter (Pearson correlation), Wrapper (RFECV — 9 optimal features), Embedded (tree importances)
- **Cross-Validation:** Leak-free SMOTE CV pipeline (imblearn Pipeline), StratifiedKFold stability analysis
- **Model Explainability:** Permutation importance, LIME (local), SHAP (global + local)
- **Ethical Analysis:** Self-report bias assessment, fairness auditing considerations (Income/Education bias), responsible deployment safeguards

## Key Findings

| Aspect | Result |
|---|---|
| **Dataset** | 253,680 → 229,781 records after deduplication (23,899 duplicates, 9.42% removed) |
| **Class Distribution (raw)** | No Diabetes 84.24%, Diabetes 13.93%, Prediabetes 1.83% |
| **Class Distribution (post-dedup)** | Healthy 82.71%, Diabetes 15.27%, Prediabetes 2.01% |
| **Top Correlated Features** | GenHlth (0.303), HighBP (0.272), BMI (0.224), DiffWalk (0.224), HighChol (0.209) |
| **VIF** | All features below 2.0 — no multicollinearity |
| **Best Clustering** | K-Means (k=2, silhouette 0.208) — Healthy Active (6.82% diabetes) vs. High-Risk Chronic (29.60% diabetes) |
| **Clustering Comparison** | K-Means sil=0.208, DBSCAN sil=0.254, Agglomerative sil=0.284; K-Means chosen for clinical balance and scalability |
| **Strongest Association Rules** | {Age_Group_Young_Adult} → {NormalChol, No_Diabetes, NormalBP} (lift 2.01, confidence 70.7%) |
| **Prediabetes Rules** | Zero rules generated — prevalence below 10% min_support threshold |
| **Best Binary Classifier** | Logistic Regression (tuned) at threshold 0.40 — Recall 0.839, AUC 0.805, F1 0.453 |
| **SMOTE Leakage** | LR: Δ = +0.015 (robust); DT: Δ = +0.512; RF: Δ = +0.529 (significant inflation) |
| **Best Multi-class (F1)** | Voting Classifier Soft (F1-weighted 0.808, Diabetes recall 0.413) |
| **Best Diabetes Recall** | AdaBoost (0.644 Diabetes recall, F1-weighted 0.77) |
| **Best Prediabetes Recall** | Logistic Regression (0.309) — all other models ≈ 0.00 |
| **Explainability** | SHAP and LIME partially align — both identify BMI and GenHlth as key; SHAP emphasises Age and Income globally, LIME highlights Healthcare_Access_Barrier and NoDocbcCost locally |
| **Structural Limitation** | Prediabetes (2.01% prevalence) is undetectable by all models — a data limitation, not a modelling failure |
| **Deployment Recommendation** | Two-stage pipeline: Binary LR screening (84% sensitivity) → Voting Classifier for 3-tier risk stratification |

## Requirements

**Python 3.11+** is required.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## Usage

1. Place `CDC Diabetes Dataset.csv` into `cdc-diabetes-analysis/data/raw/`
2. Run notebooks sequentially (01 → 02 → 03 → 04); each exports processed data for subsequent stages
3. Trained models and scalers are saved to `cdc-diabetes-analysis/models/`
4. All figures are exported to `cdc-diabetes-analysis/outputs/figures/`
