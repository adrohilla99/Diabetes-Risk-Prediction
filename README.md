# CDC Diabetes Health Indicators - FAIDM Individual Assignment

**Module:** WM9QG-15 Fundamentals of AI and Data Mining (FAIDM)  
**Dataset:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015  
**Methodology:** CRISP-DM

---

## Project Overview

This project performs a comprehensive data mining analysis on the CDC Diabetes Health Indicators Dataset (BRFSS 2015). Following the **CRISP-DM** methodology, the analysis spans exploratory data analysis, unsupervised clustering, association rule mining, binary classification, and multi-class classification to identify diabetes risk patterns and develop predictive models for public health intervention.

## Dataset

**Source:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015  
**Size:** 253,680 survey responses with 22 features  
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
        └── figures/               # Exported visualizations
```

## Notebooks

### 1. Data Understanding, EDA & Preparation (`01_eda_and_preparation.ipynb`)
- Statistical profiling (.describe(), .info(), normality testing)
- Target variable distribution and class imbalance assessment
- Correlation analysis (Pearson heatmap, feature-target correlations)
- Variance Inflation Factor (VIF) analysis for multicollinearity quantification
- Univariate and bivariate analysis of key risk factors
- Data quality audit (missing values, duplicates, outliers)
- Feature engineering (composite health indices, discretization)
- Feature scaling (StandardScaler, RobustScaler comparison)
- PCA dimensionality reduction for clustering
- Transaction matrix creation for Apriori
- Export of processed datasets for downstream notebooks

### 2. Clustering & Association Rule Mining (`02_clustering_and_association.ipynb`)
- K-Means clustering with Elbow method and Silhouette analysis
- DBSCAN density-based clustering for comparison
- Cluster profiling and patient segment interpretation
- Hierarchical clustering (dendrogram analysis)
- Association rule mining (Apriori algorithm)
- Frequent itemset discovery and rule filtering (support, confidence, lift)
- Export of enriched dataset with cluster labels

### 3. Binary Classification (`03_binary_classification.ipynb`)
- Binary target creation (Diabetic/Non-Diabetic)
- Train/test split with stratification
- Handling class imbalance with SMOTE
- Baseline models: Logistic Regression, Decision Tree, Random Forest
- Hyperparameter tuning with GridSearchCV
- Recursive Feature Elimination (RFE/RFECV)
- Threshold optimization for recall maximization
- Model comparison (accuracy, F1, recall, precision, ROC-AUC)
- Confusion matrix analysis

### 4. Multi-Class Classification & Explainability (`04_multiclass_classification.ipynb`)
- Three-class prediction (Healthy, Prediabetes, Diabetes)
- Ensemble methods: Bagging, Boosting (AdaBoost, Gradient Boosting), Stacking, Voting
- XGBoost with multi-class objective
- Hyperparameter tuning with GridSearchCV
- Cross-validation with StratifiedKFold
- LIME local explanations
- SHAP global and local interpretability analysis
- Ethical considerations, fairness analysis, and deployment safeguards
- Binary vs multi-class cross-notebook comparison
- Final model comparison leaderboard

## Key Techniques

- **CRISP-DM** methodology throughout
- **Composite Health Indicators:** Cardiovascular Risk Score, Lifestyle Balance Score, Healthcare Access Barrier Index, Total Distress Ratio
- **Dimensionality Reduction:** PCA with cumulative variance threshold
- **Class Imbalance Handling:** SMOTE resampling
- **Feature Selection:** Filter (correlation), Wrapper (RFE/RFECV), Embedded (tree importances)
- **Model Explainability:** Permutation importance, LIME, SHAP
- **Ethical Analysis:** Self-report bias assessment, fairness auditing considerations, responsible deployment safeguards

## Key Findings

| Aspect | Result |
|---|---|
| **Dataset** | 253,680 → 229,781 records after deduplication (9.42% duplicates removed) |
| **Class Distribution** | Healthy 82.7%, Diabetes 15.3%, Prediabetes 2.0% |
| **Best Clustering** | Agglomerative (silhouette 0.284); K-Means (k=2) reveals Healthy Active (6.8% diabetes) vs High-Risk Chronic (29.6% diabetes) |
| **Strongest Association Rules** | Age_Group_Young_Adult → No_Diabetes (lift ≤ 2.01); zero rules predict Prediabetes |
| **Best Binary Classifier** | Logistic Regression at threshold 0.40 — 83.9% Diabetes recall |
| **Best Multi-class Classifier** | Voting Classifier (F1-weighted 0.808); AdaBoost achieves best Diabetes recall (64.4%) |
| **Explainability** | SHAP and LIME converge on Age, GenHlth, Income, and BMI as top predictors |
| **Structural Limitation** | Prediabetes (2.0% prevalence) is undetectable by all models — a data limitation, not a modelling failure |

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
