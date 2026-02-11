# CDC Diabetes Health Indicators — FAIDM Individual Project

---

## Project Overview

This project performs a comprehensive data mining analysis on the CDC Diabetes Health Indicators Dataset (BRFSS 2015). Following the **CRISP-DM** methodology, the analysis spans exploratory data analysis, unsupervised clustering, association rule mining, binary classification, and multi-class classification to identify diabetes risk patterns and develop predictive models for public health intervention.

## Dataset

**Source:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015  
**Size:** 253,680 survey responses with 22 features  
**Target Variable:** `Diabetes_012` (0 = No Diabetes, 1 = Prediabetes, 2 = Diabetes)

## Project Structure

```
cdc-diabetes-analysis/
├── data/
│   ├── raw/                    # Original CDC dataset
│   └── processed/              # Cleaned, transformed, and exported datasets
├── notebooks/
│   ├── 01_eda_and_preparation.ipynb       # Data understanding, EDA, and feature engineering
│   ├── 02_clustering_and_association.ipynb # Unsupervised learning and association rule mining
│   ├── 03_binary_classification.ipynb     # Binary classification pipeline
│   └── 04_multiclass_classification.ipynb # Multi-class classification and explainability
├── models/                     # Saved model artifacts (joblib)
├── outputs/
│   └── figures/               # Exported visualizations
└── requirements.txt           # Python dependencies
```

## Notebooks

### 1. Data Understanding, EDA & Preparation (`01_eda_and_preparation.ipynb`)
- Statistical profiling (.describe(), .info(), normality testing)
- Target variable distribution and class imbalance assessment
- Correlation analysis (Pearson heatmap, feature-target correlations)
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
- sklearn Pipeline with ColumnTransformer for clean preprocessing
- Cross-validation with StratifiedKFold
- LIME local explanations
- SHAP global and local interpretability analysis
- Final model comparison leaderboard

## Key Techniques

- **CRISP-DM** methodology throughout
- **Composite Health Indicators:** Cardiovascular Risk Score, Lifestyle Balance Score, Healthcare Access Barrier Index
- **Dimensionality Reduction:** PCA with cumulative variance threshold
- **Class Imbalance Handling:** SMOTE resampling
- **Feature Selection:** Filter (correlation), Wrapper (RFE/RFECV), Embedded (tree importances)
- **Model Explainability:** Permutation importance, LIME, SHAP

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

1. Place `CDC Diabetes Dataset.csv` into `cdc-diabetes-analysis/data/raw/`
2. Run notebooks in order (01 → 02 → 03 → 04)
3. Each notebook exports processed data for subsequent stages
