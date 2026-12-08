# ML Scoring Model

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&style=for-the-badge)
![Pandas](https://img.shields.io/badge/pandas-Data%20Analysis-purple?logo=pandas&style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-green?logo=numpy&style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-success?logo=lightgbm&style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-Gradient%20Boosting-yellow?logo=catboost&style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blueviolet?style=for-the-badge&logo=Plotly&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-3775a9?style=for-the-badge&logo=plotly&logoColor=white)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

Machine Learning–based scoring model for risk / propensity / credit-style scoring.
Designed for real-world usage with explainability, stability, and production readiness in mind.

<img width="1375" height="768" alt="B-Score model แบบใช้ Machine learning model ในการพัฒนา" src="https://github.com/user-attachments/assets/96d8358d-a0fb-40fc-92df-e6bb6e4d8848" />

## Overview
A Behavioral Score (B-Score) is a statistical model used to assess the credit risk of existing customers based on their historical behavior with a financial institution. Unlike an Application Score (A-Score), which uses "static" data from the time of enrollment, the B-Score is dynamic, evolving as the customer interacts with the product.

This project builds a **B-Scoring model** using supervised ML to predict a target score (e.g. default risk or probability of default).
The workflow follows industry-standard model development practices.

## Project Structure
```
ml_scoring_model/
├── .devcontainer/
│   └── devcontainer.json                         #Codespaces / Dev Container setup
├── model/ 
│   ├── model.cbm                                 #Trainned model (.cbm)
│   └── model_study.pkl                           #Study parameters (pkl.)
├── notebooks/
│   ├── 01_factor_creation.ipynb
│   ├── 02_data_sampling.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_score_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_io.py                               #R2 connection, load_data() and save_data()
│   ├── create_factors.py
│   ├── modified_sampling.py
│   ├── features_prep.py
│   ├── features_selection.py
│   ├── mixed_matrix.py
│   ├── cluster_analysis.py
│   ├── model_builder.py
│   ├── score_construct.py
│   └── back_testing.py
├── data/
│   └── raw/
│       └── longlistFactor.csv
├── images/                                      #Result charts from 04_score_evaluation
│   ├── classification_monthly.png
│   ├── ks.png
│   ├── roc.png
│   ├── score_dist_all.png
│   ├── score_dist_test.png
│   ├── score_dist_train.png
│   ├── stability_monthly.png
├── CLAUDE.md                                    #Data storage guidelines
├── LICENSE
├── requirements.txt
└── README.md
```

Large datasets are stored in the Cloudflare R2 bucket `ds-data`, not in this repository. They are read and written with `get_connection()`, `load_data()` and `save_data()` from `src/data_io.py`:

| Notebook | Reads | Writes |
|----------|-------|--------|
| 01_factor_creation | `raw/usedcar_transaction` | `processed/behaviour_factors` |
| 02_data_sampling | `processed/behaviour_factors` | `processed/behaviour_train`, `processed/behaviour_test` |
| 03_modeling | `processed/behaviour_train` | `model/model.cbm`, `model/model_study.pkl` |
| 04_score_evaluation | `processed/behaviour_train`, `processed/behaviour_test`, `processed/behaviour_factors` | `processed/behaviour_score` |

## Project Details
### 1. Overview of Behavioral Factors
Raw transaction data is often too granular and noisy for machine learning models. Factor Engineering (or Feature Engineering) is the process of transforming raw logs into meaningful predictors. In this project, factors are generally categorized into the following aspects:

| No. | Aspect | Description |
|------|--------|-------------|
| 1 | Account balance | The total amount of money remaining in a customer’s account (or the total debt owed on a credit line) at a specific point in time. |
| 2 | Due amount | The portion of the total balance that must be paid including; the principal, interest, and fees within the current billing cycle. |
| 3 | Repayment | The act of a borrower paying back the principal and interest on a loan or credit facility. |
| 4 | Delinquency status | A snapshot of how many days a payment is overdue. It is typically measured in Days Past Due (DPD), categorized into buckets. |

### 2. Factors Creation

<p align="center">
<img width="1408" height="768" alt="B-Score model แบบใช้ Machine learning model ในการพัฒนา" src="https://github.com/user-attachments/assets/70111913-c4cc-438c-9831-0bfac837c006" />
</p>

The primary reason for creating behavioral factors is to transform massive, noisy transaction data into dynamic insights that reflect a customer's current financial health. Unlike static application data, behavioral factors capture trends such as shifting spending patterns, declining repayment habits, or increasing credit reliance that allowing the model to detect "early warning signs" months before an actual default occurs.


The example of behavioral factors are listed below:
| No. | Factor | Description |
|------|--------|-------------|
| 1 | avg_bal_3 | The average of account balance over the last 3 months. |
| 2 | max_due_3_to_fin | The maximum due amount over the last 3 months to initial financial amount. |
| 3 | n_fully_pay_3 | The number of months (times) that fully payment made over the last 3 months. |
| 4 | max_del_3 | The maximum delinquency over the last 3 months |

### 3. Modified Train/Test Split

<p align="center">
<img width="1376" height="768" alt="B-Score model แบบใช้ Machine learning model ในการพัฒนา" src="https://github.com/user-attachments/assets/039185c8-1e7e-47aa-ab4c-ef9b5e921320" />
</p>

Unlike a standard train/test split even one stratified on the default rate, the behavioral data is designed to capture granular on transaction level patterns over time. A traditional random split at the record level can lead to data leakage, where a single customer’s history is fragmented across both training and testing sets, resulting in an over optimistic model.


To mitigate this, the modified train/test split of customer level partitioning strategy is implemented to ensure that all records belonging to a specific customer are confined to only one dataset. Furthermore, this split was meticulously balanced to minimize the variance in default rates across both the global population and on a month by month basis, ensuring the model's stability and performance remain consistent over time.

### 4. Model Development
#### 4.1 Features Preparation
The process transforms categorical labels into numerical values using K-Fold Target Encoding. Instead of just calculating a simple average of the target for each category, it uses cross-validation to ensure that the value assigned to a row is calculated from other data "folds." This prevents the model from "cheating" (data leakage) and reduces overfitting. It also uses "smoothing" to balance category means with the global average and smartly fills any missing or new categories with the overall mean.

The process then cleans up numerical data by filling in missing values using MICE (Multiple Imputation by Chained Equations). Rather than just plugging in a static mean or median, it treats every missing value as a target to be predicted by a Bayesian Ridge model based on other available features. It also automatically converts infinite values to nulls so they can be imputed properly, ensuring your final dataset is complete, statistically sound, and ready for feature selection.

<p align="center">
<img width="1408" height="620" alt="B-Score model แบบใช้ Machine learning model ในการพัฒนา" src="https://github.com/user-attachments/assets/d8674e5f-5354-4fbf-94ed-4b0033a08f60" />
</p>

#### 4.2 Features Selection
The automated feature selection is performed by creating a `competition` between your real data and randomized noise. First, it generates shadow features by shuffling the values of your original data to destroy any actual relationship with the target. It then trains a `LightGBM` model on both the real and shadow features combined, measuring their gain importance. The function calculates a selection threshold based on the average performance of these shadow features (scaled by threshold adjustment parameter). Finally, it filters out any original features that did not perform significantly better than the randomized shadows.

<p align="center">
<img width="1408" height="768" alt="B-Score model แบบใช้ Machine learning model ในการพัฒนา" src="https://github.com/user-attachments/assets/f98d0cea-b77f-424d-b0a7-084abd181094" />
</p>

#### 4.3 Cluster Analysis and Pilot Model
This step represents an advanced feature selection pipeline designed to eliminate data redundancy using a combination of statistical clustering and machine learning. It follows a 3 steps logical flow:

1. Grouping Redundant Variables (Hierarchical Clustering): The cluster analysis calculates a "Distance Matrix" based on feature correlations. If features are highly correlated (e.g., > 70%), they are considered redundant and grouped into the same cluster.
2. Evaluating real impact (SHAP Importance): The shap model builds a quick "Pilot Model" using `CatBoost`. Instead of just looking at linear correlations, it uses **SHAP Importance** to measure how much each feature actually contributes to the model's predictions. This ensures that we know which variables are truly powerful and which are just noise.
3. Smart Representative Selection: The function is the final decision-maker. It looks at each cluster and picks the "Best Representative" based on two main criteria 1) Performance: It prioritizes the feature with the highest SHAP Score within its cluster. 2) Diversity: It ensures that different feature groups are represented, dropping the redundant "weaker" versions. As a result, the high performing list of features while dropping the redundant ones to prevent overfitting.

<p align="center">
<img width="1408" height="768" alt="B-Score model แบบใช้ Machine learning model ในการพัฒนา" src="https://github.com/user-attachments/assets/a8f176e8-6e48-4cb3-84ce-7ec9fe9e1ee1" />
</p>

#### 4.4 Training Model
The `run_optuna` function automates hyperparameter optimization for a CatBoost classifier by integrating Optuna with a 5-fold Stratified Group K-Fold cross-validation strategy, where all rows of a contract are kept in the same fold to prevent leakage between folds. It specifically addresses class imbalance by dynamically calculating a `scale_pos_weight` and explores a multi-dimensional search space—including iterations, depth, and learning rate—to maximize the mean AUC score. After completing the specified trials, the function automatically re-fits the model using the optimal parameters on the entire training dataset, returning both the finalized production-ready model and the detailed optimization study object.

The final model uses 6 features, one per cluster (cluster distance threshold 0.7):

| No. | Factor | Description |
|------|--------|-------------|
| 1 | max_due_3 | The maximum due amount over the last 3 months. |
| 2 | avg_bal_12_to_max_bal_12 | The average balance over the last 12 months to the maximum balance over the last 12 months. |
| 3 | avg_pay_12_to_due | The average repayment over the last 12 months to the due amount. |
| 4 | del5 | The delinquency status lagged 5 months. |
| 5 | min_pay_3_to_due | The minimum repayment over the last 3 months to the due amount. |
| 6 | n_month_last_30 | The number of months since the last status of 30 days past due or more (0 if never reached). |

The best of 20 Optuna trials gives a cross-validated AUC of 91.85% (depth 5, 665 iterations, learning rate 0.0305).

<p align="center">
<img width="1408" height="768" alt="B-Score model แบบใช้ Machine learning model ในการพัฒนา" src="https://github.com/user-attachments/assets/57e84f94-b2c9-4cf0-bd19-adcb5e797c0d" />
</p>

### 5. Score Development

<p align="center">
<img width="1408" height="768" alt="B-Score model แบบใช้ Machine learning model ในการพัฒนา" src="https://github.com/user-attachments/assets/972af4ae-d39d-41f9-91a3-d9a78b8549c6" />
</p>

#### 5.1 Optimized Base Odds and Point of Double Odds (PDO)
* Calculate Natural Odds: Analyzes the target variable ($y$) to find the ratio of "Good" vs "Bad" customers in the real world.
* Optimization Loop: Tests PDO values from 10 to 100 (step 5) and keeps those where at most 1% of scores are capped at the limits (0 or 850). Among them, it picks the PDO with the widest spread of the narrower class, the smaller of the standard deviations of "Good" and "Bad" scores, so that both distributions are spread out.

#### 5.2 The Core Transformation
The engine uses a logarithmic transformation to ensure that as risk decreases, the score increases. The Math Behind the Score:
* Factor: $PDO / \ln(2)$ - Determines how many points represent a doubling of odds.
* Offset: $BaseScore - (Factor \times \ln(BaseOdds))$ - Sets the starting point of the scale.
* Odds Calculation: $(1 - P) / P$ - Converts probability of default into **"Good"** odds.
> Note: The model is trained with a class weight $w$ on the "Bad" class, which multiplies the predicted odds of bad by $w$. Before scoring, the log-odds are corrected by $\ln(w)$ so that the predicted probability matches the actual bad rate that the base odds are taken from. The same correction is applied to the SHAP base value, so the feature points still add up to the model score.
> Note: that we calculated the good oods by fixing the direction of risk; the higher risk corresponds to a lower score, and the lower risk to a higher score.
* ✅ Final Score: $Offset + (Factor \times \ln(Odds))$
> Note: Therefore, the final score formula must be used (+) operation to retain the score direction as our expectation.

⚠️ However, if the odds are calculated using a **"Bad"** odds formulation by $P / (1 - P)$, the directionality where a higher score corresponds to lower risk must be preserved by applying a negative sign (−) in the final score formula as $Offset - (Factor \times \ln(Odds))$.

#### 5.3 Segmentation & Binning
_Goal: Categorize scores into actionable risk bands._

Once scores are generated, we must decide how to group them. This code supports three distinct strategies:
* 📏 Equal Interval: Splits the score range (e.g., 300–850) into equal-sized chunks.
* 👥 Quantile (Equal Population): Ensures each "bin" or "grade" has the same number of customers.
* 🔔 Normal Distribution: Uses statistical probability (mean and standard deviation) to set cut-points, focusing more resolution around the average.

The cut-points are computed once on the training data with `find_cutpoints()`, with the outer edges widened to 0 and 850, and then applied unchanged to the testing data and all new scores, so the same score always falls into the same band.

#### 5.4 Back-testing
* **AUC and GINI**: Measures the discriminatory power of the risk bands by comparing the actual discrimination of the risk bands with the discrimination of a perfect model.
* **KS Statistic**: Measures the maximum separation between the cumulative distributions of Good and Bad customers.
* **PSI**: Measure the distributional shift with respect to a risk bands between two sets of populations

### 6. Result
The score distribution of the combined training and testing data is displayed below:
<p align="center">
<img width="989" height="590" alt="Score distribution of Good and Bad customers" src="images/score_dist_all.png" />
</p>

The overall statistical tests by AUC, GINI, and KS are shown below:
| Statistic | AUC | GINI | KS |
|-----------|-----| ---- | -- |
| Result | ✅ 91.82% | ✅ 83.64% | ✅ 70.09% |

> Note: The statistics are measured on the 8 score bands (equal interval) over the combined training and testing data. The band cut-points are fixed on the training data (437, 496, 555, 614, 673, 732, 791, with outer edges at 0 and 850) and reused for the testing data and all new scores. The scorecard uses a base score of 600, base odds of 22 and a PDO of 35. Scores range from 378 to 850, with 0.51% of the training data capped at the limits.

<p align="center">
<img width="989" height="590" alt="ROC curve of the score bands" src="images/roc.png" />
<img width="989" height="590" alt="KS of the score bands" src="images/ks.png" />
</p>

The back-testing in the monthly interval (same as development) are displayed below:
<p align="center">
<img width="1718" height="399" alt="Monthly AUC, GINI and KS" src="images/classification_monthly.png" />
</p>

> Note: The score bands classify risk well throughout the period, with monthly AUC around 88%–93%.

<p align="center">
<img width="1176" height="399" alt="Monthly PSI and score band proportions" src="images/stability_monthly.png" />
</p>

> Note: PSI stays in the stable zone throughout the period. The very first historical points are slightly less stable.

## License
MIT · Built for learning purposes
