# Customer Retention Analytics — Telco Customer Churn Prediction

An end-to-end machine learning project using the IBM Telco Customer Churn dataset. The workflow covers data understanding, cleaning, exploratory analysis, feature engineering, preprocessing, model comparison, threshold selection, and batch inference.

> **Evaluation note:** The test split was inspected during model comparison and exploratory threshold analysis. Its metrics are reported as exploratory results, not as an untouched or independent final estimate. Training-set cross-validation provides the cleaner comparison of the candidate models; the test metrics are exploratory because the split was previously inspected.

## Project Snapshot

- **Dataset:** 7,043 customers and 21 original columns.
- **Selected model:** Logistic Regression in a scikit-learn pipeline.
- **Selected threshold:** 0.30, chosen from training-set out-of-fold predictions under a recall-focused cost assumption.
- **Baseline cross-validation:** mean Recall 0.532 and mean ROC-AUC 0.846 across five stratified folds.
- **Exploratory test-split result at threshold 0.30:** Recall 0.751, Precision 0.525, F1-score 0.618, ROC-AUC 0.842, Accuracy 0.754.
- **Business impact:** No retention campaign, revenue improvement, or operational business impact has been measured.

## Business Problem and Working Assumption

Customer churn can create lost recurring revenue and additional customer-acquisition costs. A model that identifies customers who may churn could help a retention team prioritize further investigation or outreach.

For this project, we use the working assumption that missing a potential churner (a false negative) is more costly than contacting a customer who would have stayed (a false positive). This assumption motivates giving Recall particular attention and selecting a threshold below 0.50.

The cost difference has not been quantified using retention-contact costs, customer lifetime value, or campaign results. The threshold is therefore a modeling choice based on an explicit assumption—not a proven business optimum.

## Dataset

Source: [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The original dataset contains 7,043 customers and 21 columns covering demographics, account details, subscribed services, and the target variable, `Churn`. Approximately 26.5% of customers in the dataset churned.

The CSV files are not included in this repository because the source listing does not clearly establish redistribution permission. To reproduce the analysis, obtain the dataset directly from the original Kaggle listing, review and accept its current terms, and place the downloaded file at `data/raw/Telco-Customer-Churn.csv`. Create the `data/raw/` and `data/processed/` directories locally if they do not exist. The notebooks generate the processed files during the workflow.

## Workflow

### 1. Data Understanding

- Inspected the dataset's dimensions, data types, summary statistics, and target distribution.
- Identified that `TotalCharges` was stored as text because the raw data contains blank or whitespace-only values.
- Confirmed that the target is moderately imbalanced: approximately 73.5% stayed and 26.5% churned.

### 2. Exploratory Data Analysis

Explored churn patterns across contract type, internet service, payment method, tenure, monthly charges, and customer characteristics. Chi-square tests were used for categorical variables and Mann–Whitney U tests for numerical comparisons.

Examples of observed associations:

- Month-to-month customers had a higher observed churn rate than customers on longer contracts.
- Fiber optic customers had a higher observed churn rate than DSL customers.
- Customers who churned had a shorter median tenure (about 10 months) than customers who stayed (about 38 months).
- Median monthly charges were higher among customers who churned (about $79.65) than among customers who stayed (about $64.43).

These are descriptive associations in this dataset. They do not establish why customers churn, prove causation, or show that changing any one feature would reduce churn. Explanations such as price sensitivity or service-quality problems would require additional evidence.

### 3. Data Cleaning

- Found no duplicate rows.
- Identified 11 blank or whitespace-only values in `TotalCharges`.
- Verified that all 11 affected records had zero tenure.
- Converted the column to numeric and replaced only those verified zero-tenure blanks with 0.
- Standardized column names to lowercase `snake_case`.

The cleaning notebook now checks this assumption explicitly. Unexpected non-numeric values or missing charges for customers with non-zero tenure raise an error instead of being silently replaced with zero.

### 4. Feature Engineering

Created five features:

- `total_services`
- `is_new_customer`
- `tenure_group`
- `streaming_services`
- `has_security_services`

The redundant No internet service category was merged into No for relevant service columns before encoding. These service categories repeated information already represented by the internet-service feature. Consolidating them reduced redundant encoded indicators and made the Logistic Regression coefficients easier to interpret; it was an interpretability improvement, not a material performance improvement.

This project performs feature engineering; it does **not** implement a separate formal feature-selection procedure such as SelectKBest or RFE.

### 5. Preprocessing

- Separated the target from the predictors.
- Used a stratified 80/20 train/test split.
- Applied one-hot encoding to categorical features and scaling to numerical features using a `ColumnTransformer`.
- Kept preprocessing inside the model pipeline so it is fitted within each training fold during cross-validation, reducing preprocessing leakage.

### 6. Baseline Model Comparison

Three baseline classifiers were evaluated using the same 5-fold stratified cross-validation strategy on the training data. The table reports the mean and standard deviation across folds.

| Model | Recall | Precision | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.532 ± 0.036 | 0.675 ± 0.022 | 0.595 ± 0.025 | 0.846 ± 0.012 |
| Decision Tree | 0.496 ± 0.028 | 0.489 ± 0.025 | 0.493 ± 0.025 | 0.655 ± 0.018 |
| Random Forest | 0.485 ± 0.013 | 0.638 ± 0.037 | 0.551 ± 0.020 | 0.822 ± 0.011 |

Logistic Regression had the strongest baseline cross-validation results across these reported metrics. Random Forest was then tuned with `GridSearchCV` using 5-fold cross-validation and Recall as the search metric.

The best Random Forest configuration included:

- `n_estimators=200`
- `max_depth=10`
- `min_samples_leaf=2`
- `min_samples_split=5`
- `max_features='sqrt'`

Tuning increased mean Random Forest Recall from 0.485 to 0.500 (approximately 0.4997). This remained below Logistic Regression's mean cross-validation Recall of 0.532.

**Model choice:** Logistic Regression was retained as the selected candidate. The training-set cross-validation results support this choice, while earlier test-set comparisons also informed the exploration. Because the test split was inspected, it cannot be treated as independent evidence.

### 7. Threshold Selection

A default threshold of 0.50 does not necessarily reflect the project's recall-focused objective. To compare alternative thresholds, out-of-fold probabilities were generated with 5-fold cross-validation on the training data.

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.50 | 0.675 | 0.532 | 0.595 |
| 0.45 | 0.632 | 0.591 | 0.611 |
| 0.40 | 0.602 | 0.652 | 0.626 |
| 0.35 | 0.572 | 0.711 | **0.634** |
| 0.30 | 0.537 | **0.753** | 0.627 |

A threshold of 0.35 produced the highest F1-score. However, 0.30 was selected because it increased Recall by 4.2 percentage points compared with 0.35, while reducing Precision by 3.5 percentage points. This choice follows the project's unquantified assumption that missing a potential churner is more costly than an unnecessary retention contact.

**Important limitation:** These out-of-fold predictions were used to select the threshold and report the table. The values are threshold-tuning results, not an independent or unbiased estimate of final generalization performance.

### 8. Exploratory Test-Split Results

The test split was not used to fit the models, but it was inspected during earlier model comparisons and exploratory threshold analysis. It is therefore not an untouched test set.

At the selected threshold of 0.30, the previously inspected test split produced:

| Metric | Exploratory result |
|---|---:|
| Accuracy | 0.754 |
| Precision | 0.525 |
| Recall | 0.751 |
| F1-score | 0.618 |
| ROC-AUC | 0.842 |

The confusion matrix was:

| | Predicted Stay | Predicted Churn |
|---|---:|---:|
| Actual Stay | 781 | 254 |
| Actual Churn | 93 | 281 |

The model identified 281 of the 374 churners in this split and missed 93. It also flagged 254 customers who did not churn.

These numbers describe the selected model and threshold on this particular split. Because the split was previously inspected, they should not be presented as an independent final performance estimate or as proof of business impact.

## Model Coefficients

The Logistic Regression coefficients describe conditional associations learned by this fitted model. They do not establish causal effects or measure absolute real-world business importance.

| Feature | Coefficient | Association with predicted churn |
|---|---:|---|
| Fiber optic internet | +0.949 | Higher |
| Month-to-month contract | +0.671 | Higher |
| Tenure | -1.117 | Lower |
| No internet service | -1.076 | Lower |
| Two-year contract | -0.859 | Lower |

Coefficient magnitudes depend on the model, feature encoding, and scaling. They should be interpreted within this pipeline, not as direct measures of business impact.

## Business Hypotheses and Possible Next Steps

The observed patterns can help prioritize questions for further investigation:

1. Investigate whether the higher churn association among Fiber optic customers is related to service reliability, support experience, pricing, or other factors.
2. Examine why month-to-month customers have higher observed churn and whether switching flexibility or other differences explain the association.
3. If appropriate, test carefully designed longer-term contract offers and measure their incremental effect and cost.
4. Evaluate whether targeted support or security trials improve retention through a controlled experiment.
5. Before any recurring risk-based outreach process, validate the model on genuinely new data and track contact costs and customer outcomes.

These are hypotheses and possible experiments—not proven causes or validated interventions. No retention campaign, revenue increase, churn reduction, or customer-lifetime-value impact has been measured.

## Batch Prediction

The inference script accepts a CSV with the original Telco customer columns, applies the required cleaning and feature engineering, loads the saved Logistic Regression pipeline, and returns a churn probability and label.

### Environment setup

Python 3.12 was used for the current project environment.

```bash
python -m venv .venv
```

Activate the environment, then install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run predictions

```bash
python src/predict.py --input path/to/your_customers.csv --output path/to/churn_predictions.csv
```

Replace `path/to/your_customers.csv` with the path to your own customer CSV. If `--output` is omitted, predictions are written to `data/processed/churn_predictions.csv` (the directory must exist).

The output contains the original customer columns plus:

- `churn_probability`
- `churn_prediction` (0 or 1)
- `churn_label` (Stay or Churn)

The script applies the selected 0.30 threshold by default. This is a batch-inference example, not a deployed production service.

## Project Structure

```text
Customer-retention-analytics/
├── data/
│   ├── raw/
│   │   ├── Telco-Customer-Churn.csv
│   │   └── new_customers.csv
│   └── processed/
│       ├── customer_churn_clean.csv
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── models/
│   ├── churn_model_logreg.pkl
│   ├── preprocessor.joblib
│   └── model_metadata.txt
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_Exploratory_data_analysis.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_preprocessing.ipynb
│   └── 05_model_training_and_evaluation.ipynb
├── src/
│   └── predict.py
├── LICENSE
├── requirements.txt
└── README.md
```

## Model Artifacts

- models/churn_model_logreg.pkl contains the complete fitted Logistic Regression pipeline, including its fitted preprocessing steps. This is the artifact loaded by the inference script.
- models/preprocessor.joblib is an unfitted preprocessing template saved in the preprocessing notebook before the model-training workflow. It is not loaded separately by the inference script.
- models/model_metadata.txt records the selected threshold, cross-validation context, threshold-tuning results, and exploratory test-split metrics.

## Tech Stack

Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Joblib, and Jupyter.

## Dataset Licensing

The dataset is obtained from the Kaggle listing linked above. That listing attributes the data files to the original authors and does not display a clear open-data license. The MIT license in this repository applies to the project code; it does not automatically grant permission to redistribute the third-party dataset.

Before making the repository public or continuing to distribute the data files, review the dataset's terms and confirm that redistribution is permitted. If permission is unclear, remove the raw and derived dataset files from the public repository and document how users can obtain the data from the original source.

## Limitations

- The held-out test split was inspected during model comparison and exploratory threshold analysis; there is no untouched independent test estimate in the current project.
- The out-of-fold predictions used for threshold selection are also the basis for the reported threshold comparison. Those values are not independent final estimates.
- The threshold reflects an assumed cost preference. No actual retention-contact costs, customer lifetime value, or cost-benefit analysis were available.
- EDA and model coefficients show associations, not causal explanations.
- Feature engineering was performed, but no separate formal feature-selection method was used.
- Only Logistic Regression, Decision Tree, and Random Forest were evaluated; other model families were not explored.
- The inference script supports batch scoring, but no API, user interface, scheduled scoring process, or production deployment has been implemented.
- Model performance and business impact should be reassessed on genuinely new data before operational use.

## Future Improvements

- Evaluate the frozen workflow on a genuinely new, untouched dataset or design a nested cross-validation procedure before further model selection.
- Quantify false-positive and false-negative costs using retention costs and customer lifetime value.
- Test whether the proposed retention interventions produce measurable incremental improvements.
- Explore additional model families and feature-selection methods if they address a clear evaluation need.
- Add deployment, monitoring, and data-drift checks only after the model demonstrates value on new data.

## License

The project code is released under the MIT License. See the LICENSE file. The third-party dataset is subject to its own terms; see Dataset Licensing above.
