# AI Task 1: Industrial Machine Failure Prediction Using Machine Learning

## 1. Understanding of the Data

### Project Overview

This project focuses on predicting industrial machine failures using Machine Learning. The dataset contains operational information about industrial machines, including air temperature, process temperature, rotational speed, torque, and tool wear.

The objective is to develop a machine learning classification model that predicts whether a particular machine operation will result in failure based on its operational measurements.

### Problem Statement

Unexpected machine failures in industrial environments can lead to production downtime, increased maintenance costs, and reduced operational efficiency.

The objective is to build a supervised machine learning model that identifies potential machine failures using historical operational data.

This is a **Binary Classification Problem**, where:

- `0` – No Machine Failure
- `1` – Machine Failure

### Dataset Description

The dataset contains approximately 10,000 records, where each row represents one industrial machine operation.

The dataset includes the following features:

| Feature | Description |
|---|---|
| Operation ID | Unique identifier for each operation |
| Product ID | Unique identifier for each product |
| Type | Categorical machine/product type |
| Air Temperature | Temperature of the surrounding air |
| Process Temperature | Temperature during the manufacturing process |
| Rotational Speed | Rotational speed of the machine |
| Torque | Torque applied during machine operation |
| Tool Wear | Tool wear measurement |
| Failure | Target variable indicating machine failure |
| Failure Type | Text description of failure status |

**Target Variable:** `Failure`

The target variable indicates whether a machine operation resulted in failure (0 or 1).

## 2. Data Preprocessing and Feature Handling

The following preprocessing steps were performed to prepare the dataset for machine learning:

1. **Data Loading:** Loaded the CSV dataset using Pandas.
2. **Data Inspection:** Inspected the dataset using `head()`, `info()`, and `describe()` to understand its structure, data types, and statistical information.
3. **Missing Values:** Checked for missing values in the dataset.
4. **Duplicate Records:** Checked for duplicate entries and handled them where necessary.
5. **Feature Selection:** Removed irrelevant identifier columns such as Operation ID and Product ID.
6. **Target Leakage Prevention:** Excluded the failure-description text column because it could directly reveal the target outcome.
7. **Categorical Encoding:** Converted categorical features such as Type into numerical representations using an appropriate encoding technique.
8. **Feature and Target Separation:** Separated independent variables (X) and the target variable (y).
9. **Train-Test Split:** Divided the dataset into training and testing sets.
10. **Stratification:** Used stratified splitting where appropriate to maintain the distribution of failure and non-failure classes.

These preprocessing steps helped prepare the data for model training and evaluation while avoiding unnecessary or misleading information.

## 3. Model Selection and Reasoning

**Selected Model:** [Enter your implemented ML model]

The selected machine learning algorithm was used to learn patterns from historical machine operations and predict whether an operation would result in failure.

### Reason for Model Selection

The model was selected based on the following considerations:

- Suitable for supervised binary classification.
- Capable of identifying relationships between machine operational parameters and failure outcomes.
- Provides a practical balance between model complexity and predictive performance.
- Can be implemented and evaluated using Scikit-learn.
- Suitable for building an explainable machine learning solution without using deep learning.

The model was trained using the training dataset and tested on unseen data to evaluate its generalization capability.

## 4. Model Evaluation

The trained model was evaluated using a separate testing dataset containing 2,000 records.

Multiple evaluation metrics were used to understand the model's classification performance, especially because the dataset contains an imbalance between failure and non-failure operations.

### Performance Metrics

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 97.60% |
| Precision | 66.13% |
| Recall (Sensitivity) | 60.29% |
| F1-Score | 63.08% |
| ROC-AUC Score | 95.65% |
| PR-AUC Score | 67.45% |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| No Failure (0) | 0.99 | 0.99 | 0.99 | 1932 |
| Failure (1) | 0.66 | 0.60 | 0.63 | 68 |
| Macro Average | 0.82 | 0.80 | 0.81 | 2000 |
| Weighted Average | 0.98 | 0.98 | 0.98 | 2000 |

### Evaluation Metrics Explanation

- **Accuracy:** Measures the overall percentage of correctly classified observations.
- **Precision:** Measures how many operations predicted as failures were actually failures.
- **Recall (Sensitivity):** Measures how many actual machine failures were correctly identified.
- **F1-Score:** Represents the harmonic mean of precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between failure and non-failure classes across different classification thresholds.
- **PR-AUC:** Measures the relationship between precision and recall, providing useful insight into performance on the minority failure class.

### Results and Observations

- The model achieved an overall accuracy of **97.60%**.
- The precision of **66.13%** indicates that approximately 66% of predicted failures were actual failures.
- The recall of **60.29%** indicates that the model successfully identified approximately 60% of actual machine failures.
- The F1-score of **63.08%** indicates the balance between precision and recall for the failure class.
- The ROC-AUC score of **95.65%** indicates strong discrimination between failure and non-failure classes across different thresholds.
- The PR-AUC score of **67.45%** provides additional insight into the model's ability to identify the minority failure class.

### Key Observation

The test dataset contains 1,932 non-failure operations and only 68 failure operations. This indicates a significant class imbalance.

Although the model achieved high overall accuracy, its recall for the failure class is 60.29%, meaning some actual machine failures were not detected.

Therefore, accuracy alone is not sufficient to evaluate this model. Precision, recall, F1-score, and PR-AUC are also important for understanding its performance.

## 5. Future Improvements

If given more time, the following improvements could be considered:

1. **Handling Class Imbalance:** Experiment with class weighting, SMOTE, or other resampling techniques to improve the identification of minority failure cases.
2. **Hyperparameter Tuning:** Optimize model parameters to improve predictive performance.
3. **Model Comparison:** Experiment with other classification algorithms such as Logistic Regression, Decision Tree, and Random Forest.
4. **Threshold Optimization:** Experiment with different classification thresholds to improve failure detection and recall while maintaining acceptable precision.
5. **Feature Engineering:** Create additional useful features from existing machine operational measurements.
6. **Model Explainability:** Use feature importance or SHAP to understand which operational parameters contribute most to machine failures.
7. **Cross-Validation:** Apply cross-validation to obtain a more reliable estimate of model performance.
8. **Further Validation:** Evaluate the model using additional unseen industrial operational data.

These improvements could help increase the reliability, generalization, and interpretability of the machine failure prediction system.

## Conclusion

This project demonstrates the implementation of a supervised machine learning approach for predicting industrial machine failures.

It covers the complete machine learning workflow, including data understanding, preprocessing, feature handling, model selection, training, and evaluation.

The results demonstrate that while the model achieves high overall accuracy, identifying minority-class failures remains an important area for improvement.

The focus of this implementation is on building a simple, explainable, and correctly evaluated machine learning solution rather than using unnecessarily complex algorithms.
