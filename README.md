# CrediGuide AI – Credit Scoring Model

## CodeAlpha Machine Learning Internship – Task 1

### 1. Project Overview

CrediGuide AI is a beginner-friendly Machine Learning project that predicts an individual's sample creditworthiness using financial information.

The project uses Logistic Regression to classify financial profiles into two categories: Good Creditworthiness and Poor Creditworthiness.

### 2. Objectives

- Develop a creditworthiness classification model.
- Generate and process financial datasets.
- Apply Logistic Regression.
- Evaluate model performance.
- Build an interactive web dashboard using Streamlit.

### 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

### 4. Dataset Description

The project uses 1,000 synthetically generated financial records.

| Feature | Description |
|---|---|
| Monthly Income | Monthly earnings |
| Monthly Debt | Monthly debt amount |
| Credit Utilization | Credit utilization percentage |
| Late Payments | Number of late payments |
| Previous Defaults | Previous loan defaults |
| Creditworthy | Target classification (0 or 1) |

**Note:** The dataset and target labels are synthetic and generated using predefined educational rules. They are not actual banking or credit bureau records.

### 5. Machine Learning Algorithm

Logistic Regression is used for binary classification.

The dataset is divided into:
- 80% training data
- 20% testing data

StandardScaler is used for feature scaling.

### 6. Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

### 7. Application Features

- Interactive credit prediction.
- Financial information input.
- Prediction confidence display.
- Dataset dashboard.
- Model analytics.
- Confusion matrix visualization.
- Logistic Regression coefficient visualization.

### 8. Installation

```bash
pip install -r requirements.txt
```

### 9. Run the Project

Generate the dataset and train the model:

```bash
python train_model.py
```

Run the tests:

```bash
python test_model.py
```

Launch the web application:

```bash
streamlit run app.py
```

### 10. Future Scope

- Integration with verified financial datasets.
- Comparison of multiple classification algorithms.
- Improved model explainability.
- Secure financial data management.
- More advanced credit-risk analysis.

### 11. Disclaimer

This project is developed for educational purposes as part of the CodeAlpha Machine Learning Internship. Its predictions must not be used for actual lending, loan approval, or financial decisions.