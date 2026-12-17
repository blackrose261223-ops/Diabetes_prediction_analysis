# Diabetes Prediction & Analytics

A Streamlit machine-learning dashboard built around the included `diabetes.csv` dataset.

## Features
- Overview dashboard and dataset statistics
- Data explorer and data-quality review
- Interactive Plotly visualizations and correlation heatmap
- Four classification models: Logistic Regression, KNN, Random Forest, and SVM
- Model comparison with Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, and ROC curves
- Interactive prediction form with model selection

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

The app reads `diabetes.csv` from the same directory as `app.py`.

## Deploy on Streamlit Community Cloud
1. Create a public GitHub repository.
2. Upload all four project files: `app.py`, `diabetes.csv`, `requirements.txt`, and `README.md`.
3. Open https://share.streamlit.io/
4. Select the repository, branch `main`, and main file path `app.py`.
5. Click Deploy.

## Dataset and preprocessing
The target column is `Outcome`. The eight input columns are Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, and Age.

Zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are treated as missing for modeling. A median imputer and StandardScaler are fitted within each model pipeline using training data only. The data is split into 80% training and 20% testing using stratification and random state 42.

## Important notice
This is an educational machine-learning demonstration, not a medical device or diagnostic service. Predictions and probabilities must not be used for healthcare decisions.
