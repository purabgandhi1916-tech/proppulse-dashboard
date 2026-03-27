# PropPulse Streamlit App

Deploy this app on Streamlit Cloud using these root files:
- app.py
- requirements.txt
- runtime.txt
- proppulse_cleaned_dataset.csv
- sample_new_customer_template.csv

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## What the app includes
- Descriptive analysis
- Diagnostic analysis
- Classification with accuracy, precision, recall, F1-score, ROC curve, and feature importance
- K-means clustering with elbow and silhouette charts
- Association rules with support, confidence, and lift
- Regression for monthly spend prediction
- Prescriptive strategy recommendations
- New customer upload and scoring
