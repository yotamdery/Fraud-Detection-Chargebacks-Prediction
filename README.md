# Chargeflow Data Science Assignment

## Overview
This project focuses on predicting fraudulent transactions for an e-commerce payment processor.  
The goal is to identify transactions with a high likelihood of resulting in a **fraudulent chargeback**, using machine learning models trained on synthetic transaction, customer, and dispute data.

---

## Analysis Approach

1. **Data Preparation & Merging**  
   - Merged three input datasets (`transactions.csv`, `customer_profiles.csv`, `disputes.csv`) into a single working DataFrame.  
   - Applied sanity checks (removed impossible cases, handled missing values, ensured consistency).  

2. **Exploratory Data Analysis (EDA)**  
   - Analyzed transaction amount distributions, account age, device types, and dispute rates.  
   - Identified clear fraud patterns: high transaction amounts, risky countries, and suspicious devices/domains.  
   - Verified class imbalance (fraud vs. non-fraud) to inform evaluation strategy.  

3. **Feature Engineering**  
   - Domain-inspired features:  
     - Risky country, payment method, and email domain flags.  
     - Transaction amount z-score per customer (anomaly detection).  
     - Customer profile: account age, number of transactions, average purchase value.  
   - Time-based encoding: transaction hour (sin/cos).  
   - Implemented transformations in a **scikit-learn Pipeline** to avoid leakage and ensure reproducibility.

---

## Model Selection & Training

- Models considered:  
  - **Random Forest** (baseline).  
  - **XGBoost Classifier** (final choice).  

- **Why XGBoost?**  
  - Handles heterogeneous features and non-linearities.  
  - Provides feature importance for interpretability.  
  - Strong performance on imbalanced datasets when tuned properly.  

- **Train/Validation/Test Split Challenge**  
  - The dataset contained only 3 raw files, with no pre-defined validation set.  
  - Applied **train/test split with stratification** to preserve fraud ratio.  
  - Used **cross-validation on the training set** for hyperparameter tuning.  
  - This ensured no leakage and reliable generalization estimates despite missing validation files.

---

## Model Performance

- **Evaluation Metrics:** ROC AUC (primary), Precision, Recall, Confusion Matrix.  
- **Results:**  
  - Random Forest: Decent baseline, lower ROC AUC.  
  - XGBoost: Best performance, strong recall on frauds, good trade-off overall.  
- **Final Model:** XGBoost after GridSearchCV tuning.  

---

## Key Findings

- **Most influential features:**  
  - Merchant category (electronics, clothing).  
  - High transaction amount flag (`is_high_amount`).  
  - Device type (desktop).  
  - Countries (UK, CA, DE).  
  - Customer history (transaction counts, avg purchase value).  

These align with real-world fraud signals: high-ticket purchases, risky geographies, and behavioral anomalies.

---

## Business Recommendations

1. **High-Risk Segments**  
   - Apply enhanced verification for high-value transactions (esp. electronics).  

2. **Geo & Device Monitoring**  
   - Strengthen fraud checks for UK, CA, DE transactions and device-type anomalies.  

3. **Customer Profiling**  
   - Flag large purchases from new/inactive accounts.  
   - Monitor deviations from customer’s historical purchase behavior.  

4. **Operational Integration**  
   - Use fraud probability scores for tiered decisions:  
     - High-risk → manual review.  
     - Medium-risk → extra authentication.  
     - Low-risk → auto-approve.

---

## Deliverables

1. **Python Code** – Jupyter Notebook with full pipeline: preprocessing, feature engineering, modeling, evaluation.  
2. **Report (this README)** – Summarizing approach, findings, performance, and recommendations.  
3. **JSON Predictions File** – Example format:  
   ```json
   {
     "transaction_fraud_probabilities": {
       "transaction_id_1": 0.92,
       "transaction_id_2": 0.15
     },
     "predicted_fraud_transactions": [
       "transaction_id_1",
       "transaction_id_5"
     ],
     "fraud_indicators": [
       "high_dispute_rate",
       "unusual_amount"
     ]
   }


## 📦 Setup Instructions
```bash
## Steps to correctly install the dependent libraries on local machine
python3.12 -m venv .venv ( The python version used for this project)

source .venv/bin/activate

pip install --upgrade pip

pip install -r requirements.txt

For convenience (not mandatory) - create .vscode/settings.json with the following: 
{ "python.terminal.activateEnvironment": true, 
"python.defaultInterpreterPath": ".venv/bin/python3" }