# Telecom Customer Churn Prediction
A machine learning project that predicts which telecom customers are likely to leave (churn), so a retention team can contact them early. Built during the IDEAS-TIH (ISI Kolkata) Autumn Internship Program 2026.
## Overview
The notebook covers the full workflow: loading and cleaning the data, exploring class imbalance, encoding and scaling features, training a Logistic Regression baseline, tuning it with Grid Search, building a PyTorch neural network (MLP), and estimating the business value of a retention campaign.

## Dataset
IBM Telco Customer Churn dataset, loaded directly from its public URL:
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

- 7,043 customers
- Target: `Churn` (5,174 stayed, 1,869 churned, about 26.5% churn rate)
- 30 input features after encoding

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, PyTorch

## Approach
1. **Data preprocessing:** dropped `customerID`, converted `TotalCharges` to numeric, and filled the missing values with the column median.
2. **Exploratory analysis:** plotted the churn distribution and discussed the class imbalance. A model that always predicts "No churn" would reach about 73.46% accuracy, so precision, recall and ROC-AUC are also needed.
3. **Correlation analysis:** among the numeric features, `tenure` had the strongest relationship with churn (correlation -0.35). Longer-tenured customers churn less.
4. **Encoding:** converted the target to 0/1 and one-hot encoded the categorical columns with `drop_first=True`.
5. **Train/test split:** 80/20, stratified, `random_state=42`.
6. **Scaling:** `StandardScaler` fitted on the training set only, then applied to the test set.
7. **Baseline model:** Logistic Regression.
8. **Hyperparameter tuning:** Grid Search with 5-fold cross-validation over `C` (0.01, 0.1, 1.0, 10.0).
9. **Neural network:** a PyTorch MLP with 30 inputs, one hidden layer of 32 ReLU units and a sigmoid output. Trained with BCE loss and the Adam optimizer (learning rate 0.001) for 50 epochs, using DataLoaders with batch size 64.
10. **Business evaluation:** estimated the profit of a retention campaign using the model's predictions.

## Results

| Model | Metric | Score |
|---|---|---|
| Logistic Regression (baseline) | Accuracy | 80.70% |
| Logistic Regression (baseline) | Precision | 65.84% |
| Logistic Regression (baseline) | Recall | 56.68% |
| Logistic Regression + Grid Search | Best `C` | 10.0 |
| Logistic Regression + Grid Search | Best CV accuracy | 80.48% |
| PyTorch MLP | ROC-AUC (test set) | 0.8393 |

The MLP's training loss fell from 0.4086 (epoch 10) to 0.3867 (epoch 50).

### Business value
Assumptions: the campaign costs $20 per targeted customer, and a correctly targeted churner saves $100 in revenue (net +$80). With a 0.5 probability threshold on the test set (1,409 customers), the MLP found 187 true positives and 111 false positives, giving a **net return of $12,740**.

## How to Run
1. Install the libraries:
   ```
   pip install pandas numpy scikit-learn torch matplotlib seaborn
   ```
2. Open `Telecom_Customer_Churn_Prediction.ipynb` in Jupyter or Google Colab.
3. Run all cells in order. The dataset downloads automatically, so an internet connection is needed.

## Files
- `Telecom_Customer_Churn_Prediction.ipynb`: full code with outputs for every step
- `README.md`: project description
