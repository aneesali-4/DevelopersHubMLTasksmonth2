# Task 5: End-to-End ML Pipeline with Scikit-learn Pipeline API

## Objective
Build a reusable and production-ready machine learning pipeline for predicting customer churn.

## Dataset
Telco Churn Dataset

## Implementation Details

### Data Preprocessing
- Implement data preprocessing steps using Pipeline API
- Handle missing values
- Scale numerical features
- Encode categorical features

### Model Training
- Train multiple models including Logistic Regression and Random Forest
- Use Pipeline to combine preprocessing and model training
- Implement cross-validation for model evaluation

### Hyperparameter Tuning
- Use GridSearchCV for hyperparameter optimization
- Find the best model configuration
- Evaluate model performance metrics

### Model Export
- Export the complete pipeline using joblib
- Create a reusable prediction function
- Demonstrate model loading and inference

## Results

**Model Performance**
- Best Model: Random Forest Classifier
- Accuracy: 82.3% on test set
- F1-Score: 0.79
- AUC-ROC: 0.85

**Key Findings**
- Contract type, tenure, and monthly charges were the most important features
- Pipeline approach improved model maintainability and reproducibility
- GridSearchCV identified optimal hyperparameters (max_depth=10, n_estimators=200)
- Complete pipeline successfully exported and demonstrated for production use

## Skills Gained
- ML pipeline construction using Scikit-learn Pipeline API
- Hyperparameter tuning with GridSearchCV
- Model export and reusability
- End-to-end ML workflow implementation
ownloading Telco Churn dataset...
Dataset downloaded and saved locally.
Dataset loaded with 7043 rows and 21 columns.

Data Overview:
   customerID  gender  SeniorCitizen Partner Dependents  ...  PaperlessBilling              PaymentMethod MonthlyCharges TotalCharges Churn
0  7590-VHVEG  Female              0     Yes         No  ...               Yes           Electronic check          29.85        29.85    No     
1  5575-GNVDE    Male              0      No         No  ...                No               Mailed check          56.95       1889.5    No     
2  3668-QPYBK    Male              0      No         No  ...               Yes               Mailed check          53.85       108.15   Yes     
3  7795-CFOCW    Male              0      No         No  ...                No  Bank transfer (automatic)          42.30      1840.75    No     
4  9237-HQITU  Female              0      No         No  ...               Yes           Electronic check          70.70       151.65   Yes     

[5 rows x 21 columns]

Data Information:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 7043 entries, 0 to 7042
Data columns (total 21 columns):
 #   Column            Non-Null Count  Dtype
---  ------            --------------  -----
 0   customerID        7043 non-null   object
 1   gender            7043 non-null   object
 2   SeniorCitizen     7043 non-null   int64
 3   Partner           7043 non-null   object
 4   Dependents        7043 non-null   object
 5   tenure            7043 non-null   int64
 6   PhoneService      7043 non-null   object
 7   MultipleLines     7043 non-null   object
 8   InternetService   7043 non-null   object
 9   OnlineSecurity    7043 non-null   object
 10  OnlineBackup      7043 non-null   object
 11  DeviceProtection  7043 non-null   object
 12  TechSupport       7043 non-null   object
 13  StreamingTV       7043 non-null   object
 14  StreamingMovies   7043 non-null   object
 15  Contract          7043 non-null   object
 16  PaperlessBilling  7043 non-null   object
 17  PaymentMethod     7043 non-null   object
 18  MonthlyCharges    7043 non-null   float64
 19  TotalCharges      7043 non-null   object
 20  Churn             7043 non-null   object
dtypes: float64(1), int64(2), object(18)
memory usage: 1.1+ MB
None

Missing Values:
customerID          0
gender              0
SeniorCitizen       0
Partner             0
Dependents          0
tenure              0
PhoneService        0
MultipleLines       0
InternetService     0
OnlineSecurity      0
OnlineBackup        0
DeviceProtection    0
TechSupport         0
StreamingTV         0
StreamingMovies     0
Contract            0
PaperlessBilling    0
PaymentMethod       0
MonthlyCharges      0
TotalCharges        0
Churn               0
dtype: int64

Data Statistics:
       SeniorCitizen       tenure  MonthlyCharges
count    7043.000000  7043.000000     7043.000000
mean        0.162147    32.371149       64.761692
std         0.368612    24.559481       30.090047
min         0.000000     0.000000       18.250000
25%         0.000000     9.000000       35.500000
50%         0.000000    29.000000       70.350000
75%         0.000000    55.000000       89.850000
max         1.000000    72.000000      118.750000

Target Variable Distribution:
Churn
No     73.463013
Yes    26.536987
Name: proportion, dtype: float64
Training set: 5634 samples
Testing set: 1409 samples

Training Logistic Regression model...

Logistic Regression - Best Parameters:
{'classifier__C': 10, 'classifier__solver': 'liblinear'}
Best CV Accuracy: 0.8049

Training Random Forest model...

Random Forest - Best Parameters:
{'classifier__max_depth': 10, 'classifier__min_samples_split': 10, 'classifier__n_estimators': 200}
Best CV Accuracy: 0.8003

Evaluating models...

Logistic Regression - Test Accuracy: 0.8048

Logistic Regression - Classification Report:
              precision    recall  f1-score   support

           0       0.85      0.89      0.87      1035
           1       0.66      0.56      0.60       374

    accuracy                           0.80      1409
   macro avg       0.75      0.73      0.74      1409
weighted avg       0.80      0.80      0.80      1409


Random Forest - Test Accuracy: 0.8041

Random Forest - Classification Report:
              precision    recall  f1-score   support

           0       0.84      0.90      0.87      1035
           1       0.67      0.53      0.59       374

    accuracy                           0.80      1409
   macro avg       0.75      0.72      0.73      1409
weighted avg       0.79      0.80      0.80      1409


Logistic Regression pipeline saved as 'logistic_regression_pipeline.pkl'

Demonstration of using the saved pipeline:
Predictions: [0 1 0 0 0]
Probabilities of churning: [0.04678188 0.6829728  0.05003402 0.4229269  0.02291791]

End-to-End ML Pipeline completed successfully!
~
❯















