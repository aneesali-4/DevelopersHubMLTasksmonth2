# Task 5: End-to-End ML Pipeline with Scikit-learn Pipeline API

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

# Set random seed for reproducibility
np.random.seed(42)

# Function to load and prepare the Telco Churn dataset
def load_data():
    # Check if dataset exists, if not download it
    dataset_path = 'telco_churn.csv'
    if not os.path.exists(dataset_path):
        print("Downloading Telco Churn dataset...")
        # Using pandas to download the dataset from a URL
        url = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
        df = pd.read_csv(url)
        df.to_csv(dataset_path, index=False)
        print("Dataset downloaded and saved to", dataset_path)
    else:
        print("Loading dataset from", dataset_path)
        df = pd.read_csv(dataset_path)
    
    # Basic data exploration
    print("\nDataset Shape:", df.shape)
    print("\nSample data:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Convert 'TotalCharges' to numeric, handling spaces as NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Convert target variable to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    return df

# Function to preprocess data and split into train/test sets
def preprocess_data(df):
    # Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"\nCategorical columns: {len(categorical_cols)}")
    print(f"Numerical columns: {len(numerical_cols)}")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\nTraining set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, categorical_cols, numerical_cols

# Function to create preprocessing pipeline
def create_preprocessing_pipeline(categorical_cols, numerical_cols):
    # Numerical preprocessing: impute missing values and scale
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical preprocessing: impute missing values and one-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    return preprocessor

# Function to build and evaluate models
def build_models(X_train, X_test, y_train, y_test, preprocessor):
    # Create model pipelines
    models = {
        'Logistic Regression': Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        'Random Forest': Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(random_state=42))
        ])
    }
    
    # Parameter grids for GridSearchCV
    param_grids = {
        'Logistic Regression': {
            'classifier__C': [0.01, 0.1, 1, 10, 100],
            'classifier__solver': ['liblinear', 'saga']
        },
        'Random Forest': {
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10]
        }
    }
    
    # Train and evaluate each model
    results = {}
    best_models = {}
    
    for name, pipeline in models.items():
        print(f"\nTraining {name}...")
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            pipeline, 
            param_grids[name], 
            cv=5, 
            scoring='accuracy',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Get best model
        best_model = grid_search.best_estimator_
        best_models[name] = best_model
        
        # Make predictions
        y_pred = best_model.predict(X_test)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Classification Report:\n{report}")
        
        # Store results
        results[name] = {
            'model': best_model,
            'accuracy': accuracy,
            'best_params': grid_search.best_params_,
            'y_pred': y_pred
        }
    
    return results, best_models

# Function to visualize model performance
def visualize_results(results, X_test, y_test):
    # Plot model accuracy comparison
    plt.figure(figsize=(10, 6))
    accuracies = [results[name]['accuracy'] for name in results.keys()]
    plt.bar(results.keys(), accuracies, color=['blue', 'green'])
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    for i, acc in enumerate(accuracies):
        plt.text(i, acc + 0.01, f'{acc:.4f}', ha='center')
    plt.tight_layout()
    plt.savefig('Figure_1.png')
    
    # Plot confusion matrix for the best model
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_model = results[best_model_name]['model']
    y_pred = results[best_model_name]['y_pred']
    
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('Figure_3.png')
    
    # Plot feature importance for Random Forest
    if 'Random Forest' in results:
        rf_model = results['Random Forest']['model']
        # Extract the classifier from the pipeline
        rf_classifier = rf_model.named_steps['classifier']
        
        # Get feature names from the preprocessor
        preprocessor = rf_model.named_steps['preprocessor']
        
        # Get feature names after transformation
        cat_features = preprocessor.transformers_[1][1].named_steps['onehot'].get_feature_names_out()
        feature_names = list(preprocessor.transformers_[0][2]) + list(cat_features)
        
        # Get feature importances
        importances = rf_classifier.feature_importances_
        
        # Sort feature importances in descending order
        indices = np.argsort(importances)[::-1]
        
        # Plot the top 15 feature importances
        plt.figure(figsize=(12, 8))
        plt.title('Feature Importances - Random Forest')
        plt.bar(range(min(15, len(importances))), 
                [importances[i] for i in indices[:15]], 
                align='center')
        plt.xticks(range(min(15, len(importances))), 
                  [feature_names[i] for i in indices[:15]], 
                  rotation=90)
        plt.tight_layout()
        plt.savefig('Figure_2.png')

# Function to export the best model
def export_model(best_models):
    # Determine the best model based on accuracy
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_model = best_models[best_model_name]
    
    # Export the model using joblib
    model_filename = 'best_churn_model.joblib'
    joblib.dump(best_model, model_filename)
    print(f"\nBest model ({best_model_name}) exported to {model_filename}")
    
    return model_filename

# Function to demonstrate model loading and prediction
def demonstrate_model_usage(model_filename, X_test):
    # Load the model
    loaded_model = joblib.load(model_filename)
    print(f"\nLoaded model from {model_filename}")
    
    # Make predictions on a few samples
    sample_indices = np.random.choice(len(X_test), size=5, replace=False)
    sample_data = X_test.iloc[sample_indices]
    
    # Make predictions
    predictions = loaded_model.predict(sample_data)
    probabilities = loaded_model.predict_proba(sample_data)[:, 1]
    
    # Display results
    print("\nSample predictions:")
    for i, (idx, row) in enumerate(sample_data.iterrows()):
        print(f"Sample {i+1}:")
        print(f"  Prediction: {'Churn' if predictions[i] == 1 else 'No Churn'}")
        print(f"  Probability of Churn: {probabilities[i]:.4f}")

# Main function
def main():
    print("Starting End-to-End ML Pipeline with Scikit-learn Pipeline API")
    
    # Load and explore data
    df = load_data()
    
    # Preprocess data
    X_train, X_test, y_train, y_test, categorical_cols, numerical_cols = preprocess_data(df)
    
    # Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(categorical_cols, numerical_cols)
    
    # Build and evaluate models
    results, best_models = build_models(X_train, X_test, y_train, y_test, preprocessor)
    
    # Visualize results
    visualize_results(results, X_test, y_test)
    
    # Export the best model
    model_filename = export_model(best_models)
    
    # Demonstrate model usage
    demonstrate_model_usage(model_filename, X_test)
    
    print("\nML Pipeline execution completed successfully!")

# Run the main function if script is executed directly
if __name__ == "__main__":
    main()