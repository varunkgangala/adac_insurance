import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

def preprocess_data(df):
    """
    Preprocesses the insurance dataframe for an AdaBoost Classifier.
    Target variable is assumed to be 'smoker'.
    """
    # Isolate features and target variable
    X = df.drop(columns=['smoker'])
    y = df['smoker']
    
    # Define feature types based on app.py inputs
    categorical_cols = ['sex', 'region']
    numerical_cols = ['age', 'bmi', 'children', 'charges']
    
    # Create the ColumnTransformer transformer pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
        ]
    )
    
    # Perform train-test split (80/20 split with fixed state for reproducibility)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit the preprocessor on training data to prevent data leakage
    preprocessor.fit(X_train)
    
    return X_train, X_test, y_train, y_test, preprocessor