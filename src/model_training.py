import pandas as pd
import joblib
from sklearn.ensemble import AdaBoostClassifier
from sklearn.pipeline import Pipeline
from src.data_preprocessing import preprocess_data

def train_and_save_model():
    # Load dataset
    df = pd.read_csv('data/insurance.csv')
    
    # Preprocess data & isolate features vs target
    # (Assuming target feature is 'smoker')
    X = df.drop(columns=['smoker'])
    y = df['smoker']
    
    # Get the preprocessing pipeline component
    # (Adjust this split depending on how your src.data_preprocessing module is written)
    _, _, _, _, preprocessor = preprocess_data(df)
    
    # Construct the pipeline with AdaBoost Classifier
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', AdaBoostClassifier(n_estimators=100, random_state=42))
    ])
    
    # Fit model
    pipeline.fit(X, y)
    
    # Save the pipeline object
    joblib.dump(pipeline, 'models/model.pkl')
    print("AdaBoost Model successfully saved to models/model.pkl!")

if __name__ == '__main__':
    train_and_save_model()