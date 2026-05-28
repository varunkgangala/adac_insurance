import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from src.data_preprocessing import preprocess_data

def evaluate_model():
    print("--- Starting AdaBoost Model Evaluation ---")
    
    # 1. Load the dataset
    try:
        df = pd.read_csv('data/insurance.csv')
        print("✓ Dataset loaded successfully.")
    except FileNotFoundError:
        print("✗ Error: 'data/insurance.csv' not found. Please check your data directory.")
        return

    # 2. Load the trained AdaBoost pipeline
    try:
        model = joblib.load('models/model.pkl')
        print("✓ Trained AdaBoost model loaded successfully.")
    except FileNotFoundError:
        print("✗ Error: 'models/model.pkl' not found. Please train your model first.")
        return

    # 3. Preprocess data to get the test split
    # (Using the same logic your Streamlit app uses to ensure consistency)
    _, X_test, _, y_test, _ = preprocess_data(df)
    print(f"✓ Test data isolated. Samples to evaluate: {len(X_test)}")

    # 4. Generate predictions
    y_pred = model.predict(X_test)
    
    # 5. Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    # 6. Display Results
    print("\n================== PERFORMANCE METRICS ==================")
    print(f"Overall Model Accuracy: {accuracy * 100:.2f}%")
    print("=========================================================")
    
    print("\nConfusion Matrix:")
    print(cm)
    
    print("\nDetailed Classification Report:")
    print(report)
    print("=========================================================")

if __name__ == '__main__':
    evaluate_model()