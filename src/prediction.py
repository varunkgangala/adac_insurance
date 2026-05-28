import pandas as pd

def make_prediction(model, age, sex, bmi, children, charges, region):
    # 1. Create a DataFrame for the input sample matching original columns
    input_data = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'charges': charges,
        'region': region
    }])
    
    # 2. Predict the class label
    prediction = model.predict(input_data)[0]
    
    # 3. Get prediction probabilities
    probabilities = model.predict_proba(input_data)[0]
    
    # 4. Extract confidence based on the prediction outcome index
    # (Works cleanly for binary classification text or numeric outputs)
    class_index = list(model.classes_).index(prediction)
    confidence = probabilities[class_index]
    
    return prediction, confidence