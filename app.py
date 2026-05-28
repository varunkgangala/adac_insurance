import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import confusion_matrix

from src.data_preprocessing import preprocess_data
from src.visualization import (
    plot_age_distribution,
    plot_bmi_distribution,
    plot_smoker_count,
    plot_region_distribution,
    plot_charges_vs_smoker,
    plot_heatmap,
    plot_feature_importance
)

from src.prediction import make_prediction


# PAGE CONFIG
st.set_page_config(
    page_title='Insurance AdaBoost Classifier',
    layout='wide'
)


# TITLE
st.title('Insurance AdaBoost Classifier')


# LOAD DATA
@st.cache_data
def load_data():
    return pd.read_csv('data/insurance.csv')


# LOAD MODEL
@st.cache_resource
def load_model():
    return joblib.load('models/model.pkl')


df = load_data()
model = load_model()


# SIDEBAR
st.sidebar.header('Navigation')

page = st.sidebar.radio(
    'Go To',
    [
        'Dataset',
        'EDA',
        'Model Performance',
        'Prediction'
    ]
)


# DATASET PAGE
if page == 'Dataset':

    st.header('Dataset')

    st.dataframe(df)

    st.subheader('Shape')
    st.write(df.shape)

    st.subheader('Missing Values')
    st.write(df.isnull().sum())

    st.subheader('Statistics')
    st.write(df.describe())


# EDA PAGE
elif page == 'EDA':

    st.header('Exploratory Data Analysis')

    st.pyplot(plot_age_distribution(df))

    st.pyplot(plot_bmi_distribution(df))

    st.pyplot(plot_smoker_count(df))

    st.pyplot(plot_region_distribution(df))

    st.pyplot(plot_charges_vs_smoker(df))

    st.pyplot(plot_heatmap(df))


# MODEL PERFORMANCE
elif page == 'Model Performance':

    st.header('Model Performance')

    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    accuracy = model.score(X_test, y_test)

    st.subheader('Accuracy')

    st.success(f'{round(accuracy * 100, 2)}%')

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    st.subheader('Confusion Matrix')

    st.write(cm)

    # Assumes your training pipeline saves the preprocessor under named step 'preprocessor'
    feature_names = model.named_steps[
        'preprocessor'
    ].get_feature_names_out()

    st.pyplot(
        plot_feature_importance(
            model,
            feature_names
        )
    )


# PREDICTION PAGE
elif page == 'Prediction':

    st.header('Smoker Prediction')

    age = st.slider(
        'Age',
        18,
        100,
        30
    )

    sex = st.selectbox(
        'Sex',
        ['male', 'female']
    )

    bmi = st.slider(
        'BMI',
        10.0,
        50.0,
        25.0
    )

    children = st.slider(
        'Children',
        0,
        10,
        0
    )

    charges = st.number_input(
        'Charges',
        min_value=0.0,
        value=5000.0
    )

    region = st.selectbox(
        'Region',
        [
            'southwest',
            'southeast',
            'northwest',
            'northeast'
        ]
    )

    if st.button('Predict'):

        prediction, probability = make_prediction(
            model,
            age,
            sex,
            bmi,
            children,
            charges,
            region
        )

        st.subheader('Prediction')

        st.success(
            f'Predicted Smoker Status: {prediction}'
        )

        st.info(
            f'Confidence: {round(probability * 100, 2)}%'
        )