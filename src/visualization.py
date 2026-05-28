import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 1. AGE DISTRIBUTION
def plot_age_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df['age'], kde=True, ax=ax, color='skyblue')
    ax.set_title('Age Distribution')
    ax.set_xlabel('Age')
    plt.tight_layout()
    return fig

# 2. BMI DISTRIBUTION
def plot_bmi_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df['bmi'], kde=True, ax=ax, color='olive')
    ax.set_title('BMI Distribution')
    ax.set_xlabel('BMI')
    plt.tight_layout()
    return fig

# 3. SMOKER COUNT
def plot_smoker_count(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x='smoker', data=df, ax=ax, palette='Set2')
    ax.set_title('Smoker Count')
    plt.tight_layout()
    return fig

# 4. REGION DISTRIBUTION
def plot_region_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(x='region', data=df, ax=ax, palette='Pastel1')
    ax.set_title('Region Distribution')
    plt.tight_layout()
    return fig

# 5. CHARGES VS SMOKER
def plot_charges_vs_smoker(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(x='smoker', y='charges', data=df, ax=ax, palette='Set3')
    ax.set_title('Insurance Charges vs Smoker Status')
    plt.tight_layout()
    return fig

# 6. HEATMAP (CORRELATION)
def plot_heatmap(df):
    fig, ax = plt.subplots(figsize=(8, 6))
    # Select only numeric columns for correlation matrix
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
    ax.set_title('Correlation Heatmap (Numeric Features)')
    plt.tight_layout()
    return fig

# 7. ADABOOST FEATURE IMPORTANCE
def plot_feature_importance(model, feature_names):
    # Extracts the classifier step (AdaBoost) from the pipeline
    classifier = model.named_steps['classifier']
    importances = classifier.feature_importances_
    
    # Map feature importance to their respective labels
    feat_importances = pd.Series(importances, index=feature_names)
    feat_importances = feat_importances.sort_values(ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    feat_importances.plot(kind='barh', ax=ax, color='teal')
    ax.set_title('AdaBoost Feature Importances')
    ax.set_xlabel('Relative Importance')
    
    plt.tight_layout()
    return fig