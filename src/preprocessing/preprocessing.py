import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def load_data(base_path='../data/processed/'):
    train_df = pd.read_csv(base_path + 'animal_train.csv', low_memory=False)
    val_df = pd.read_csv(base_path + 'animal_val.csv', low_memory=False)
    test_df = pd.read_csv(base_path + 'animal_test.csv', low_memory=False)
    return train_df, val_df, test_df

def split_features_target(df, target_col='outcome_encoded'):
    df = df.dropna(subset=[target_col]).copy()
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    return X, y

def clean_features(X):
    X = X.copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X.fillna(0, inplace=True)
    return X

def scale_features(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_val_scaled, X_test_scaled

def group_rare_classes(y, rare_threshold=100):
    counts = y.value_counts()
    rare_classes = counts[counts < rare_threshold].index.tolist()
    y_new = y.copy()
    for cls in rare_classes:
        y_new[y_new == cls] = 99
    unique_classes = sorted([c for c in np.unique(y_new) if c != 99])
    class_mapping = {old: new for new, old in enumerate(unique_classes + [99])}
    return y_new.map(class_mapping), rare_classes
