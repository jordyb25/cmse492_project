import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def train_hgb(X_train, y_train, **kwargs):
    model = HistGradientBoostingClassifier(**kwargs)
    model.fit(X_train, y_train)
    return model

def train_logistic(X_train, y_train, **kwargs):
    model = LogisticRegression(**kwargs)
    model.fit(X_train, y_train)
    return model

def train_linear_svc(X_train, y_train, **kwargs):
    model = LinearSVC(**kwargs)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X, y, average='weighted'):
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average=average)
    report = classification_report(y, y_pred, zero_division=0)
    return y_pred, acc, f1, report

def feature_importance(model, X, top_n=15):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        importances = np.zeros(X.shape[1])
    features = X.columns
    idx = np.argsort(importances)[-top_n:][::-1]
    return [(features[i], importances[i]) for i in idx]
