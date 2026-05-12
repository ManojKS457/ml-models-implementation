# =====================================================
# MACHINE LEARNING MODELS IMPLEMENTATION PROJECT
# =====================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn Imports
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# STEP 1 : LOAD DATASET
# =====================================================

iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Loaded Successfully")
print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)

# =====================================================
# STEP 2 : PREPROCESSING
# =====================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nData Preprocessing Completed")

# =====================================================
# STEP 3 : TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain Test Split Completed")

# =====================================================
# STEP 4 : KNN MODEL
# =====================================================

knn = KNeighborsClassifier(n_neighbors=3)

knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)

print("\n========== KNN MODEL RESULTS ==========")

print("Accuracy:")
print(accuracy_score(y_test, knn_pred))

print("\nClassification Report:")
print(classification_report(y_test, knn_pred))

# =====================================================
# STEP 5 : RANDOM FOREST MODEL
# =====================================================

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("\n========== RANDOM FOREST RESULTS ==========")

print("Accuracy:")
print(accuracy_score(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# =====================================================
# STEP 6 : MULTINOMIAL NAIVE BAYES
# =====================================================

# MultinomialNB requires positive values

minmax = MinMaxScaler()

X_positive = minmax.fit_transform(X)

X_train_nb, X_test_nb, y_train_nb, y_test_nb = train_test_split(
    X_positive,
    y,
    test_size=0.2,
    random_state=42
)

nb = MultinomialNB()

nb.fit(X_train_nb, y_train_nb)

nb_pred = nb.predict(X_test_nb)

print("\n========== MULTINOMIAL NB RESULTS ==========")

print("Accuracy:")
print(accuracy_score(y_test_nb, nb_pred))

print("\nClassification Report:")
print(classification_report(y_test_nb, nb_pred))

# =====================================================
# STEP 7 : GRID SEARCH CV
# =====================================================

param_grid = {
    'n_neighbors': [1, 3, 5, 7, 9]
}

grid_search = GridSearchCV(
    KNeighborsClassifier(),
    param_grid,
    cv=5
)

grid_search.fit(X_train, y_train)

print("\n========== GRID SEARCH RESULTS ==========")

print("Best Parameters:")
print(grid_search.best_params_)

print("\nBest Score:")
print(grid_search.best_score_)

# =====================================================
# STEP 8 : CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d'
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# =====================================================
# STEP 9 : FEATURE VISUALIZATION
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(X[:, 0], label='Sepal Length')
plt.plot(X[:, 1], label='Sepal Width')

plt.title("Feature Visualization")

plt.legend()

plt.show()

print("\nPROJECT EXECUTED SUCCESSFULLY")