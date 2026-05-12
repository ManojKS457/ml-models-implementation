# Machine Learning Models Implementation using Python

## Project Overview

This project demonstrates the implementation of multiple Machine Learning algorithms using Python and Scikit-learn in VS Code.

The project includes:

- Data Preprocessing
- K-Nearest Neighbors (KNN)
- Random Forest Classifier
- Multinomial Naive Bayes
- Grid Search CV
- Confusion Matrix Visualization
- Feature Visualization

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

---

# Dataset Used

This project uses the Iris Dataset provided by Scikit-learn.

```python
from sklearn.datasets import load_iris
```

---

# Features Implemented

## 1. Data Preprocessing

- Feature Scaling using `StandardScaler`
- Data normalization using `MinMaxScaler`

---

## 2. K-Nearest Neighbors (KNN)

- Classification using nearest neighbors
- Accuracy evaluation
- Classification report generation

---

## 3. Random Forest Classifier

- Ensemble learning using multiple decision trees
- High accuracy classification
- Confusion matrix visualization

---

## 4. Multinomial Naive Bayes

- Probabilistic classification model
- Positive value preprocessing using `MinMaxScaler`

---

## 5. Grid Search CV

- Hyperparameter tuning
- Best parameter selection
- Cross-validation

---

# Project Structure

```text
ML_Models_Project/
│
├── main.py
├── README.md
```

---

# Installation

## Step 1: Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

---

## Step 2: Open Project

Open the folder in VS Code.

---

## Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

# How to Run

Open terminal in VS Code and run:

```bash
python main.py
```

---

# Output

The project generates:

- KNN Accuracy
- Random Forest Accuracy
- Multinomial NB Accuracy
- Classification Reports
- Best Parameters from Grid Search
- Confusion Matrix Heatmap
- Feature Visualization Graph

---

# Sample Algorithms Used

## KNN

```python
KNeighborsClassifier()
```

---

## Random Forest

```python
RandomForestClassifier()
```

---

## Multinomial Naive Bayes

```python
MultinomialNB()
```

---

## Grid Search

```python
GridSearchCV()
```

---

# Visualization

The project includes:

- Heatmap Visualization
- Feature Comparison Graphs

---

# Learning Outcomes

By completing this project, you will learn:

- Machine Learning preprocessing techniques
- Classification algorithms
- Hyperparameter tuning
- Data visualization
- Model evaluation

---

# Future Enhancements

- Logistic Regression
- Decision Tree
- Support Vector Machine (SVM)
- Flask Web Application
- CSV Dataset Support
- Accuracy Comparison Charts
