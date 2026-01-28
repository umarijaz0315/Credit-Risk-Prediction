# 📘 Credit Risk Prediction

## **Project Overview**

**Objective:**
Predict whether a loan applicant is likely to get their loan approved based on their financial and demographic information.

**Dataset:**
Loan Prediction Dataset from Kaggle (`train.csv` and `test.csv`).

* `train.csv` → used for model training and evaluation
* `test.csv` → used for future predictions (not included in this project)

**Skills Demonstrated:**

* Data Cleaning & Handling Missing Values
* Exploratory Data Analysis (EDA)
* Binary Classification (Logistic Regression & Decision Tree)
* Model Evaluation (Accuracy, Confusion Matrix, Precision, Recall)
* Feature Encoding & Preprocessing

---

## **Step 1: Import Libraries**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
```

---

## **Step 2: Load Dataset**

```python
train_df = pd.read_csv(r"C:\Users\Hoti Computers\Downloads\archive\train.csv")
train_df.head()
```

**Explanation:**
Load the training dataset and display the first few rows to understand the data structure.

---

## **Step 3: Inspect Dataset**

```python
train_df.shape
train_df.columns
train_df.info()
train_df.describe()
train_df.isnull().sum()
```

**Explanation:**

* `.shape` → check number of rows and columns
* `.info()` → data types and missing values
* `.describe()` → summary statistics for numeric columns
* `.isnull().sum()` → count of missing values per column

---

## **Step 4: Handle Missing Values**

```python
# Categorical columns
cat_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed']
for col in cat_cols:
    train_df[col] = train_df[col].fillna(train_df[col].mode()[0])

# Numerical columns
train_df['LoanAmount'] = train_df['LoanAmount'].fillna(train_df['LoanAmount'].median())
train_df['Loan_Amount_Term'] = train_df['Loan_Amount_Term'].fillna(train_df['Loan_Amount_Term'].median())

# Credit History
train_df['Credit_History'] = train_df['Credit_History'].fillna(train_df['Credit_History'].mode()[0])

train_df.isnull().sum()
```

**Explanation:**

* Categorical → filled with mode (most common value)
* Numerical → filled with median (robust to outliers)
* Ensures no missing values remain

---

## **Step 5: Exploratory Data Analysis (EDA)**

### Target Distribution

```python
sns.countplot(data=train_df, x='Loan_Status')
plt.title("Loan Status Distribution")
plt.show()
```

### Categorical Features vs Target

```python
categorical_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
for col in categorical_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(data=train_df, x=col, hue='Loan_Status')
    plt.title(f"{col} vs Loan Status")
    plt.show()
```

### Numerical Features Distribution

```python
numerical_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
train_df[numerical_cols].hist(bins=20, figsize=(12,8))
plt.tight_layout()
plt.show()
```

### Correlation Heatmap

```python
numeric_cols = train_df.select_dtypes(include=np.number)
plt.figure(figsize=(8,6))
sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm')
plt.title("Numeric Feature Correlation")
plt.show()
```

**Insights:**

* Credit history strongly impacts loan approval
* Graduates and higher-income applicants have higher approval rates
* LoanAmount is slightly skewed, may require scaling

---

## **Step 6: Data Preprocessing**

```python
# Encode target
train_df['Loan_Status'] = train_df['Loan_Status'].map({'Y':1,'N':0})

# Encode categorical features
cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
train_df = pd.get_dummies(train_df, columns=cat_cols, drop_first=True)

# Features and target
X = train_df.drop(['Loan_ID','Loan_Status'], axis=1)
y = train_df['Loan_Status']

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

**Explanation:**

* Target mapped to 0/1
* Categorical features converted to numeric using one-hot encoding
* Features scaled for better model performance

---

## **Step 7: Train/Test Split**

```python
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
```

---

## **Step 8: Model Training & Evaluation**

### Logistic Regression

```python
lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_val)

print("Logistic Regression Accuracy:", accuracy_score(y_val, y_pred_lr))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred_lr))
print("\nClassification Report:\n", classification_report(y_val, y_pred_lr))
```

### Decision Tree

```python
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_val)

print("Decision Tree Accuracy:", accuracy_score(y_val, y_pred_dt))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred_dt))
print("\nClassification Report:\n", classification_report(y_val, y_pred_dt))
```

---

## **Step 9: Visualize Confusion Matrix**

```python
cm = confusion_matrix(y_val, y_pred_dt)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Decision Tree Confusion Matrix")
plt.show()
```

---

## **Step 10: Optional Decision Tree Plot**

```python
plt.figure(figsize=(20,10))
plot_tree(dt, feature_names=X.columns, class_names=['Not Approved','Approved'], filled=True)
plt.show()
```

**Explanation:**

* Visualizes how the Decision Tree splits the data
* Makes your portfolio visually appealing

---

## **Step 11: Key Insights**

```markdown
- Credit history is the most important factor in loan approval.  
- Graduates and applicants with higher income have better chances of approval.  
- Decision Tree captures nonlinear patterns, Logistic Regression provides probability predictions.  
- Models were evaluated using Accuracy, Confusion Matrix, Precision, Recall, and F1-Score.
```

