# Implementation of SVM for Spam Mail Detection

## AIM
To write a Python program to implement the Support Vector Machine (SVM) algorithm for Spam Mail Detection.

## EQUIPMENTS REQUIRED
1. **Hardware:** Personal Computer (PC)
2. **Software:** Anaconda – Python 3.7 Installation
3. **Platform:** Jupyter Notebook

## ALGORITHM

1. Import the required packages such as Pandas and Scikit-learn.
2. Load the spam mail dataset using the Pandas library.
3. Analyse the dataset and identify the input and output variables.
4. Split the dataset into training and testing sets using the `train_test_split()` function.
5. Convert the text messages into numerical feature vectors using `CountVectorizer()`.
6. Create and train the Support Vector Machine (SVM) model using the training data.
7. Predict whether the test messages are spam or ham.
8. Calculate the model accuracy using `accuracy_score()`.
9. Generate the confusion matrix and classification report.
10. Display the evaluation results.

## PROGRAM

```python
"""
Program to implement the SVM for Spam Mail Detection.

Developed by: SACHIN S.B
Register Number: 212225040353
"""

import pandas as pd

# Load the dataset
data = pd.read_csv("spam.csv", encoding="Windows-1252")

# Display the dataset
print(data)

# Display dataset shape
print(data.shape)

# Separate input and output variables
x = data["v2"].values
y = data["v1"].values

print(x.shape)
print(y.shape)

# Split the dataset into training and testing sets
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0
)

print(x_train)
print(x_train.shape)

# Convert text into numerical features
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer()

x_train = cv.fit_transform(x_train)
x_test = cv.transform(x_test)

# Import SVM classifier
from sklearn.svm import SVC

# Create and train the SVM model
svc = SVC()
svc.fit(x_train, y_train)

# Predict the test data
y_pred = svc.predict(x_test)

print(y_pred)

# Evaluate the model
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Calculate accuracy
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

# Generate confusion matrix
con = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(con)

# Generate classification report
cl = classification_report(y_test, y_pred)
print("Classification Report:")
print(cl)
```

## OUTPUT

### 1. Dataset

![Dataset Output](https://github.com/user-attachments/assets/33c17bad-6e14-4095-83a7-6bc3a312954a)

### 2. Confusion Matrix

![Confusion Matrix](https://github.com/user-attachments/assets/efc87242-c3f1-48f4-8240-edc5a3c38802)

### 3. Accuracy

![Accuracy Output](https://github.com/user-attachments/assets/d1b52a4e-add4-4533-b2ec-914450655b75)

### 4. Classification Report

![Classification Report](https://github.com/user-attachments/assets/7411653b-9ca9-4ebf-9ba6-ec3f126c97bd)

## RESULT

Thus, the Python program to implement the Support Vector Machine (SVM) algorithm for Spam Mail Detection was successfully written and executed. The model performance was evaluated using accuracy score, confusion matrix, and classification report.
