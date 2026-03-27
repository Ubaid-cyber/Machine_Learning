import pandas as pd
import numpy as np


# ================================
# STEP 1: LOAD DATA
# ================================
df = pd.read_csv("data/titanic-Dataset/titanic-Dataset.csv")

pd.set_option("display.max_columns", None)

print("First 5 rows:\n", df.head())
print("\nDataset shape:", df.shape)

# ================================
# STEP 2: MISSING VALUES ANALYSIS
# ================================
print("\nMissing values:\n", df.isnull().sum())

missing_percent = (df.isnull().sum() / len(df)) * 100
print("\nMissing percentage:\n", missing_percent)

# ================================
# STEP 3: DROP USELESS COLUMN
# ================================
df.drop("Cabin", axis=1, inplace=True, errors="ignore")

# ================================
# STEP 4: HANDLE MISSING VALUES
# ================================

# Age → Median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Embarked → Mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# ================================
# STEP 5: BASIC EDA
# ================================
print("\nSex distribution (%):")
print(df["Sex"].value_counts(normalize=True) * 100)

print("\nSurvival distribution (%):")
print(df["Survived"].value_counts(normalize=True) * 100)

# ================================
# STEP 6: FEATURE SELECTION
# ================================
df.drop(["PassengerId", "Name", "Ticket"], axis=1, inplace=True)

print("\nRemaining columns:\n", df.columns)

# ================================
# STEP 7: RELATIONSHIP ANALYSIS
# ================================
print("\nSex vs Survival (%):")
print(pd.crosstab(df["Sex"], df["Survived"], normalize="index") * 100)

print("\nPclass vs Survival (%):")
print(pd.crosstab(df["Pclass"], df["Survived"], normalize="index") * 100)

print("\nAge vs Survival (mean):")
print(df.groupby("Survived")["Age"].mean())

# ================================
# STEP 8: ENCODING
# ================================
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# ================================
# STEP 9: SPLIT DATA
# ================================
X = df.drop("Survived", axis=1)
y = df["Survived"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# STEP 10: MODEL TRAINING
# ================================
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ================================
# STEP 11: PREDICTION & EVALUATION
# ================================
from sklearn.metrics import accuracy_score, confusion_matrix

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

import numpy as np

test = np.array([[ 
    1,    # Pclass (1st class)
    1,    # Sex (female = 1)
    25,   # Age
    0,    # SibSp
    0,    # Parch
    100,  # Fare
    0     # Embarked (S)
]])

print(model.predict(test))