import pandas as pd
import numpy as np

# ================================
# STEP 1 : LOAD THE DATASET
# ================================
df = pd.read_csv("data/titanic-Dataset/titanic-Dataset.csv")

# show all columns in output
pd.set_option("display.max_columns", None)


# ================================
# STEP 2 : QUICK LOOK AT DATA
# ================================
# first 5 rows
print("First 5 rows:")
print(df.head())

# last 5 rows
print("\nLast 5 rows:")
print(df.tail())


# ================================
# STEP 3 : CHECK MISSING VALUES
# ================================
print("\nMissing values in each column:")
print(df.isnull().sum())

# check dataset shape
print("\nDataset shape (rows, columns):")
print(df.shape)


# ================================
# STEP 4 : CHECK CABIN MISSING %
# ================================
missing = df["Cabin"].isnull().sum()
total = len(df)

percentage = (missing / total) * 100

print("\nCabin missing percentage:")
print(percentage)


# ================================
# STEP 5 : MISSING % FOR ALL COLUMNS
# ================================
print("\nMissing percentage for each column:")

for col in df.columns:
    missing = df[col].isnull().sum()
    total = len(df)
    percentage = (missing / total) * 100

    print(col, ":", percentage)


# ================================
# STEP 6 : DATA CLEANING DECISION
# ================================
# Observation:
# Cabin column has ~77% missing values
# Therefore dropping the column

df = df.drop("Cabin", axis=1, errors="ignore")

print("\nColumns after dropping Cabin:")
print(df.columns)

""" 
As percentage of the age column is  ~ 19 so dropping becomes no sense 
Now there are methods to handle  fill Null 

| Method | Use case                   |
| ------ | -------------------------- |
| Mean   | Numeric data  by numpy             |
| Median | Numeric data with outliers by pandas |
| Mode   | Categorical data by pandas      |
"""
print("\n Hnadling missing values of age column ")

median_age= df["Age"].median()

print(median_age)

# NOW REPLACE nULL WITH mEDAIN 

for i in range(len(df["Age"])):
    if np.isnan(df["Age"][i]):
        df.loc[i, "Age"] = median_age
print("\nColumns after Replace Nan with Median:")
print(df["Age"])

#Handle missing values in Embarked column

mode_embarked = df["Embarked"].mode()[0]
df.fillna({col: mode_embarked}, inplace=True)

print("\nColumns after Replace Nan with Mode:")
print(df["Embarked"])
    
   
print(df["Sex"].unique())
print(df["Embarked"].unique())  

print(df["Sex"].value_counts(normalize=True) * 100)

print(df["Survived"].value_counts(normalize=True) * 100)




# ================================
# TOMORROW IMPROVEMENT
# ================================
# 1. Handle missing values in Age column  done 
# 2. Handle missing values in Embarked column
# 3. Analyze categorical columns (Sex, Embarked)
# 4. Study relationship with target variable (Survived)
# 5. Prepare dataset for machine learning model