import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 

df = pd.read_csv("data/house-price-pred/data.csv")
pd.set_option("display.max_columns", None)
print("First 5 rows:\n", df.head())
df.info()


print("\nMissing values:\n", df.isnull().sum())

df.drop(["country", "statezip", "street"], axis=1, inplace=True)

print("\nRemaining columns:\n", df.columns)

print("\nDataset shape:", df.shape)

## price distribution
print("\nPrice distribution:\n", df["price"].describe())
print("\nPrice distribution (histogram):")

plt.hist(df["price"], bins=30)
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.title("House Price Distribution")
plt.show()
