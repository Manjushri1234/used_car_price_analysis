import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --------------------------------
# 1. Create Sample Used Car Dataset
# --------------------------------
data = {
    "price": [300000, 450000, 500000, 650000, 800000, 350000, 900000, 1200000, 250000, 700000],
    "year": [2014, 2016, 2017, 2018, 2020, 2015, 2021, 2022, 2013, 2019],
    "mileage": [80000, 60000, 55000, 40000, 20000, 75000, 15000, 10000, 90000, 30000],
    "fuel": ["Petrol", "Diesel", "Petrol", "Diesel", "Petrol", "Diesel", "Petrol", "Petrol", "Diesel", "Petrol"],
    "transmission": ["Manual", "Manual", "Automatic", "Manual", "Automatic", "Manual", "Automatic", "Automatic", "Manual", "Manual"]
}

df = pd.DataFrame(data)

# --------------------------------
# 2. Basic Dataset Understanding
# --------------------------------
print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())
print("\nStatistical Summary:\n")
print(df.describe())

sns.set_theme(style="darkgrid")

# --------------------------------
# 3. Price Distribution (Histogram)
# --------------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["price"], bins=10)
plt.title("Used Car Price Distribution")
plt.xlabel("Price")
plt.ylabel("Count")
plt.show()

# --------------------------------
# 4. Price Outliers (Box Plot)
# --------------------------------
plt.figure(figsize=(6,4))
sns.boxplot(x=df["price"])
plt.title("Price Outlier Detection")
plt.show()

# --------------------------------
# 5. Fuel Type vs Price
# --------------------------------
plt.figure(figsize=(7,5))
sns.boxplot(x="fuel", y="price", data=df)
plt.title("Fuel Type vs Price")
plt.show()

# --------------------------------
# 6. Transmission vs Average Price
# --------------------------------
plt.figure(figsize=(7,5))
sns.barplot(x="transmission", y="price", data=df)
plt.title("Transmission vs Average Price")
plt.show()

# --------------------------------
# 7. Mileage vs Price (Scatter Plot)
# --------------------------------
plt.figure(figsize=(7,5))
sns.scatterplot(x="mileage", y="price", data=df)
plt.title("Mileage vs Price")
plt.show()

# --------------------------------
# 8. Year vs Price (Scatter Plot)
# --------------------------------
plt.figure(figsize=(7,5))
sns.scatterplot(x="year", y="price", data=df)
plt.title("Year vs Price")
plt.show()

# --------------------------------
# 9. Correlation Heatmap
# --------------------------------
corr = df.corr(numeric_only=True)

plt.figure(figsize=(6,4))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()
