import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Load Titanic dataset
df = pd.read_csv("Titanic.csv")

# Display first 5 rows
print("First 5 rows:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns)
# Check dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())
# Handle missing values

# Fill Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# Drop Cabin column
df = df.drop('Cabin', axis=1)

# Fill Embarked with mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDataset Shape After Cleaning:")
print(df.shape)
# Label Encoding
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# One-Hot Encoding
df = pd.get_dummies(df, columns=['Embarked'], dtype=int)

print("\nDataset After Encoding:")
print(df.head())

print("\nUpdated Data Types:")
print(df.dtypes)
# Feature Scaling using StandardScaler

scaler = StandardScaler()

numerical_columns = ['Age', 'Fare']

df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

print("\nDataset After Standardization:")
print(df[numerical_columns].head())

print("\nMean After Scaling:")
print(df[numerical_columns].mean())

print("\nStandard Deviation After Scaling:")
print(df[numerical_columns].std())
# Visualize outliers using Boxplots

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df['Age'])
plt.title('Age Outliers')

plt.subplot(1, 2, 2)
sns.boxplot(y=df['Fare'])
plt.title('Fare Outliers')

plt.tight_layout()
plt.savefig("outliers_boxplot.png")
plt.show()
# Remove outliers using IQR method

for column in ['Age', 'Fare']:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[(df[column] >= lower_bound) &
            (df[column] <= upper_bound)]

print("\nDataset After Removing Outliers:")
print("Original Rows: 891")
print("Remaining Rows:", len(df))
print("Removed Rows:", 891 - len(df))

# Save cleaned dataset
df.to_csv("cleaned_titanic.csv", index=False)

print("\nCleaned dataset saved successfully!")
# Final verification

print("\nFINAL DATASET VERIFICATION")

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nFinal Dataset Preview:")
print(df.head())

# Save final dataset
df.to_csv("cleaned_titanic.csv", index=False)

print("\nTask 1 Data Cleaning and Preprocessing Completed!")