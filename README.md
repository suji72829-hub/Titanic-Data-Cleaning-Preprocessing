# Titanic Dataset – Data Cleaning and Preprocessing

## Internship
AI & ML Internship – Task 1

## Objective
To clean and prepare raw Titanic dataset for machine learning by handling missing values, encoding categorical features, scaling numerical features, and removing outliers.

## Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

## Steps Performed

1. Imported and explored the Titanic dataset.
2. Identified and handled missing values.
   - Age: Median imputation
   - Cabin: Dropped due to excessive missing values
   - Embarked: Mode imputation
3. Converted categorical variables into numerical values.
   - Label Encoding
   - One-Hot Encoding
4. Standardized numerical features using StandardScaler.
5. Visualized outliers using boxplots.
6. Detected and removed outliers using the IQR method.

## Results

- Original dataset: 891 rows and 12 columns.
- Missing values handled successfully.
- Categorical features encoded.
- Numerical features standardized.
- 173 outlier-containing rows removed.
- Final dataset: 718 rows and 13 columns.
- No missing values or duplicate rows in the final dataset.

## Project Files

- `task1.py` – Python source code
- `Titanic-Dataset.csv` – Original dataset
- `cleaned_titanic.csv` – Cleaned dataset
- `outliers_boxplot.png` – Outlier visualization

## Conclusion

Successfully completed data cleaning and preprocessing of the Titanic dataset using Python libraries.
