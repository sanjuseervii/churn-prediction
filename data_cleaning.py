import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math 
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

print("Dataset")
print(df.head())

print("\nInfo:")
df.info()
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print (df['TotalCharges'].dtype)
print("\nMissing values:")
#handling missing values 
print(df.isnull().sum())
df.dropna(inplace=True)
print(df.isnull().sum())
#identifying unique values in the 'Churn' column
print("\nUnique values in 'Churn' column:")
print(df['Churn'].unique())
print("\nValue counts for 'Churn' column:")
print(df['Churn'].value_counts())
#finding outliers in each column using boxplots
numeric_cols = df.select_dtypes(include=['number']).columns
num_cols = 3  # Ek line mein 3 plots dikhenge
num_plots = len(numeric_cols)
num_rows = math.ceil(num_plots / num_cols)  # Rows calculate karna
fig, axes = plt.subplots(num_rows, num_cols, figsize=(18, num_rows * 4))
axes = axes.flatten()  # 2D array ko 1D banana taaki loop aasan ho sake
for i, col in enumerate(numeric_cols):
    sns.boxplot(data=df, x=col, ax=axes[i], color='lightcoral')
    axes[i].set_title(f'Boxplot of {col}', fontsize=12)
    axes[i].set_xlabel(col, fontsize=10)
    axes[i].grid(True, linestyle='--', alpha=0.6)
# hide the empty plots 
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.show()
#actual exploration of the data
print("\nSummary statistics:")
print(df.describe())
print(df.columns)
categorical_cols = df.select_dtypes(include=['object']).columns
print("\nUnique values in categorical columns:")
#list og categorical column 
categorical_cols = df.select_dtypes(include=['object']).columns.drop('customerID') 
fig, axes = plt.subplots(4, 4, figsize=(20, 20))
axes = axes.flatten() # convert 2d grid to 1d
for i, col in enumerate(categorical_cols):
    sns.countplot(data=df, x=col, hue='Churn', ax=axes[i], palette='Set2')
    axes[i].set_title(f'Churn based on {col}', fontsize=12, fontweight='bold')
    axes[i].set_xlabel(col, fontsize=10)
    
    # if text is long it can be overlapped 
    axes[i].tick_params(axis='x', rotation=45) 
    axes[i].grid(True, linestyle='--', alpha=0.6)
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.show()
#checking the distribution of numeric columns using histogram
dist_cols=['tenure', 'MonthlyCharges', 'TotalCharges']
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(dist_cols):
    sns.histplot(data=df, x=col, hue='Churn', ax=axes[i], kde=True, palette='Set1')
    axes[i].set_title(f'Distribution of {col} by Churn', fontsize=12)
    axes[i].set_xlabel(col, fontsize=10)
    axes[i].set_ylabel('Count', fontsize=10)
    axes[i].grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
#label encoding for binary columns

df_encoded = df.copy()

binary_cols = [col for col in df_encoded.columns if df_encoded[col].nunique() == 2 and df_encoded[col].dtype == 'str']
le = LabelEncoder()
for col in binary_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col])

print("✅ Label Encoding Done for Binary Columns:\n", binary_cols)
print("\nDataset after Label Encoding:",df_encoded.info())
multi_class_cols = [col for col in df_encoded.columns if df_encoded[col].dtype == 'str' and col != 'customerID']
df_encoded = pd.get_dummies(df_encoded, columns=multi_class_cols, drop_first=True)
# drop customer id 
if 'customerID' in df_encoded.columns:
    df_encoded.drop('customerID', axis=1, inplace=True)

print("\n✅ One-Hot Encoding Done for Multi-Class Columns!")
print(f"New Dataset Shape: {df_encoded.shape}")

scaler = MinMaxScaler()
cols_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
df_encoded[cols_to_scale] = scaler.fit_transform(df_encoded[cols_to_scale])
print("✅ Scaling Done!")
print(df_encoded[cols_to_scale].head())
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(cols_to_scale):
    sns.histplot(data=df_encoded, x=col, hue='Churn', ax=axes[i], kde=True, palette='Set1')
    axes[i].set_title(f' Distribution of {col} by Churn after scaling ', fontsize=12)
    axes[i].set_xlabel(col, fontsize=10)
    axes[i].set_ylabel('Count', fontsize=10)
    axes[i].grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
df_encoded=df_encoded.drop_duplicates()
print("✅ Duplicate rows removed!")
#drop  customerID column as it is not useful for model training
if 'customerID' in df_encoded.columns:
    df_encoded.drop('customerID', axis=1, inplace=True)
print(df_encoded.info())
# Save the cleaned dataset to a new CSV file
df_encoded.to_csv('cleaned_telco_churn_data.csv', index=False)