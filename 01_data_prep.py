import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("📂 Loading Lending Club data...")

# Load data
df = pd.read_csv('accepted_2007_to_2018Q4.csv.gz', compression='gzip', low_memory=False)

print(f"✅ Loaded {len(df):,} loan records")
print(f"📊 Columns: {len(df.columns)}")

# Quick look
print("\n🔍 Loan Status Distribution:")
print(df['loan_status'].value_counts())

# Define target: 1 = Default, 0 = Fully Paid
print("\n🎯 Creating target variable...")
default_statuses = ['Charged Off', 'Default', 'Late (31-120 days)', 
                   'Late (16-30 days)', 'Does not meet the credit policy. Status:Charged Off']
df['default'] = df['loan_status'].isin(default_statuses).astype(int)

print(f"Default rate: {df['default'].mean():.2%}")

# Select relevant features
print("\n🔧 Selecting features...")
features_to_keep = [
    'loan_amnt', 'int_rate', 'installment', 'annual_inc', 
    'dti', 'open_acc', 'pub_rec', 'revol_bal', 'revol_util',
    'total_acc', 'mort_acc', 'pub_rec_bankruptcies',
    'grade', 'home_ownership', 'purpose', 'term', 
    'emp_length', 'verification_status', 'default'
]

features_to_keep = [f for f in features_to_keep if f in df.columns]
df_clean = df[features_to_keep].copy()

print(f"Selected {len(features_to_keep)} features")

# Handle missing values
print("\n🧹 Cleaning data...")
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)

categorical_cols = df_clean.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if col != 'default' and df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)

# Convert percentage strings to float
if 'int_rate' in df_clean.columns and df_clean['int_rate'].dtype == 'object':
    df_clean['int_rate'] = df_clean['int_rate'].str.rstrip('%').astype('float')
if 'revol_util' in df_clean.columns and df_clean['revol_util'].dtype == 'object':
    df_clean['revol_util'] = df_clean['revol_util'].str.rstrip('%').astype('float')

print("\n✅ Data cleaned!")
print(f"Final dataset: {len(df_clean):,} rows")

# Sample down for faster training
if len(df_clean) > 50000:
    print(f"\n⚡ Sampling 50,000 records for faster training...")
    df_clean = df_clean.sample(n=50000, random_state=42)

# Split
X = df_clean.drop('default', axis=1)
y = df_clean['default']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\n📊 Split Summary:")
print(f"Training: {len(X_train):,} samples ({y_train.mean():.2%} default)")
print(f"Test: {len(X_test):,} samples ({y_test.mean():.2%} default)")

# Save
print("\n💾 Saving processed data...")
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False, header=True)
y_test.to_csv('y_test.csv', index=False, header=True)

print("\n✅ Data preparation complete!")