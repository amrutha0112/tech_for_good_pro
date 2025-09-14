# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
df = pd.read_csv("2019.csv")

# Define target
target = 'Do you *currently* have a mental health disorder?'

# Define selected features
features = [
    '*Are you self-employed?*',
    'How many employees does your company or organization have?',
    'Is your employer primarily a tech company/organization?',
    'Is your primary role within your company related to tech/IT?',
    'Does your employer provide mental health benefits as part of healthcare coverage?',
    'Do you know the options for mental health care available under your employer-provided health coverage?',
    'Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?',
    'Would you feel comfortable discussing a mental health issue with your direct supervisor(s)?',
    'Would you feel comfortable discussing a mental health issue with your coworkers?'
]

# Drop rows with missing target
df = df[features + [target]].dropna(subset=[target])

# Keep only Yes/No responses
df = df[df[target].isin(['Yes', 'No'])]

# Encode target: Yes -> 1, No -> 0
y = df[target].apply(lambda x: 1 if x == 'Yes' else 0)
X = df[features]

# All features are categorical
categorical_cols = features

# Categorical transformer
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Full preprocessing pipeline (only categorical)
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', categorical_transformer, categorical_cols)
    ]
)

# Model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=42))
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "random_forest_osmi_model.joblib")
print("Model saved as random_forest_osmi_model.joblib")
