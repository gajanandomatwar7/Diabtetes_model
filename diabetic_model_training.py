import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
import pickle
import os

# ============================================
# 1. LOAD AND EXPLORE THE DATASET
# ============================================

# Update this path to where your diabetes.csv is located locally
diabetes_dataset = pd.read_csv('./content/diabetes.csv')

# Display first 5 rows
print("First 5 rows of the dataset:")
print(diabetes_dataset.head())
print("\n")

# Dataset shape
print(f"Dataset shape: {diabetes_dataset.shape}")
print("\n")

# Statistical measures
print("Statistical description:")
print(diabetes_dataset.describe())
print("\n")

# Outcome distribution
print("Outcome value counts:")
print(diabetes_dataset['Outcome'].value_counts())
print("\n")

# Mean values grouped by outcome
print("Mean values by Outcome:")
print(diabetes_dataset.groupby('Outcome').mean())
print("\n")

# ============================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================

X = diabetes_dataset.drop(columns='Outcome')
Y = diabetes_dataset['Outcome']

print(f"Features shape: {X.shape}")
print(f"Target shape: {Y.shape}")
print("\n")

# ============================================
# 3. SPLIT INTO TRAIN AND TEST SETS
# ============================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

print(f"Original data shape: {X.shape}")
print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")
print("\n")

# ============================================
# 4. CREATE PIPELINE (SCALER + MODEL)
# ============================================

# Pipeline combines preprocessing and model into one object
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', svm.SVC(kernel='linear'))
])

# Train the entire pipeline
pipeline.fit(X_train, Y_train)

# ============================================
# 5. EVALUATE THE PIPELINE
# ============================================

# Accuracy on training data
train_pred = pipeline.predict(X_train)
train_accuracy = accuracy_score(train_pred, Y_train)
print(f'Accuracy score of the training data: {train_accuracy:.4f}')

# Accuracy on test data
test_pred = pipeline.predict(X_test)
test_accuracy = accuracy_score(test_pred, Y_test)
print(f'Accuracy score of the test data: {test_accuracy:.4f}')
print("\n")

# ============================================
# 6. TEST WITH A SAMPLE INPUT
# ============================================

input_data = pd.DataFrame([{
    'Pregnancies': 5,
    'Glucose': 166,
    'BloodPressure': 72,
    'SkinThickness': 19,
    'Insulin': 175,
    'BMI': 25.8,
    'DiabetesPedigreeFunction': 0.587,
    'Age': 51
}])

# Predict using the pipeline (scaler + model handled automatically)
prediction = pipeline.predict(input_data)
print(f"Prediction: {prediction}")

if prediction[0] == 0:
    print('The person is not diabetic')
else:
    print('The person is diabetic')

print("\n")

# ============================================
# 7. SAVE THE PIPELINE AS SINGLE PICKLE FILE
# ============================================

# Create directory for saved models
save_dir = 'saved_models'
os.makedirs(save_dir, exist_ok=True)

# Save the entire pipeline (scaler + model in one file)
pipeline_filename = os.path.join(save_dir, 'diabetes_pipeline.pkl')
with open(pipeline_filename, 'wb') as file:
    pickle.dump(pipeline, file)

print(f"Pipeline saved successfully as: {pipeline_filename}")
print("\n✅ Single pickle file saved! Ready for Streamlit deployment.")