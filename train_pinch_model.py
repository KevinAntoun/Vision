# train_multi_class_pinch_model.py
# Trains a 6-class SVM model and saves it.
# Classes:
# 0: No-Pinch, 1: Index-Pinch, 2: Middle-Pinch, 3: Fist-Open-Fast, 4: Fist-Close-Fast, 5: Two-Finger-Scroll

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import numpy as np

DATA_FILE = 'pinch_multi_class_data.csv'
try:
    data = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    print(f"Error: '{DATA_FILE}' not found. Please run 'collect_multi_class_pinch_data.py' first.")
    raise SystemExit(1)

# Expect 13 columns (1 label + 12 features) — unchanged schema
expected_cols = 1 + 12
if data.shape[1] != expected_cols:
    raise ValueError(f"Expected {expected_cols} columns (1 label + 12 features), got {data.shape[1]}.")

# Separate features and labels
X = data.drop('class', axis=1).values.astype(np.float32)
y = data['class'].values.astype(int)

# Try a stratified split; if some classes are tiny, fall back gracefully
test_size = 0.2
do_strat = True
class_counts = pd.Series(y).value_counts().sort_index()
# If any class has <2 samples, stratified split can fail; also ensure expected 6 classes exist
if len(class_counts) < 2:
    raise ValueError("Not enough classes in the dataset to train.")
if (class_counts < 2).any():
    print("Warning: Some classes have <2 samples; falling back to non-stratified split.")
    do_strat = False

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y if do_strat else None
    )
except ValueError as e:
    print(f"Stratified split failed ({e}). Falling back to non-stratified split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=None
    )

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Train SVM (rbf + class_weight balanced to help uneven class counts)
svm_model = SVC(kernel='rbf', C=20, gamma='scale', class_weight='balanced', probability=False)
svm_model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = svm_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%\n")

target_names = ['No-Pinch', 'Index-Pinch', 'Middle-Pinch', 'Fist-Open-Fast', 'Fist-Close-Fast', 'Two-Finger-Scroll']
# Show report only for labels that actually appear in y_test to avoid warnings
labels_present = np.unique(y_test)
print("Classification Report:")
print(classification_report(y_test, y_pred,
                            labels=labels_present,
                            target_names=[target_names[i] for i in labels_present]))

# Save
MODEL_FILE = 'pinch_multi_class_svm.pkl'
SCALER_FILE = 'pinch_multi_class_scaler.pkl'
with open(MODEL_FILE, 'wb') as f: pickle.dump(svm_model, f)
with open(SCALER_FILE, 'wb') as f: pickle.dump(scaler, f)
print(f"\nSVM model and scaler saved to '{MODEL_FILE}' and '{SCALER_FILE}'")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=range(6))
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (6-class)')
plt.tight_layout()
plt.show()
