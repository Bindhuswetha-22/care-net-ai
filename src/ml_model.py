import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import os

# Paths
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "disease_symptoms.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# Create model directory if not exists
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Strip whitespace from column names
df.columns = df.columns.str.strip()

# Combine all symptom columns into a single list per row
symptom_cols = [col for col in df.columns if col.startswith("Symptom")]
df['Symptoms'] = df[symptom_cols].apply(lambda x: [s for s in x if pd.notna(s)], axis=1)

# Encode symptoms
mlb = MultiLabelBinarizer()
X = mlb.fit_transform(df['Symptoms'])
y = df['Disease']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model and encoder
joblib.dump(model, os.path.join(MODEL_DIR, "symptom_model.pkl"))
joblib.dump(mlb, os.path.join(MODEL_DIR, "symptom_encoder.pkl"))

print("✅ ML model saved successfully")
