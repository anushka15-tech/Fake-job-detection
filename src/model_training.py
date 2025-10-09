import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Load cleaned data
df = pd.read_csv('../data/cleaned_job_postings.csv')

print("Data loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("First 5 rows:")
print(df.head())

# Feature aur target select karo
X_raw = df['description'].fillna('')  # description ko feature use kar rahe hain
y = df['fraudulent']                  # label (0/1)

# Text vectorize karo (Bag of Words)
from sklearn.feature_extraction.text import CountVectorizer
vec = CountVectorizer(stop_words="english", max_features=2000)
X = vec.fit_transform(X_raw)

# Train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Model train karo
from sklearn.ensemble import RandomForestClassifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Predict aur evaluate karo
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save trained model and vectorizer (future use)
import joblib
joblib.dump(clf, '../models/fake_job_rf_model.pkl')
joblib.dump(vec, '../models/fake_job_vec.pkl')

print("Model trained & saved successfully!")
