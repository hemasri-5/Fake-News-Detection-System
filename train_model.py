import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

fake_path = os.path.join(DATA_DIR, "Fake.csv")
true_path = os.path.join(DATA_DIR, "True.csv")

if not os.path.exists(fake_path) or not os.path.exists(true_path):
    raise FileNotFoundError(
        "Dataset files missing. Download a Kaggle Fake and Real News dataset "
        "and place Fake.csv and True.csv inside the data folder."
    )

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

# Common Kaggle dataset columns include title and text.
for df in (fake_df, true_df):
    if "text" not in df.columns:
        raise ValueError("Each CSV must contain a 'text' column.")

fake_df["label"] = 0  # 0 = Fake
true_df["label"] = 1  # 1 = Real

def combine_news(df):
    title = df["title"].fillna("") if "title" in df.columns else ""
    text = df["text"].fillna("")
    return (title.astype(str) + " " + text.astype(str)).str.strip()

fake_df["content"] = combine_news(fake_df)
true_df["content"] = combine_news(true_df)

data = pd.concat(
    [fake_df[["content", "label"]], true_df[["content", "label"]]],
    ignore_index=True
)
data = data.dropna()
data = data[data["content"].str.len() > 20]
data = data.drop_duplicates(subset=["content"])

X = data["content"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Pipeline ensures the same TF-IDF transformation is used during prediction.
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_df=0.7,
        min_df=2,
        ngram_range=(1, 2),
        max_features=50000
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Test accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("\nClassification report:\n", classification_report(
    y_test, predictions, target_names=["Fake", "Real"]
))
print("Confusion matrix:\n", confusion_matrix(y_test, predictions))

joblib.dump(model, os.path.join(MODEL_DIR, "fake_news_model.pkl"))
print("\nModel saved to models/fake_news_model.pkl")
