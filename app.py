from flask import Flask, render_template, request, flash
import mysql.connector
from mysql.connector import Error
import joblib
import os
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()
print("ENV FILE LOADED:", os.path.exists(".env"))
print("DB USER:", os.getenv("DB_USER"))
print("PASSWORD FOUND:", bool(os.getenv("DB_PASSWORD")))
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-secret-key")

MODEL_PATH = os.path.join("models", "fake_news_model.pkl")

# Save prediction history only when database is enabled.
if os.getenv("ENABLE_DB_HISTORY", "true").lower() == "true":
    connection = get_db_connection()
    cursor = connection.cursor()
    sql = """
        INSERT INTO prediction_history (news_text, prediction, confidence)
        VALUES (%s, %s, %s)
    """
    cursor.execute(sql, (news_text, prediction, confidence))
    connection.commit()
    cursor.close()
    connection.close()
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Put Fake.csv and True.csv in the data folder, "
            "then run: python train_model.py"
        )
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    news_text = ""

    if request.method == "POST":
        news_text = request.form.get("news_text", "").strip()

        if len(news_text) < 20:
            flash("Please enter a news article with at least 20 characters.", "warning")
            return render_template("index.html", prediction=None, news_text=news_text)

        try:
            model = load_model()
            predicted_label = int(model.predict([news_text])[0])
            prediction = "REAL" if predicted_label == 1 else "FAKE"

            # Probability is available for Logistic Regression.
            confidence = None
            if hasattr(model, "predict_proba"):
                confidence = round(float(max(model.predict_proba([news_text])[0])) * 100, 2)

            # Save each prediction to MySQL.
            connection = get_db_connection()
            cursor = connection.cursor()
            sql = """
                INSERT INTO prediction_history (news_text, prediction, confidence)
                VALUES (%s, %s, %s)
            """
            cursor.execute(sql, (news_text, prediction, confidence))
            connection.commit()
            cursor.close()
            connection.close()

            return render_template(
                "index.html",
                prediction=prediction,
                confidence=confidence,
                news_text=news_text
            )

        except FileNotFoundError as e:
            flash(str(e), "danger")
        except Error as e:
            flash("MySQL connection/save error: " + str(e), "danger")
        except Exception as e:
            flash("Error: " + str(e), "danger")

    return render_template("index.html", prediction=prediction, news_text=news_text)

@app.route("/history")
def history():
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute("""
            SELECT id, news_text, prediction, confidence, created_at
            FROM prediction_history
            ORDER BY created_at DESC
            LIMIT 100
        """)
        rows = cursor.fetchall()
        cursor.close()
        connection.close()
        return render_template("history.html", rows=rows)
    except Error as e:
        flash("Could not load history from MySQL: " + str(e), "danger")
        return render_template("history.html", rows=[])

if __name__ == "__main__":
    app.run(debug=True)
