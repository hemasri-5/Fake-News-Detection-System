
from flask import Flask, render_template, request, flash
import mysql.connector
from mysql.connector import Error
import joblib
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-secret-key")

MODEL_PATH = os.path.join("models", "fake_news_model.pkl")


# Database connection function
def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "fake_news_db")
    )


# Load trained machine learning model
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained model not found.")
    return joblib.load(MODEL_PATH)


# Home page and news prediction
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    news_text = ""

    if request.method == "POST":
        news_text = request.form.get("news_text", "").strip()

        if len(news_text) < 20:
            flash(
                "Please enter a news article with at least 20 characters.",
                "warning"
            )
            return render_template(
                "index.html",
                prediction=None,
                news_text=news_text
            )

        try:
            model = load_model()

            predicted_label = int(model.predict([news_text])[0])
            prediction = "REAL" if predicted_label == 1 else "FAKE"

            if hasattr(model, "predict_proba"):
                confidence = round(
                    float(max(model.predict_proba([news_text])[0])) * 100,
                    2
                )

            # Save prediction only if database history is enabled
            if os.getenv("ENABLE_DB_HISTORY", "true").lower() == "true":
                connection = get_db_connection()
                try:
                    cursor = connection.cursor()

                    sql = """
                        INSERT INTO prediction_history
                        (news_text, prediction, confidence)
                        VALUES (%s, %s, %s)
                    """

                    cursor.execute(
                        sql,
                        (news_text, prediction, confidence)
                    )
                    connection.commit()

                    cursor.close()
                finally:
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

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        news_text=news_text
    )


# Prediction history page
@app.route("/history")
def history():

    # Online deployment: database history is disabled
    if os.getenv("ENABLE_DB_HISTORY", "true").lower() != "true":
        return render_template("history.html", rows=[])

    try:
        connection = get_db_connection()

        try:
            cursor = connection.cursor(dictionary=True)

            cursor.execute("""
                SELECT id, news_text, prediction, confidence, created_at
                FROM prediction_history
                ORDER BY created_at DESC
                LIMIT 100
            """)

            rows = cursor.fetchall()
            cursor.close()

        finally:
            connection.close()

        return render_template("history.html", rows=rows)

    except Error as e:
        flash("Could not load history from MySQL: " + str(e), "danger")
        return render_template("history.html", rows=[])


if __name__ == "__main__":
    app.run(debug=True)
