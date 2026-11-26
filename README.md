# Fake News Detection System (Python + MySQL + HTML/CSS)

## 1. Project structure

```text
fake_news_detection/
│ app.py
│ train_model.py
│ database.sql
│ requirements.txt
│ .env.example
│ README.md
├── data/
│   ├── Fake.csv
│   └── True.csv
├── models/
├── templates/
│   ├── index.html
│   └── history.html
└── static/
    └── style.css
```

## 2. Requirements

Install Python 3.10 or newer, MySQL Server, and a code editor such as VS Code.

## 3. Install Python packages

Open the VS Code terminal inside this project folder:

```powershell
py -m pip install -r requirements.txt
```

If `py` is unavailable, use the full path to your Python executable followed by `-m pip install -r requirements.txt`.

## 4. Prepare the dataset

Download a Kaggle Fake and Real News dataset. The commonly used dataset has two files:
- `Fake.csv`
- `True.csv`

Put both files in the `data` folder. Each file must contain a `text` column. A `title` column is optional.

Do not use a tiny sample for final evaluation. Check the dataset's license and source before using it in a submission.

## 5. Create the MySQL database

1. Open MySQL Workbench or MySQL command line.
2. Open `database.sql`.
3. Execute the complete SQL script.

This creates database `fake_news_db` and table `prediction_history`.

## 6. Configure the database password

Copy `.env.example` to a new file named `.env`.

Update `DB_USER` and `DB_PASSWORD` with your MySQL login details. Keep `.env` private and do not upload it to GitHub.

Example:

```env
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_actual_password
DB_NAME=fake_news_db
FLASK_SECRET_KEY=use-a-long-random-secret
```

If your MySQL root account has no password, set `DB_PASSWORD=`.

## 7. Train the machine learning model

Run:

```powershell
py train_model.py
```

The program trains a TF-IDF + Logistic Regression pipeline, prints evaluation metrics, and saves the model to `models/fake_news_model.pkl`.

## 8. Run the Flask website

```powershell
py app.py
```

Open this address in your browser:

`http://127.0.0.1:5000`

Enter a news article and click **Detect News**. Open **Prediction History** to view records saved in MySQL.

## 9. How the project works

1. User enters a news article in the HTML page.
2. Flask receives the article.
3. The saved ML pipeline converts the text using TF-IDF and predicts a class.
4. The result is shown on the webpage.
5. Flask stores the article, prediction, confidence score, and date in MySQL.

Label mapping:
- `0` = Fake
- `1` = Real

## 10. Important note

The model learns patterns from its training dataset. It does not independently verify facts or sources. A high confidence score is not a guarantee that a news article is true. Describe the output as a model prediction in your project report.
