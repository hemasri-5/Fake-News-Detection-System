CREATE DATABASE IF NOT EXISTS fake_news_db;
USE fake_news_db;

CREATE TABLE IF NOT EXISTS prediction_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    news_text TEXT NOT NULL,
    prediction ENUM('REAL', 'FAKE') NOT NULL,
    confidence DECIMAL(5,2) NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
