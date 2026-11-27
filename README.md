
# Human-Efficient Noisy Training-Data Cleaning and Relabelling Platform

## Project Overview
This project is a Human-in-the-Loop machine learning platform
designed to identify potentially incorrect or noisy labels in
training datasets and support human review and relabelling.

## Features
- User Login and Signup
- CSV/Dataset Upload
- Automated Dataset Preprocessing
- Machine Learning-Based Label Prediction
- Suspicious Label Detection
- Confidence Score and Noise Score
- Interactive Dashboard
- Human Review: Keep, Relabel and Remove

## Technologies Used
- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- HTML
- CSS
- SQLite

## Project Workflow
1. Upload the Adult Census Income dataset.
2. Preprocess the dataset.
3. Introduce controlled label noise for testing.
4. Train a Random Forest classification model.
5. Identify potentially suspicious labels.
6. Display suspicious records in the dashboard.
7. Allow users to review the records.

## How to Run

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies.
4. Run the Flask application.

## Installation

pip install -r requirements.txt

## Run Application

python app.py

## Note
The project uses synthetically injected label noise
to demonstrate noisy-label detection and human review.
