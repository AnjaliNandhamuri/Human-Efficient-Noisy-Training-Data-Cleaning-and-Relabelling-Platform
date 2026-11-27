import os
import sys
import sqlite3
import subprocess
from functools import wraps

import pandas as pd

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, session
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app.secret_key = "change-this-to-a-long-random-secret-key"

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

DATABASE = os.path.join(BASE_DIR, "users.db")
UPLOAD_FOLDER = BASE_DIR

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# --------------------------------------------------
# DATABASE: USER REGISTRATION AND LOGIN
# --------------------------------------------------

def get_db_connection():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_db_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


init_db()


# --------------------------------------------------
# LOGIN REQUIRED DECORATOR
# --------------------------------------------------

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:
            flash("Please login to continue.")
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    return render_template("home.html")


# --------------------------------------------------
# SIGNUP
# --------------------------------------------------

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("Please fill in all fields.")
            return redirect(url_for("signup"))

        if len(password) < 6:
            flash("Password must contain at least 6 characters.")
            return redirect(url_for("signup"))

        hashed_password = generate_password_hash(password)

        connection = get_db_connection()

        try:
            connection.execute(
                """
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
                """,
                (name, email, hashed_password)
            )

            connection.commit()

            flash("Account created successfully. Please login.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("This email is already registered.")
            return redirect(url_for("signup"))

        finally:
            connection.close()

    return render_template("signup.html")


# --------------------------------------------------
# LOGIN
# --------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        connection = get_db_connection()

        user = connection.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        connection.close()

        if user and check_password_hash(user["password"], password):

            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            flash("Login successful!")

            return redirect(url_for("home"))

        flash("Invalid email or password.")

    return render_template("login.html")


# --------------------------------------------------
# LOGOUT
# --------------------------------------------------

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.")

    return redirect(url_for("home"))


# --------------------------------------------------
# UPLOAD DATASET
# --------------------------------------------------

@app.route("/upload", methods=["POST"])
@login_required
def upload_dataset():

    if "dataset" not in request.files:
        flash("Please select a dataset.")
        return redirect(url_for("home"))

    file = request.files["dataset"]

    if file.filename == "":
        flash("Please select a dataset.")
        return redirect(url_for("home"))

    filename = secure_filename(file.filename)

    if not filename.lower().endswith((".data", ".csv")):
        flash("Please upload a .data or .csv file.")
        return redirect(url_for("home"))

    try:

        # Save uploaded dataset
        filepath = os.path.join(BASE_DIR, "adult.data")

        file.save(filepath)

        # Check whether required Python files exist
        prepare_script = os.path.join(
            BASE_DIR, "prepare_data.py"
        )

        detector_script = os.path.join(
            BASE_DIR, "noise_detector.py"
        )

        if not os.path.exists(prepare_script):
            raise Exception("prepare_data.py was not found.")

        if not os.path.exists(detector_script):
            raise Exception("noise_detector.py was not found.")

        # ------------------------------------------
        # STEP 1: DATA PREPROCESSING
        # ------------------------------------------

        result1 = subprocess.run(
            [sys.executable, prepare_script],
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )

        if result1.returncode != 0:
            raise Exception(
                "Data preprocessing failed: " +
                result1.stderr[-2000:]
            )

        # ------------------------------------------
        # STEP 2: AI NOISE DETECTION
        # ------------------------------------------

        result2 = subprocess.run(
            [sys.executable, detector_script],
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )

        if result2.returncode != 0:
            raise Exception(
                "AI noise detection failed: " +
                result2.stderr[-2000:]
            )

        # ------------------------------------------
        # STEP 3: VERIFY DASHBOARD DATA
        # ------------------------------------------

        detected_file = os.path.join(
            BASE_DIR, "detected_data.csv"
        )

        if not os.path.exists(detected_file):
            raise Exception(
                "detected_data.csv was not created."
            )

        if os.path.getsize(detected_file) == 0:
            raise Exception(
                "The detected data file is empty."
            )

        # Verify that the dashboard can read the file
        detected_df = pd.read_csv(detected_file)

        if detected_df.empty:
            raise Exception(
                "No records were found in the uploaded dataset."
            )

        # ------------------------------------------
        # STEP 4: OPEN DASHBOARD AUTOMATICALLY
        # ------------------------------------------

        flash("Dataset uploaded and analyzed successfully!")

        return redirect(url_for("dashboard"))

    except Exception as error:

        flash("Upload failed: " + str(error))

        return redirect(url_for("home"))


# --------------------------------------------------
# SUSPICIOUS DATA DASHBOARD
# --------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():

    detected_file = os.path.join(
        BASE_DIR, "detected_data.csv"
    )

    if not os.path.exists(detected_file):
        flash("Please upload a dataset first.")
        return redirect(url_for("home"))

    try:

        df = pd.read_csv(detected_file)

        if df.empty:
            flash("No records available.")
            return redirect(url_for("home"))

        # Convert mismatch values into Boolean values
        df["label_mismatch"] = (
            df["label_mismatch"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        # Add review_status if missing
        if "review_status" not in df.columns:
            df["review_status"] = "Pending"

        # Count suspicious records
        suspicious_df = df[
            df["label_mismatch"]
        ].copy()

        # Dashboard statistics
        total = len(df)

        suspicious = len(suspicious_df)

        reviewed = len(
            df[df["review_status"] != "Pending"]
        )

        relabeled = len(
            df[df["review_status"] == "Relabeled"]
        )

        removed = len(
            df[df["review_status"] == "Removed"]
        )

        # Display suspicious records
        records = suspicious_df.to_dict(
            orient="records"
        )

        return render_template(
            "index.html",
            data=records,
            total=total,
            suspicious=suspicious,
            reviewed=reviewed,
            relabeled=relabeled,
            removed=removed
        )

    except Exception as error:

        flash("Dashboard error: " + str(error))

        return redirect(url_for("home"))


# --------------------------------------------------
# HUMAN REVIEW: KEEP / RELABEL / REMOVE
# --------------------------------------------------

@app.route("/review", methods=["POST"])
@login_required
def review():

    detected_file = os.path.join(
        BASE_DIR, "detected_data.csv"
    )

    try:

        df = pd.read_csv(detected_file)

        record_id = int(request.form.get("id"))
        action = request.form.get("action")

        if action not in ["keep", "relabeled", "remove"]:
            flash("Invalid review action.")
            return redirect(url_for("dashboard"))

        matching_rows = df.index[
            df["id"] == record_id
        ].tolist()

        if not matching_rows:
            flash("Record not found.")
            return redirect(url_for("dashboard"))

        row_index = matching_rows[0]

        if action == "keep":

            df.loc[row_index, "review_status"] = "Kept"

        elif action == "relabeled":

            df.loc[row_index, "income"] = (
                df.loc[row_index, "predicted_label"]
            )

            df.loc[row_index, "review_status"] = "Relabeled"

        elif action == "remove":

            # Marks the record as removed.
            # It does not physically delete the row.
            df.loc[row_index, "review_status"] = "Removed"

        df.to_csv(detected_file, index=False)

        flash("Human review action saved successfully.")

    except Exception as error:

        flash("Review error: " + str(error))

    return redirect(url_for("dashboard"))


# --------------------------------------------------
# FILE SIZE ERROR
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    flash("File is too large. Maximum upload size is 20 MB.")

    return redirect(url_for("home"))


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )