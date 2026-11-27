import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


print("Loading noisy dataset...")

df = pd.read_csv("noisy_adult.csv")

# --------------------------------------------------
# FEATURES
# --------------------------------------------------

features = [
    "age",
    "workclass",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country"
]

X = df[features]

y = df["income"]


# --------------------------------------------------
# CATEGORICAL / NUMERICAL FEATURES
# --------------------------------------------------

categorical_features = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country"
]

numeric_features = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week"
]


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)


# --------------------------------------------------
# MODEL
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=80,
    max_depth=12,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)


pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# --------------------------------------------------
# TRAIN / TEST
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Training model...")

pipeline.fit(
    X_train,
    y_train
)


# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

test_predictions = pipeline.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print()
print("Model Test Accuracy:",
      round(test_accuracy * 100, 2), "%")


# --------------------------------------------------
# PREDICT ENTIRE DATASET
# --------------------------------------------------

print("Analyzing all records...")

df["predicted_label"] = pipeline.predict(X)

probabilities = pipeline.predict_proba(X)

df["confidence"] = probabilities.max(axis=1)


# --------------------------------------------------
# LABEL DISAGREEMENT
# --------------------------------------------------

df["label_mismatch"] = (
    df["income"] != df["predicted_label"]
)


# --------------------------------------------------
# NOISE SCORE
# --------------------------------------------------

df["noise_score"] = (
    1 - df["confidence"]
)

# Add strong penalty for label disagreement

df.loc[
    df["label_mismatch"],
    "noise_score"
] += 0.5

df["noise_score"] = (
    df["noise_score"].clip(0, 1)
)


# --------------------------------------------------
# HUMAN REVIEW STATUS
# --------------------------------------------------

df["review_status"] = "Pending"


# --------------------------------------------------
# SORT SUSPICIOUS SAMPLES
# --------------------------------------------------

df = df.sort_values(
    "noise_score",
    ascending=False
)


# --------------------------------------------------
# SAVE
# --------------------------------------------------

df.to_csv(
    "detected_data.csv",
    index=False
)


# --------------------------------------------------
# STATISTICS
# --------------------------------------------------

suspicious = df[
    df["label_mismatch"]
]

print()
print("====================================")
print("NOISE DETECTION COMPLETE")
print("====================================")

print("Total records:",
      len(df))

print("Suspicious records:",
      len(suspicious))

print(
    "Suspicious percentage:",
    round(
        len(suspicious) / len(df) * 100,
        2
    ),
    "%"
)

print()
print("Top suspicious samples:")
print(
    df[
        [
            "age",
            "education",
            "occupation",
            "income",
            "predicted_label",
            "confidence",
            "noise_score"
        ]
    ].head(10)
)