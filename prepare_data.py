import pandas as pd
import numpy as np

# UCI Adult dataset columns
columns = [
    "age",
    "workclass",
    "fnlwgt",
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
    "native_country",
    "income"
]

print("Loading UCI Adult dataset...")

df = pd.read_csv(
    "adult.data",
    names=columns,
    skipinitialspace=True
)

# Remove missing values
df = df.replace("?", np.nan)
df = df.dropna().reset_index(drop=True)

df.insert(
    0,
    "id",
    range(1, len(df) + 1)
)

print("Clean records:", len(df))

# Convert target
df["income"] = df["income"].str.replace(".", "", regex=False)

# Keep only two labels
df = df[df["income"].isin(["<=50K", ">50K"])].reset_index(drop=True)

# Save original clean data
df.to_csv("clean_adult.csv", index=False)

# --------------------------------------------------
# INTRODUCE CONTROLLED LABEL NOISE
# --------------------------------------------------

np.random.seed(42)

noise_percentage = 0.10

number_of_noisy_labels = int(
    len(df) * noise_percentage
)

noise_indices = np.random.choice(
    df.index,
    size=number_of_noisy_labels,
    replace=False
)

# Save the correct labels for evaluation
df["true_income"] = df["income"]

# Flip labels
for index in noise_indices:

    if df.loc[index, "income"] == "<=50K":
        df.loc[index, "income"] = ">50K"
    else:
        df.loc[index, "income"] = "<=50K"

# Save noisy dataset
df.to_csv("noisy_adult.csv", index=False)

print()
print("====================================")
print("DATA PREPARATION COMPLETE")
print("====================================")
print("Total records:", len(df))
print("Artificial noisy labels:", number_of_noisy_labels)
print("Noise percentage:", noise_percentage * 100, "%")
print()
print("Created:")
print("clean_adult.csv")
print("noisy_adult.csv")