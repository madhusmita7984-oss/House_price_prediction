import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = os.path.join("data", "Bangalore.csv")
MODEL_PATH = os.path.join("model", "price.pkl")


def parse_sqft(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if "-" in s:
        parts = s.split("-")
        try:
            return (float(parts[0]) + float(parts[1])) / 2.0
        except ValueError:
            return np.nan
    match = re.search(r"[\d.]+", s)
    return float(match.group()) if match else np.nan


def parse_bhk(val):
    if pd.isna(val):
        return np.nan
    match = re.search(r"\d+", str(val))
    return float(match.group()) if match else np.nan


def load_and_prepare(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Map common Bangalore.csv column names to standard names
    rename_map = {
        "total_sqft": "area",
        "size": "bedrooms",
        "bhk": "bedrooms",
        "no. of bedrooms": "bedrooms",
        "bath": "bathrooms",
        "age": "property_age",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    if "area" in df.columns:
        df["area"] = df["area"].apply(parse_sqft)
    if "bedrooms" in df.columns:
        df["bedrooms"] = df["bedrooms"].apply(parse_bhk)

    candidate_features = ["location", "area", "bedrooms", "property_age", "bathrooms"]
    available_features = [c for c in candidate_features if c in df.columns]

    df = df.dropna(subset=["price"])
    df["location"] = df["location"].fillna("Other").astype(str).str.strip()

    # Group rare locations (< 10 listings) to reduce one-hot noise
    loc_counts = df["location"].value_counts()
    rare_locs = loc_counts[loc_counts < 10].index
    df["location"] = df["location"].replace(rare_locs, "Other")

    return df, available_features


def main():
    df, features = load_and_prepare(DATA_PATH)
    print(f"Loaded {len(df)} rows | Using features: {features}\n")

    X = df[features]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_cols = [c for c in features if c != "location"]
    categorical_cols = ["location"]

    prep_linear = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
    ])

    prep_tree = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
    ])

    models = {
        "Linear Regression": Pipeline([("prep", prep_linear), ("model", LinearRegression())]),
        "Decision Tree": Pipeline([("prep", prep_tree), ("model", DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42))]),
        "Random Forest": Pipeline([("prep", prep_tree), ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))]),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for name, pipe in models.items():
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        results.append({
            "Model": name,
            "CV MAE": round(-scores["test_mae"].mean(), 2),
            "CV RMSE": round(-scores["test_rmse"].mean(), 2),
            "Test MAE": round(mean_absolute_error(y_test, preds), 2),
            "Test RMSE": round(root_mean_squared_error(y_test, preds), 2),
            "Test R2": round(r2_score(y_test, preds), 4),
        })

    summary = pd.DataFrame(results).sort_values("CV RMSE")
    print(summary.to_string(index=False))

    best_name = summary.iloc[0]["Model"]
    best_pipe = models[best_name]

    os.makedirs("model", exist_ok=True)
    artifact = {
        "pipeline": best_pipe,
        "features": features,
        "locations": sorted(df["location"].unique().tolist()),
        "best_model_name": best_name,
        "metrics": summary.to_dict(orient="records"),
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved best model ({best_name}) -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
