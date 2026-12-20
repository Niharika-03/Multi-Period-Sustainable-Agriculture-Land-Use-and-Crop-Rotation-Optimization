import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv("data/raw/crop_yield.csv")

print("=" * 60)
print("CROP YIELD PREDICTION - ML TRAINING")
print("=" * 60)

print("\nDataset shape:", df.shape)


# ============================================================
# 2. CLEAN TEXT COLUMNS
# ============================================================

df["Crop"] = df["Crop"].str.strip()
df["Season"] = df["Season"].str.strip()
df["State"] = df["State"].str.strip()


# ============================================================
# 3. SELECT FEATURES
# ============================================================

features = [
    "Crop",
    "Crop_Year",
    "Season",
    "State",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide"
]

target = "Yield"

X = df[features]
y = df[target]


# ============================================================
# 4. CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

train_data = df[df["Crop_Year"] <= 2016]
test_data = df[df["Crop_Year"] >= 2017]

X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

print("\nTraining years: 1997 - 2016")
print("Testing years : 2017 - 2020")

print("\nTraining records:", len(X_train))
print("Testing records :", len(X_test))


# ============================================================
# 5. PREPROCESSING
# ============================================================

categorical_features = [
    "Crop",
    "Season",
    "State"
]

numerical_features = [
    "Crop_Year",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide"
]

preprocessor = ColumnTransformer(
    transformers=[

        (
            "categorical",

            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),

                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ]),

            categorical_features
        ),

        (
            "numerical",

            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                )
            ]),

            numerical_features
        )
    ]
)


# ============================================================
# 6. DEFINE 3 ML MODELS
# ============================================================

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}


# ============================================================
# 7. TRAIN MODELS
# ============================================================

results = {}

trained_models = {}


for name, model in models.items():

    print("\n" + "-" * 60)
    print("Training:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    trained_models[name] = pipeline

    print("MAE :", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R²  :", round(r2, 4))

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        pipeline,
        f"models/{filename}"
    )

    print("Saved:", f"models/{filename}")


# ============================================================
# 8. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

results_df = pd.DataFrame(results).T

print(
    results_df.round(4)
)


# ============================================================
# 9. FIND BEST MODEL
# ============================================================

best_model_name = results_df["R2"].idxmax()

best_model = trained_models[best_model_name]

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print("Model:", best_model_name)
print("R²:", round(results_df.loc[best_model_name, "R2"], 4))
print("MAE:", round(results_df.loc[best_model_name, "MAE"], 4))
print("RMSE:", round(results_df.loc[best_model_name, "RMSE"], 4))


# ============================================================
# 10. SAVE BEST MODEL
# ============================================================

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print("\nBest model saved as:")
print("models/best_model.pkl")


# ============================================================
# 11. FINISH
# ============================================================

print("\n" + "=" * 60)
print("ML TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)