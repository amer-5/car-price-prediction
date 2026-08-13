import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from data_cleaning import clean_cars_data
from data_preprocessing import build_preprocessor, split_features_target
from feature_engineering import add_features
from model_evaluation import evaluate_model

DATA_PATH = "data/cars.csv"
MODEL_PATH = "models/car_price_model.joblib"


def main():
    df = clean_cars_data(DATA_PATH)
    df = add_features(df)
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results = []
    fitted = {}

    for name, regressor in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", regressor),
        ])
        pipeline.fit(X_train, y_train)
        metrics, _ = evaluate_model(pipeline, X_test, y_test)

        print(f"=== {name} ===")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.2f}")

        results.append({"model": name, **metrics})
        fitted[name] = regressor

    results_df = pd.DataFrame(results).sort_values("MAE")
    print()
    print("Poredjenje modela (sortirano po MAE):")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    print(f"\nNajbolji model: {best_name}")

    final_pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("regressor", fitted[best_name]),
    ])
    final_pipeline.fit(X, y)

    joblib.dump(final_pipeline, MODEL_PATH)
    print(f"Finalni model sacuvan u {MODEL_PATH}")


if __name__ == "__main__":
    main()
