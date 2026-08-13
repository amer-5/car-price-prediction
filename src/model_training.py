import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_cleaning import clean_cars_data
from data_preprocessing import build_preprocessor, split_features_target
from feature_engineering import add_features

DATA_PATH = "data/cars.csv"
MODEL_PATH = "models/car_price_model.joblib"


def load_dataset(path=DATA_PATH):
    df = clean_cars_data(path)
    df = add_features(df)
    return df


def train_and_save(model, model_path=MODEL_PATH):
    df = load_dataset()
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("regressor", model),
    ])
    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, model_path)
    print(f"Model sacuvan u {model_path}")

    return pipeline, X_test, y_test


def main():
    baseline_model = RandomForestRegressor(
        n_estimators=150, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    train_and_save(baseline_model)


if __name__ == "__main__":
    main()
