import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from data_cleaning import clean_cars_data
from data_preprocessing import split_features_target
from feature_engineering import add_features

DATA_PATH = "data/cars.csv"
MODEL_PATH = "models/car_price_model.joblib"


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}, y_pred


def main():
    df = clean_cars_data(DATA_PATH)
    df = add_features(df)
    X, y = split_features_target(df)

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = joblib.load(MODEL_PATH)
    metrics, y_pred = evaluate_model(model, X_test, y_test)

    print("Rezultati evaluacije:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.2f}")

    sample = pd.DataFrame({
        "stvarna_cena": y_test.values[:10],
        "predvidjena_cena": np.round(y_pred[:10], 2),
    })
    sample["greska"] = (sample["stvarna_cena"] - sample["predvidjena_cena"]).abs().round(2)
    print()
    print("Primeri predikcija:")
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
