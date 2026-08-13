import datetime

HIGH_MILEAGE_THRESHOLD_KM = 300_000
NEWER_CAR_MAX_AGE_YEARS = 5


def add_features(df):
    df = df.copy()
    current_year = datetime.date.today().year

    df["car_age"] = current_year - df["year"]
    safe_age = df["car_age"].replace(0, 1)
    df["mileage_per_year"] = df["mileage_km"] / safe_age
    df["engine_volume_liters"] = df["volume_cm3"] / 1000
    df["is_newer_car"] = (df["car_age"] <= NEWER_CAR_MAX_AGE_YEARS).astype(int)
    df["is_high_mileage"] = (df["mileage_km"] > HIGH_MILEAGE_THRESHOLD_KM).astype(int)
    df["brand_model"] = df["make"] + "_" + df["model"]

    return df
