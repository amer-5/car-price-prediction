import pandas as pd

COLUMN_RENAME_MAP = {
    "mileage(kilometers)": "mileage_km",
    "volume(cm3)": "volume_cm3",
}

TEXT_COLUMNS = [
    "make",
    "model",
    "condition",
    "fuel_type",
    "color",
    "transmission",
    "drive_unit",
    "segment",
]

MAX_VALID_MILEAGE_KM = 1_000_000
MAX_VALID_VOLUME_CM3 = 8_000
MIN_VALID_PRICE_USD = 100
MAX_VALID_PRICE_USD = 150_000


def clean_cars_data(path):
    df = pd.read_csv(path)
    df = df.rename(columns=COLUMN_RENAME_MAP)

    for col in TEXT_COLUMNS:
        df[col] = df[col].str.strip()

    df = df.drop_duplicates()

    df.loc[df["mileage_km"] > MAX_VALID_MILEAGE_KM, "mileage_km"] = pd.NA
    df.loc[df["volume_cm3"] > MAX_VALID_VOLUME_CM3, "volume_cm3"] = pd.NA

    df = df[(df["priceUSD"] >= MIN_VALID_PRICE_USD) & (df["priceUSD"] <= MAX_VALID_PRICE_USD)]

    df = df.reset_index(drop=True)
    return df
