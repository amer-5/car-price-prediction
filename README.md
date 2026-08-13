# Predikcija cene polovnih automobila

Regresioni model koji na osnovu karakteristika automobila (marka, model, godina, kilometraža,
gorivo, zapremina motora, menjač, pogon, stanje, segment...) procenjuje njegovu tržišnu cenu
u dolarima (`priceUSD`). Cilj je da prodavci na platformi za polovna vozila dobiju okvirnu
preporuku cene prilikom postavljanja oglasa.

## Struktura projekta

```
.
├── data/
│   └── cars.csv                   # skup podataka (56.000+ oglasa)
├── notebooks/
│   ├── 01_eda.ipynb                # istraživanje podataka i identifikacija problema
│   └── 02_modeling.ipynb           # feature engineering, treniranje i evaluacija modela
├── src/
│   ├── data_cleaning.py            # čišćenje sirovih podataka
│   ├── feature_engineering.py      # izvedene karakteristike (car_age, mileage_per_year...)
│   ├── data_preprocessing.py       # ColumnTransformer (imputacija, skaliranje, one-hot)
│   ├── model_training.py           # trenira i čuva bazni model
│   ├── model_evaluation.py         # regresione metrike + primeri predikcija
│   └── model_comparison.py         # poredi više modela, čuva najbolji kao finalni
├── models/
│   └── car_price_model.joblib      # sačuvan finalni model (ceo pipeline)
├── requirements.txt
└── README.md
```

## Podaci

`data/cars.csv` sadrži oglase polovnih automobila: `make`, `model`, `priceUSD` (ciljna
promenljiva), `year`, `condition`, `mileage(kilometers)`, `fuel_type`, `volume(cm3)`, `color`,
`transmission`, `drive_unit`, `segment`.

Detaljna analiza je u [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb). Ključni problemi
uočeni u podacima i rešenja primenjena u `src/data_cleaning.py`:

| Problem | Rešenje |
|---|---|
| Nazivi kolona sa specijalnim karakterima (`mileage(kilometers)`, `volume(cm3)`) | Preimenovane u `mileage_km`, `volume_cm3` |
| 87 potpuno dupliranih redova | Uklonjeni |
| Kilometraža sa "sentinel" vrednostima (npr. `1111111`, `5555555`, > 1.000.000 km) | Postavljeno na NaN, kasnije imputirano medijanom |
| Zapremina motora > 8000 cm³ (verovatna greška unosa, npr. 20000 cm³) | Postavljeno na NaN, kasnije imputirano medijanom |
| 2 cene ispod 100$ i 7 cena preko 150.000$ | Redovi uklonjeni (ekstremni outlieri) |
| Nedostajuće vrednosti u `drive_unit`, `segment` | Imputacija konstantom `"unknown"` |

## Inženjering karakteristika (`src/feature_engineering.py`)

| Karakteristika | Opis | Svrha |
|---|---|---|
| `car_age` | trenutna godina − `year` | osnovni indikator starosti vozila |
| `mileage_per_year` | `mileage_km / car_age` | koliko je vozilo intenzivno korišćeno u odnosu na starost |
| `engine_volume_liters` | `volume_cm3 / 1000` | čitljivija skala zapremine motora |
| `is_newer_car` | 1 ako je `car_age <= 5` | jednostavan signal za "skoro nov" automobil |
| `is_high_mileage` | 1 ako je `mileage_km > 300000` | jednostavan signal za visoko istrošeno vozilo |
| `brand_model` | `make + "_" + model` | izračunato radi analize, **nije** korišćeno kao ulaz u model (previsoka kardinalnost bez dodatne informacije uz `make`/`model` koji su već zasebno uključeni) |

## Model

`ColumnTransformer` (`src/data_preprocessing.py`) kombinuje:
- numeričke karakteristike → `SimpleImputer` (medijana) + `StandardScaler`;
- kategorijske karakteristike → `SimpleImputer` (konstanta `"unknown"`) + `OneHotEncoder`
  (retke kategorije grupisane preko `min_frequency`, jer `model` kolona ima 1034 jedinstvene
  vrednosti).

Upoređena su četiri regresiona modela (80/20 podela, `random_state=42`):

| Model | MAE ($) | RMSE ($) | R² |
|---|---|---|---|
| Linear Regression | 2228 | 4417 | 0.69 |
| Decision Tree (depth 12) | 1387 | 3011 | 0.86 |
| **Random Forest** | **1181** | **2591** | **0.89** |
| Gradient Boosting | 1473 | 2797 | 0.88 |

*(tačne vrednosti i grafici u [`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb) i
u izlazu `src/model_comparison.py`)*

**Izabran je Random Forest** — najniži MAE (u proseku greši za ~1181$) i najviši R² (0.89).
MAE je fokus metrika jer je direktno tumačljiva u dolarima: greška od 1181$ je relativno mala
za skuplja vozila (15000$+), ali značajnija za jeftinije automobile (2000-3000$).

`RandomForestRegressor` je namerno ograničen (`max_depth=14`, `min_samples_leaf=3`,
`n_estimators=150`) umesto podrazumevanih neograničenih stabala. Neogranicena verzija je
davala neznatno bolji MAE (~1060$), ali je sačuvani model bio skoro 1GB (stabla bez
ogranicenja dubine na retkim one-hot karakteristikama rastu ogromno) - nepraktično za
verzionisanje i deljenje. Ograničena verzija je ~45MB uz svega ~11% veći MAE, sto je znatno
bolji kompromis za produkciju.

## Pokretanje

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Svi skriptovi se pokreću iz korena projekta.

### Treniranje baznog modela

```bash
python3 src/model_training.py
```

Čisti podatke, dodaje karakteristike, trenira Random Forest i čuva ga u
`models/car_price_model.joblib`.

### Poređenje modela i biranje finalnog

```bash
python3 src/model_comparison.py
```

Trenira i poredi Linear Regression, Decision Tree, Random Forest i Gradient Boosting nad
istim train/test skupom, ispisuje metrike za svaki, bira najbolji po MAE i **prepisuje**
`models/car_price_model.joblib` finalnim modelom istreniranim nad celim skupom podataka.

### Evaluacija sačuvanog modela

```bash
python3 src/model_evaluation.py
```

Učitava sačuvan model, računa MAE/MSE/RMSE/R² na test skupu i prikazuje tabelu primera
(stvarna cena, predviđena cena, greška).

### Sveske

- `notebooks/01_eda.ipynb` — istraživanje podataka pre čišćenja.
- `notebooks/02_modeling.ipynb` — kompletan tok: čišćenje, feature engineering,
  pretprocesiranje, treniranje/poređenje modela, vizualizacije, čuvanje finalnog modela i
  ručna provera na primeru automobila iz postavke zadatka.

## Šta bih dalje uradio

- cross-validaciju umesto jedne podele train/test radi pouzdanije procene;
- podešavanje hiperparametara (`GridSearchCV`/`RandomizedSearchCV`) za najbolji model;
- target/frequency encoding za `model` kolonu umesto grupisanja retkih kategorija;
- dodatne karakteristike (npr. interakcija segmenta i goriva).
