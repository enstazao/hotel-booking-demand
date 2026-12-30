# Hotel booking demand

## Introduction

This project uses the [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) dataset from Kaggle. It contains booking records for city and resort hotels, including customer details, stay information, booking history, and reservation outcomes. In this project, we use it to analyze booking behavior and predict the reservation status (`Check-Out`, `Canceled`, `No-Show`).

## Environment

The conda environment is named `ml2_project_env`. Run this from the project folder.

```bash
conda create -n ml2_project_env python=3.11 pip -y
conda activate ml2_project_env
python -m pip install -r requirements.txt
jupyter lab
```

Alternative with uv:

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
uv run jupyter lab
```

## EDA and cleaned data

### Notebook

`hotel_booking_eda_preprocessing.ipynb` explores the bookings with plots, compares the main features with the reservation status, selects the features, and saves the cleaned data.

### Cleaned data

`cleaned_hotel_bookings.csv` has 119,210 bookings, 22 features (14 numerical and 8 categorical), and the target `reservation_status`.

- Bookings with no guests are removed. Identical rows are kept, because each row is a real booking.
- Columns that reveal the outcome, overlap with others, or add little are removed.
- `country` is removed because it is often only known correctly at check-in.
- `company` is replaced by `has_company`. `agent` is kept as a category.
- Missing values are filled, and the daily rate (`adr`) is capped at 500.

### Loader

`clean_hotel_data_loader.py` reads the cleaned data, splits it into 70% train, 15% validation, and 15% test, then encodes and scales the features. Identical bookings always go to the same split. Agents with fewer than 50 training bookings are grouped as `Other`.

```python
from clean_hotel_data_loader import load_hotel_data

data = load_hotel_data()
train_loader = data["train_loader"]
val_loader = data["val_loader"]
test_loader = data["test_loader"]
n_features = data["n_features"]  # 164
```

For cross-validation, `cross_validation_folds` returns the same 5 folds for every method. The test bookings are left out. Fit the encoding and scaling again in each fold.
