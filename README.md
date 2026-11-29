# Hotel booking demand

## Introduction

This project uses the [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) dataset from Kaggle. It contains booking records for city and resort hotels, including customer details, stay information, booking history, and reservation outcomes. In this project, we use it to analyze booking behavior and predict the reservation status (`Check-Out`, `Canceled`, `No-Show`).

## Environment

The conda environment is named `ml2_project_env`. Run this from the project folder.

```bash
conda create -n ml2_project_env python=3.11 pip -y
conda activate ml2_project_env
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml2_project_env --display-name "ml2_project_env"
jupyter lab
```

Select the **ml2_project_env** kernel and open `hotel_booking.ipynb`.
# hotel-booking-demand
# hotel-booking-demand
