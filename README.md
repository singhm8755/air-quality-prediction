# Air Quality Index Prediction

A Flask web app that predicts an **Air Quality Index (AQI)** value from pollutant and weather readings, then shows the corresponding health category and advice.

## What the app does

1. You enter readings for CO, NOx, NO2, benzene (C6H6), non-methane hydrocarbons, five metal-oxide sensor responses (PT08_S1–S5), temperature, relative humidity, absolute humidity, and the hour/day/month.
2. The inputs are scaled with a saved scaler and passed to a trained regression model.
3. The app returns the predicted AQI value, its category (Good → Hazardous), a description and a health recommendation.

## What's in this repository

```
air-quality-prediction/
├── app.py                    # Flask app: form, /predict route, AQI categorisation
├── requirements.txt          # Pinned dependencies
├── models/
│   ├── airquality_model.pkl  # Trained model (joblib)
│   ├── scaler.pkl            # Feature scaler (joblib)
│   └── features.pkl          # Ordered feature list the model expects
├── templates/                # index.html (input form), result.html
└── static/                   # CSS/assets
```

The feature names (CO, PT08_S1, NMHC, C6H6, PT08_S2, NOx, PT08_S3, NO2, PT08_S4, PT08_S5, T, RH, AH, Hour, Day, Month) match the well-known UCI **Air Quality** dataset schema (hourly readings from a chemical multisensor device in an Italian city), which is the apparent source of the training data. The training notebook/code and the exact train/test split are **not currently in this repository** — adding them is the top item on the to-do list below.

## How to run

```bash
git clone https://github.com/singhm8755/air-quality-prediction.git
cd air-quality-prediction
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:5000`, fill in the readings and submit.

> Note: `app.py` currently runs Flask with `debug=True` for local development. Turn debug off before any public deployment.

## Evaluation — honest status

Earlier versions of my profile quoted a headline accuracy figure for this project. That figure is **not substantiated by anything in this repository** (no training code, split, or evaluation output is committed), and "accuracy" is the wrong headline metric for a regression target like AQI in the first place. It has been removed.

Proper evaluation still to be documented here:

- [ ] Commit the training notebook/code and data source/version
- [ ] State the train/test split (ideally time-based, since readings are hourly time series)
- [ ] Report RMSE and MAE on held-out data, plus a naive baseline (e.g. predicting the mean or previous hour)
- [ ] Compare at least two model types on the same split before claiming one is best

Until that is done, treat this repo as a working model-serving demo, not a benchmarked result.

## Tech stack

Python, Flask, scikit-learn, pandas, NumPy, joblib

## Author

**Manthan Singh Jantwal** — MSc Data Science, Coventry University
📧 manthanjantwaluk@gmail.com · 💼 [LinkedIn](https://www.linkedin.com/in/manthan-singh-jantwal-4372a6147/) · 🐙 [GitHub](https://github.com/singhm8755)
