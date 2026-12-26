# Model Card — HomeValue House Price Prediction

## Model overview

- **Task:** Regression — estimate neighbourhood median house value.
- **Model:** Scikit-learn Linear Regression.
- **Preprocessing:** Median imputation inside a scikit-learn Pipeline.
- **Input features:** Median income, house age, average rooms, average bedrooms, population, average occupancy, latitude and longitude.
- **Target:** `MedHouseVal`, expressed in units of USD 100,000.
- **Random seed:** 42.
- **Evaluation:** Reproducible held-out test split; default test fraction 20%.

## Intended use

This project is intended for learning, demonstration and portfolio purposes. It demonstrates a complete supervised machine-learning workflow, from data loading to a user-facing prediction interface.

## Out-of-scope use

Do not use this model for:
- Mortgage approval, credit decisions or insurance decisions.
- Setting the asking price of a specific property.
- Legal, tax or investment decisions.
- Claims about the current market value of an individual home.

## Dataset and limitations

The California Housing dataset contains historical census-derived neighbourhood observations. It does not describe every individual property and does not provide current listing prices. The data is geographically and temporally limited; relationships learned from it may not generalize to other regions or current market conditions.

The target values have an upper cap in the source dataset. Predictions near that cap should be treated cautiously. Linear Regression is a simple baseline and may not capture nonlinear relationships or local market variation.

## Evaluation

Training writes `artifacts/metrics.json` with dataset size, train/test row counts, MAE, MSE, RMSE and R². The GitHub Actions workflow trains against the real dataset and uploads the metrics with the fitted model and EDA plots. Check the latest successful run in the [Actions tab](https://github.com/lingesh-130208/House-Price-Prediction/actions) for current measured values.

## Fairness, privacy and safety

The model uses geographic and neighbourhood-level variables. Geographic features can act as proxies for socioeconomic differences. This educational prototype has not undergone a formal fairness audit, external validation or professional appraisal review. It should not be used to make decisions about people or access to housing.

No user-entered prediction data is intentionally sent to a third-party prediction API by this application. Deployment providers may apply their own hosting and logging policies; review those policies before entering sensitive information.

## Maintenance

Retrain and re-evaluate the model when changing the dataset, feature definitions or preprocessing. Recheck data provenance, test performance, geographic coverage and potential bias before any broader use.
