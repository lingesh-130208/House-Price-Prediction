# Project Report — HomeValue House Price Prediction

## 1. Abstract

HomeValue is a machine-learning application that estimates median house values from neighbourhood-level features in the California Housing dataset. The project demonstrates an end-to-end supervised regression workflow: data acquisition, validation, exploratory data analysis, preprocessing, model training, evaluation, persistence and an interactive web interface.

## 2. Problem statement

House values are influenced by multiple factors. This project demonstrates how numerical neighbourhood attributes can be used to estimate a median value. The output is an educational estimate based on historical California census-derived data, not a current quote for an individual property.

## 3. Objectives

- Load and validate a public housing dataset.
- Explore feature distributions and relationships.
- Build a reproducible regression pipeline.
- Evaluate the model on unseen holdout data.
- Provide an accessible interface for interactive predictions.
- Automate tests and model validation with GitHub Actions.

## 4. Dataset

The project uses the California Housing dataset distributed through scikit-learn. It contains 20,640 observations and eight numerical input features:

1. Median income.
2. Median house age.
3. Average rooms per household.
4. Average bedrooms per household.
5. Neighbourhood population.
6. Average household occupancy.
7. Latitude.
8. Longitude.

The target, `MedHouseVal`, is measured in hundreds of thousands of US dollars. The dataset is downloaded automatically on first use and requires no paid API or subscription.

## 5. Technology stack

- **Language:** Python
- **Data processing:** Pandas and NumPy
- **Machine learning:** Scikit-learn
- **Model persistence:** Joblib
- **Visualisation:** Matplotlib and Seaborn
- **User interface:** Streamlit
- **Testing and automation:** Pytest and GitHub Actions

## 6. Methodology

1. Fetch the California Housing dataset.
2. Select the eight input features and target column.
3. Convert columns to numeric values and handle invalid target rows.
4. Split the data into training and testing subsets using a fixed random seed.
5. Fit a pipeline that imputes missing feature values with the training median and trains Linear Regression.
6. Generate predictions for the held-out test subset.
7. Calculate MAE, MSE, RMSE and R².
8. Save the fitted pipeline and evaluation metrics.
9. Load the model in the Streamlit app and generate estimates from user inputs.

## 7. Model evaluation

The verified GitHub Actions training run on 26 December 2026 used 20,640 dataset rows, with 16,512 training rows and 4,128 test rows.

| Metric | Measured result |
|---|---:|
| Mean Absolute Error (MAE) | ≈ $53,320 |
| Mean Squared Error (MSE) | 0.5559 in squared target units |
| Root Mean Squared Error (RMSE) | ≈ $74,560 |
| R² score | 0.5758 |

These values are from a held-out test split, not training data. They describe the baseline's performance on this dataset and should not be interpreted as an accuracy guarantee for an individual home.

## 8. Application features

- Responsive glass-style dashboard with Overview, Price Estimator, Explore Dataset, Model Insights and About sections.
- Interactive sliders for all eight model features, with dataset-aware input guidance.
- Prediction result displayed in US dollars with CSV export.
- Filterable dataset explorer with income, house-age and target-value filters.
- Feature distribution charts, feature-target scatter plot and geographic map view.
- Dataset and filtered-record CSV exports.
- Held-out model metrics, pipeline explanation and clear limitations notice.

## 9. Testing and quality checks

The GitHub Actions workflow compiles the Python source, runs the unit tests, trains on the real dataset, generates EDA plots, smoke-tests the Streamlit interface and exercises a prediction submission. It then uploads the fitted model, metrics JSON and EDA plots as a workflow artifact.

The latest verified GitHub Actions run (#19, 26 December 2026) completed all ten unit tests successfully, trained on the real dataset, generated EDA outputs, launched the Streamlit app, submitted a prediction through the app test, confirmed the prediction CSV download control, and uploaded the model, metrics and EDA plots.

## 10. Running the project

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Generate EDA:

```bash
python eda.py
```

Run tests:

```bash
python -m pytest -q
```

Start the web app:

```bash
streamlit run app.py
```

## 11. Limitations

- The dataset is historical and geographically limited to California.
- The records describe neighbourhood-level census statistics, not individual property details.
- Linear Regression is a baseline and may not capture nonlinear market relationships.
- The source target has an upper cap, so high-end predictions require caution.
- The model has not undergone formal fairness, external-validity or professional appraisal audits.

## 12. Future enhancements

- Compare Linear Regression with Random Forest and Gradient Boosting baselines.
- Add cross-validation and residual diagnostics.
- Add model explainability and feature importance analysis.
- Validate on a newer, geographically broader dataset.
- Add input-range guidance and clearer uncertainty communication.

## 13. Repository

Source code, automated tests and deployment instructions:

https://github.com/lingesh-130208/House-Price-Prediction
