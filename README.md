# HomeValue — House Price Prediction

An end-to-end machine learning project that estimates California neighbourhood median house values from census-derived features. It includes data validation, exploratory data analysis, model training, evaluation, a Streamlit web app, automated tests and continuous integration.

**Built with:** Python · Pandas · NumPy · Scikit-learn · Joblib · Matplotlib · Seaborn · Streamlit · Pytest

**Dataset:** California Housing, provided by scikit-learn. It downloads automatically on first use. No paid dataset, API key or subscription is required.

## Project features

- Loads and validates the California Housing dataset.
- Explores feature distributions, descriptive statistics and correlations.
- Trains a reproducible Linear Regression model with median imputation.
- Evaluates with MAE, MSE, RMSE and R² on a held-out test set.
- Saves the trained model and metrics using Joblib and JSON.
- Provides a polished, glass-style Streamlit dashboard with responsive layout and subtle motion.
- Includes dedicated Overview, Price Estimator, Explore Dataset, Model Insights and About sections.
- Offers eight interactive feature sliders, prediction summaries and CSV downloads.
- Supports dataset filtering, feature distributions, correlation analysis and a geographic map view.
- Allows CSV downloads of filtered records and individual predictions.
- Runs unit tests, real-dataset training, EDA generation and an app smoke test in GitHub Actions.
- Publishes generated model, metrics and EDA plots as workflow artifacts.

## Repository structure

```text
House-Price-Prediction/
├── .github/workflows/ci.yml   # Tests, training, app smoke test and artifacts
├── artifacts/                 # Generated outputs (not committed)
├── src/
│   ├── data.py                # Dataset loading and validation
│   ├── model.py               # Pipeline, training, metrics and persistence
│   └── paths.py               # Shared project paths
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── app.py                     # Streamlit application
├── eda.py                     # Exploratory data analysis
├── train.py                   # Model training entry point
├── requirements.txt
└── requirements-dev.txt
```

## Run locally

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/lingesh-130208/House-Price-Prediction.git
cd House-Price-Prediction
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies and train:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
```

Launch the application:

```bash
streamlit run app.py
```

The first run downloads the dataset using scikit-learn. Training creates:

- `artifacts/model.joblib` — fitted preprocessing and regression pipeline.
- `artifacts/metrics.json` — holdout evaluation metrics.

## Exploratory data analysis

```bash
python eda.py
```

This prints dataset information, missing-value counts, summary statistics and target correlations. It saves plots to `artifacts/eda/`.

## Run tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Continuous integration

GitHub Actions runs on every push to `main`, pull requests targeting `main`, and manual dispatch. The workflow:

1. Compiles the Python source.
2. Runs the automated unit tests.
3. Downloads and trains on the real California Housing dataset.
4. Generates EDA charts.
5. Smoke-tests the Streamlit app.
6. Uploads the model, metrics and plots as a downloadable workflow artifact (retained for 14 days).

See the [Actions tab](https://github.com/lingesh-130208/House-Price-Prediction/actions). A green workflow means these automated checks completed successfully; it does not mean a public web deployment has been created.

## Free deployment — Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub.
2. Choose **Create app** and select this repository.
3. Select branch `main` and main file `app.py`.
4. Deploy. The platform installs dependencies from `requirements.txt`.

The app uses no paid API or external secret. Its first startup downloads the public dataset. Streamlit's free-tier availability and limits are controlled by Streamlit and may change. A public app URL should only be added here after deployment is completed and tested.

## Model and evaluation notes

The baseline is a scikit-learn Pipeline containing median imputation followed by Linear Regression. A fixed random seed is used for the train/test split. The model is evaluated on held-out data; training-set scores are not presented as test performance.

The target is measured in **hundreds of thousands of US dollars**. The app converts predictions and error metrics to USD for display.

### Verified baseline result

The real-data GitHub Actions run on 26 December 2026 trained on all 20,640 California Housing rows and evaluated on a held-out 20% test split (4,128 rows). The measured baseline was:

| Metric | Held-out result |
|---|---:|
| Mean Absolute Error (MAE) | ≈ $53,320 |
| Root Mean Squared Error (RMSE) | ≈ $74,560 |
| R² | 0.5758 |

These are the measured results of the Linear Regression baseline, not a guarantee of accuracy for an individual property. The [latest successful validation run](https://github.com/lingesh-130208/House-Price-Prediction/actions/runs/51919807426) also generated the downloadable model, metrics JSON and EDA plots.

The dataset represents historical California neighbourhood-level census statistics. It is not a dataset of current individual property listings. The model is an educational baseline, not a professional appraisal or a basis for a financial decision.

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for the model card and [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) for the complete project report.

## Internship / portfolio links

- **GitHub repository:** https://github.com/lingesh-130208/House-Price-Prediction
- **Live app:** https://amazon-review-sentiment-analysis-gkzmcf7zsxtavkgu7c7saa.streamlit.app/ (deployment URL supplied by the project owner; confirm the Streamlit app is connected to this repository).
- **LinkedIn post:** add the post URL after publishing.

## License

MIT — see [LICENSE](LICENSE).
