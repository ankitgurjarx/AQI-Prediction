# Delhi AQI Prediction

A machine-learning project that uses a Random Forest Regressor to estimate the next day's Delhi Air Quality Index (AQI) from current pollutant readings, current AQI, three previous AQI values, and a three-day rolling mean.

## Live app

The app entry point is `app.py`. It is designed for Streamlit Community Cloud.

## Features

- Next-day AQI prediction using the saved `aqi_model.pkl` model
- Input fields for PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, current AQI, and three previous AQI values
- Downloadable prediction CSV
- Historical project visualizations in `outputs/`
- Original data preparation and training scripts (`Main_Code.py`, `Train.py`)

## Run locally in VS Code

Use Python 3.11 or another Python version supported by the pinned dependencies. Open this folder in VS Code and run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publish on GitHub

1. Create a new repository named `AQI-Prediction` on GitHub.
2. Choose **Public** if you want anyone to view the repository.
3. Do not initialize it with another README if you are pushing this existing folder.
4. In the VS Code terminal, from this project folder, run:

```bash
git init
git add .
git commit -m "Publish Delhi AQI prediction project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/AQI-Prediction.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username. If Git says a remote named `origin` already exists, use `git remote set-url origin https://github.com/YOUR_USERNAME/AQI-Prediction.git` instead of the `git remote add` command.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ using your GitHub account.
2. Select **Create app** and choose the `AQI-Prediction` repository.
3. Set branch to `main` and main file path to `app.py`.
4. In advanced settings, select a Python version supported by the pinned dependencies (Python 3.11 is a suitable starting choice).
5. Click **Deploy**. Streamlit will build the environment from `requirements.txt` and provide a public app URL.

## Rebuilding the model

The included `aqi_model.pkl` is the trained model used by the web app. To rebuild it from the supplied data, run the scripts in this order from the project directory:

```bash
python Main_Code.py
python Train.py
```

`Train.py` also asks for manual readings in the terminal after it trains and saves the model. This interactive section is for local terminal use; it is not part of the Streamlit web app.

## Important notes

- The model expects the same feature order and data conventions used during training. The app reads the feature list saved inside `aqi_model.pkl`.
- Prefilled values are taken from the latest row of the included historical `delhi_clean.csv` dataset for convenience. Replace them with current readings from a consistent monitoring source before making a prediction.
- AQI output is an estimate for learning and demonstration, not an official forecast or health advice.
- Check the dataset's license and source terms before making the CSV files public. Remove any credentials or private information before pushing to GitHub.
- The pickle model should only be loaded from a source you trust. Keep the scikit-learn version aligned with the version used to create the model.
