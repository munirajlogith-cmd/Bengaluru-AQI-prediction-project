# Bengaluru Air Quality Index (AQI) Prediction & Explainable ML

An end-to-end machine learning, explainability (SHAP), and interactive web prediction project for forecasting **Air Quality Index (AQI)** levels and next-hour air quality deterioration across **Bengaluru, Karnataka**.

---

## 📌 Problem Statement

Urban air pollution in Bengaluru—driven by vehicular emissions, construction dust, and industrial zones like Peenya—pushes ambient AQI into unhealthy categories. Traditional monitoring dashboards report historical readings without explaining **which pollutants drive the score** or **whether air quality is likely to worsen in the next hour**.

This project addresses three goals:
1. **Predict AQI** accurately from pollutant and meteorological sensor readings.
2. **Explain predictions** using feature importance and SHAP values aligned with CPCB standards.
3. **Forecast next-hour AQI rise** and expose an accessible, zero-backend browser tool (`Bengaluru_AQI_App.html`) for instant health advisories.

---

## 📊 Dataset & Features

- **Source:** Continuous ambient air quality monitoring records from **CPCB / KSPCB** (`Whole_Bengaluru_AQI_Dataset.csv`, 2024–2025).
- **Scale:** **427,440 observations** across **7 Bengaluru monitoring zones**:
  - Hebbal · Peenya · Central Silk Board · Jayanagar 5th Block · BTM Layout · Bapuji Nagar · City Railway Station
- **Input Predictors (9):**
  - **Pollutants:** `PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`
  - **Meteorology:** `TEMP` (°C), `RH` (Relative Humidity %), `WIND_SPEED` (m/s)
- **Temporal Features Engineered for EDA:** `hour`, `day`, `month`, `dayofweek`
- **Preprocessing:** Median imputation for missing numerical sensor readings, removal of rows missing target `AQI`, and an **80:20 train-test split** (`random_state=42`).

---

## 🤖 Modeling & Architecture

Implemented in [`FINAL_AQI_PROJECT.py`](FINAL_AQI_PROJECT.py):

1. **Regression Benchmarking (4 Models):**
   - `LinearRegression` (baseline)
   - `RandomForestRegressor` (`n_estimators=100`, `max_depth=12`)
   - `GradientBoostingRegressor` (`n_estimators=100`, `learning_rate=0.1`, `max_depth=5`)
   - `XGBRegressor` (`n_estimators=150`, `learning_rate=0.08`, `max_depth=6`)
   - Evaluated via **RMSE**, **MAE**, and **R² Score**.
2. **Next-Hour AQI Rise Classifier:**
   - Time-ordered target (`AQI_next_hr > AQI`) trained with a class-balanced `LogisticRegression(max_iter=1000, class_weight="balanced")` to flag worsening air quality.
3. **Explainability:**
   - Tree-based feature importance and `shap.TreeExplainer` beeswarm & bar summaries on 500 test samples.
4. **Interactive Web Predictor (`Bengaluru_AQI_App.html`):**
   - Generates a standalone HTML5/CSS3/JavaScript app with live sliders for all 9 sensor inputs, CPCB sub-index calculation, health advisory categories (*Good* to *Severe*), and embedded Logistic Regression weights for next-hour trend alerts.

---

## 📈 Key Results & Visualizations

### 1. Exploratory Data Analysis & Correlations
Diurnal rush-hour peaks, seasonal variation, station-level averages, and pollutant-weather correlations:

![Exploratory Data Analysis](step6_eda_graphs.png)

![Correlation Heatmap](step7_correlation_heatmap.png)

### 2. Model Performance Comparison
Non-linear ensemble models outperform Linear Regression substantially. In the benchmark plots below, **Random Forest** achieved the lowest RMSE and MAE and highest R² among the four models:

![Model Performance Comparison](step8_model_comparison.png)

### 3. Feature Importance & PM2.5 Trend
In the Random Forest model, particulate matter dominates AQI prediction—**`PM10` (74.06%)** and **`PM2.5` (25.89%)** account for **99.95%** of relative importance, consistent with CPCB's maximum sub-index formulation:

![Feature Importance](step9_feature_importance.png)

![PM2.5 vs AQI Scatter and Trend](step10_pm25_scatter_trend.png)

### 4. SHAP Explainability
SHAP values confirm that elevated `PM2.5` and `PM10` push AQI higher, while higher `WIND_SPEED` disperses pollutants and pulls AQI down:

![SHAP Beeswarm Plot](step11_shap_beeswarm.png)

![SHAP Mean Impact Bar](step11_shap_bar.png)

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/munirajlogith-cmd/Bengaluru-AQI-prediction-project.git
cd Bengaluru-AQI-prediction-project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full ML & visualization pipeline
```bash
python FINAL_AQI_PROJECT.py
```
This will load `Whole_Bengaluru_AQI_Dataset.csv`, train and compare all regression models and the next-hour classifier, regenerate the PNG charts, and output `Bengaluru_AQI_App.html`.

### 4. Launch the interactive predictor
Open `Bengaluru_AQI_App.html` directly in any web browser (Chrome, Edge, Firefox) and adjust the pollutant/weather sliders to preview live AQI predictions, CPCB health advisories, and next-hour worsening probabilities.

---

## 📁 Repository Contents

| File | Description |
| :--- | :--- |
| `FINAL_AQI_PROJECT.py` | End-to-end training, evaluation, SHAP explainability, and HTML generator script |
| `Whole_Bengaluru_AQI_Dataset.csv` | Bengaluru 7-station air quality & weather dataset (427,440 rows) |
| `Bengaluru_AQI_App.html` | Interactive client-side AQI & next-hour hazard web app |
| `AQI_Mini_Project_Report.docx` | Academic mini-project report (Alliance University, M.Sc. Data Science) |
| `step6_*.png` – `step11_*.png` | Generated EDA, correlation, benchmark, feature importance, and SHAP plots |
| `requirements.txt` | Python package dependencies |
