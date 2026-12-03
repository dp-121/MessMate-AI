# MessMate AI

**Smart Canteen Food Demand Forecasting System**

MessMate AI is a local machine-learning application that estimates weekly meal demand for a meal at a food-service fulfilment centre. It combines a Jupyter ML workflow, a persisted scikit-learn pipeline, a Flask API and a React interface.

> **Dataset scope:** The Genpact Food Demand Forecasting data represents food-service fulfilment centres. It is not data from a university canteen. The application does not claim to model university attendance, holidays, weather, student behaviour or campus events.

## Problem definition

The regression target is `num_orders`. One prediction represents one meal at one fulfilment centre during one week. The `id` column is a row identifier and is excluded from model features.

The application returns the fitted model's numerical demand estimate. It does not return a probability or confidence score. Results are estimates, not stock, purchasing or ordering instructions.

## Dataset

The local `dataset/` directory contains:

| File | Verified shape | Purpose |
|---|---:|---|
| `train.csv` | 456,548 × 9 | Labeled weekly meal/centre observations |
| `test.csv` | 32,573 × 8 | Competition prediction inputs; no `num_orders` labels |
| `meal_info.csv` | 51 × 3 | Meal category and cuisine lookup |
| `fulfilment_center_info.csv` | 77 × 5 | Centre location/type/operating-area lookup |

Training columns are `id`, `week`, `center_id`, `meal_id`, `checkout_price`, `base_price`, `emailer_for_promotion`, `homepage_featured` and `num_orders`. The test file has the same feature columns but no target. Metadata is joined using `meal_id` and `center_id`.

The files were identified for this project as the Genpact Food Demand Forecasting competition dataset. The original competition reference and two public GitHub references supplied for the project are:

- [Analytics Vidhya Genpact Machine Learning Hackathon](https://www.analyticsvidhya.com/datahack/contest/genpact-machine-learning-hackathon-1/)
- [devarti19/Food-Demand-Forecasting](https://github.com/devarti19/Food-Demand-Forecasting)
- [koushiksoppa/food-delivery-demand-forecasting](https://github.com/koushiksoppa/food-delivery-demand-forecasting)

The competition page is the original competition reference; the GitHub links are third-party references/mirrors and are not represented as the original publisher. Local file provenance, licence and redistribution permissions have not been independently established. Confirm applicable terms before redistributing the CSVs or publishing them in a repository.

Verified checks found no missing values, exact duplicate rows, duplicate IDs, duplicate centre-meal-week records, duplicate metadata keys or unmatched training/test metadata keys. Cleaning retained all 456,548 training rows. `num_orders` ranged from 13 to 24,299; the high-demand tail was not automatically removed.

### Limitations

- The data does not represent a specific university or campus.
- No attendance, holiday, weather, event, inventory, stock-out, staffing or ingredient data is provided.
- `test.csv` has no target labels; it cannot be used for supervised evaluation.
- The source and redistribution rights of the local copies remain to be confirmed.
- Demand contains a long high-value tail; large peaks can be underpredicted.
- Predictions for weeks later than the model's training period are extrapolations.

## Technology and architecture

- Python 3.12.10, pandas, NumPy, SciPy, scikit-learn, Joblib, SHAP and Jupyter
- Flask and Flask-CORS backend
- React 19 and Vite 7 frontend
- The API loads the saved model once at process startup; it does not retrain.
- The React interface obtains valid centre/meal choices from the API, collects operational inputs, and displays the actual `/predict` response.

```text
CSV data -> Jupyter Notebook -> fitted preprocessing + Extra Trees pipeline
          -> models/model_pipeline.joblib -> Flask API -> React UI
```

The API also exposes `GET /options` to return dataset-backed selector values and input ranges for the interface.

## ML workflow and results

The notebook contains the professor-required 33 sections in order. It loads and inspects the data, joins both metadata files, performs EDA, engineers price features, compares models, tunes selected models, analyses errors and exports the fitted pipeline.

Engineered fields:

- `price_discount_pct = clip((base_price - checkout_price) / base_price, -1, 1)`
- `price_ratio = clip(checkout_price / base_price, 0, 2)`

Preprocessing is inside a scikit-learn `ColumnTransformer`: `StandardScaler` for numeric inputs and `OneHotEncoder(handle_unknown="ignore")` for categorical inputs. `id` and `num_orders` are excluded from `X`.

### Chronological evaluation

| Partition | Weeks | Rows | Use |
|---|---:|---:|---|
| Training | 1–116 | 361,348 | Fit preprocessing and candidate models |
| Validation | 117–130 | 45,895 | Compare/select candidates |
| Untouched internal test | 131–145 | 49,305 | Final holdout evaluation |
| Competition test | 146–155 | 32,573 | Unlabeled future prediction inputs only |

The split is by complete chronological weeks; random row splitting would mix time periods. The competition test set is not used for model selection or evaluation. The selected model was fitted on weeks 1–116, so weeks 117 onward are outside its training-week range. The UI warns when an entered week exceeds 116.

### Executed validation results

Metrics below are from the notebook's validation period (weeks 117–130).

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Extra Trees | 86.6368 | 32,489.3916 | 180.2481 | 0.7756 |
| Random Forest | 91.8169 | 36,329.5920 | 190.6032 | 0.7491 |
| Decision Tree | 102.1641 | 45,679.0442 | 213.7266 | 0.6845 |
| Gradient Boosting | 130.7934 | 52,526.6306 | 229.1869 | 0.6373 |
| Ridge Regression | 151.8233 | 67,430.5757 | 259.6740 | 0.5343 |
| Linear Regression | 151.8251 | 67,432.1679 | 259.6770 | 0.5343 |
| Dummy median baseline | 197.1433 | 159,113.4679 | 398.8903 | -0.0988 |
| AdaBoost | 463.9152 | 345,549.6910 | 587.8347 | -1.3863 |

The selected Extra Trees model achieved **MAE 89.7306, MSE 35,209.7939, RMSE 187.6427 and R² 0.7129** on the untouched internal test period (weeks 131–145).

Ensemble implementations include Random Forest, AdaBoost, Gradient Boosting and VotingRegressor. Extra Trees was the best validation candidate. On validation, the VotingRegressor had MAE 109.3510, MSE 44,776.4472, RMSE 211.6045 and R² 0.6908.

The notebook includes target/feature distributions, a price-demand relationship plot, numeric correlation heatmap, outlier analysis, weekly demand visualization, model comparison, feature-importance and permutation-importance analyses, residual/error analysis and actual-versus-predicted analysis.

### Cross-validation and explainability

- Four expanding, week-grouped folds within training weeks 1–116 report fold-level and mean/sample-standard-deviation MAE, MSE, RMSE and R² for all seven individual algorithms and VotingRegressor. Extra Trees CV RMSE was **198.309 ± 17.634** and CV MAE was **93.995 ± 3.190**; its fold RMSEs were 219.024, 203.698, 193.442 and 177.071.
- Validation residual correlation and pairwise prediction disagreement are reported for individual models and the VotingRegressor members. The member residual correlations ranged from 0.659 to 0.804; their mean absolute prediction disagreements ranged from 89.048 to 122.390 orders.
- The selected Extra Trees model’s top impurity-importance inputs were `meal_id` (0.205339), `category` (0.183442) and `homepage_featured` (0.112282). The notebook also includes validation permutation importance.
- TreeExplainer SHAP values were computed for 250 validation rows. The leading aggregated input-field attributions were category (71.6434), cuisine (64.7599) and `meal_id` (53.0153). These are model explanations, not causal effects.
- A three-point chronological learning curve uses training weeks 1–20, 1–40 and 1–60 against a fixed fold at weeks 61–75. It is a single-fold diagnostic, not a multi-fold performance estimate.

### Remaining evidence limitations

- Local dataset provenance and licence/redistribution terms remain unconfirmed.
- SHAP uses a 250-row validation sample; LIME was not used, and attribution/importance is not causal.
- The learning curve uses one chronological holdout fold and does not establish a general learning trend.
- A formal multi-criteria decision rubric was not recorded; the final selection is chiefly supported by validation metrics and chronological CV evidence.

## Saved model

`models/model_pipeline.joblib` is the complete fitted scikit-learn `Pipeline`:

- `ColumnTransformer` preprocessing: scaling and one-hot encoding
- `ExtraTreesRegressor`: 35 trees, `max_depth=16`, `min_samples_leaf=10`, `random_state=42`

The notebook saves and reloads the artifact and verifies prediction. The API requires the artifact and the source metadata CSVs. Do not load an untrusted `.joblib` file. For reproducible deserialization, use the versions in `requirements.txt`; serialized scikit-learn objects should not be assumed compatible across arbitrary library versions.

## Backend API

Start the backend from the `backend` directory. The model path is resolved relative to the project; no absolute path is configured in the source.

### `GET /health`

Returns whether the API process loaded its model.

```json
{"status":"ok","model_loaded":true}
```

### `GET /options`

Returns dataset-backed centre/meal selector options, expected feature names and accepted input ranges. This supports the frontend; it does not make predictions.

### `POST /predict`

Send a JSON object with the 15 feature names expected by the saved pipeline. Centre and meal metadata must match the selected IDs, and both derived price fields must match the notebook formulas. Missing, extra, malformed, invalid and out-of-range values receive structured JSON errors.

Example PowerShell request:

```powershell
$body = @{
    week = 146
    center_id = 55
    meal_id = 1885
    checkout_price = 158.11
    base_price = 159.11
    emailer_for_promotion = 0
    homepage_featured = 0
    category = "Beverages"
    cuisine = "Thai"
    city_code = 647
    region_code = 56
    center_type = "TYPE_C"
    op_area = 2.0
    price_discount_pct = 0.006284960090503425
    price_ratio = 0.9937150399094966
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:5000/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

For these inputs, the tested API response returned `num_orders` **188.79191899858043**. Predictions are numeric regression outputs; no confidence percentage is returned.

CORS is restricted to the local Vite origins `http://localhost:5173` and `http://127.0.0.1:5173`.

## Frontend

The responsive interface provides:

- Food-demand forecasting overview and model context.
- Centre and meal dropdowns backed by dataset metadata.
- Week, prices and promotion inputs.
- Automatically derived price features.
- Client/server validation, loading and error states.
- The actual prediction returned by Flask.
- A warning for forecast weeks beyond the model-fitting period.

Displayed holdout performance is from the executed notebook. No fake live charts, confidence scores, order workflow or inventory functions are included.

## Installation and Windows startup

Tested with Python 3.12.10, Node.js 22.17.0 and npm 11.6.0.

### 1. Create the Python environment

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell activation is restricted, invoke the environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Start the Flask backend

In a new PowerShell terminal, from the project root:

```powershell
Set-Location "C:\Users\Asus\OneDrive\Desktop\Cooking\ML-Final"
.\.venv\Scripts\python.exe .\backend\app.py
```

The backend listens at `http://127.0.0.1:5000`. The Flask development server is for local development, not production hosting.

### 3. Start the React frontend

In another PowerShell terminal:

```powershell
Set-Location "C:\Users\Asus\OneDrive\Desktop\Cooking\ML-Final\frontend"
npm ci
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
npm run dev
```

The interface opens at `http://127.0.0.1:5173`. The `.env.example` sets `VITE_API_BASE_URL=http://127.0.0.1:5000`; adjust it in `.env` if the API runs at another local URL.

For a frontend production build:

```powershell
npm run build
```

## Export the final report

The report source is `docs/FINAL_PROJECT_REPORT.md`. From the project root, after installing Pandoc:

```powershell
pandoc .\docs\FINAL_PROJECT_REPORT.md --from=gfm --toc -o .\docs\FINAL_PROJECT_REPORT.docx
pandoc .\docs\FINAL_PROJECT_REPORT.md --from=gfm --toc --pdf-engine=xelatex -o .\docs\FINAL_PROJECT_REPORT.pdf
```

The PDF command also requires XeLaTeX. Neither Pandoc nor XeLaTeX was available in the inspected environment, so DOCX/PDF files have not been generated. The report headings are already numbered; do not add Pandoc's `--number-sections` option.

## Project structure

```text
ML-Final/
├── backend/
│   ├── app.py
│   └── routes/
│       └── prediction.py
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   ├── meal_info.csv
│   └── fulfilment_center_info.csv
├── docs/
│   ├── CA4_REQUIREMENTS.md
│   └── FINAL_PROJECT_REPORT.md
├── frontend/
│   ├── src/
│   ├── .env.example
│   ├── package.json
│   └── vite.config.js
├── models/
│   └── model_pipeline.joblib
├── notebooks/
│   └── final_ml_project.ipynb
└── requirements.txt
```

## Operational and project limitations

- No application has been deployed; the tested URLs are local development endpoints.
- The model is trained only through week 116. Predictions for later weeks extrapolate beyond its training-week range.
- The competition test data is unlabeled and was not evaluated.
- The model does not account for unprovided events, weather, attendance, inventory, stock-outs or production constraints.
- The Flask built-in server is not production-ready. Production use would require a production WSGI server, deployment configuration, monitoring and operational review.
- The dataset licence and local-copy provenance remain unresolved.
