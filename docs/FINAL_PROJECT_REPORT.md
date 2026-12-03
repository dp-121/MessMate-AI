# MessMate AI — Final Project Report

**CSE305 CA4 · Final technical report**  
**Project:** MessMate AI — Smart Canteen Food Demand Forecasting System  
**Report date:** 4 December 2026

> **Scope statement:** Despite the project title, the verified dataset describes food-service fulfilment centres, not a university or campus canteen. This report does not attribute university-specific data or outcomes to the project.

## 1. Project Title

**MessMate AI — Smart Canteen Food Demand Forecasting System**

The project is a regression application for estimating `num_orders` for one meal at one fulfilment centre during one week. The application comprises a Jupyter notebook, a persisted scikit-learn pipeline, a Flask API and a React user interface.

## 2. Abstract

MessMate AI applies supervised regression to the Genpact Food Demand Forecasting dataset. The prediction target is weekly meal demand (`num_orders`) at a fulfilment centre. The notebook combines meal and centre metadata, excludes the row identifier, engineers two price-ratio features, compares multiple regression algorithms and ensembles, and exports the selected preprocessing-and-model pipeline. A Flask API loads the artifact at startup and a React frontend submits validated input and displays the returned prediction.

The data is split chronologically: weeks 1–116 for fitting, 117–130 for validation, and 131–145 for an untouched internal test. Weeks 146–155 in the competition test file are unlabeled and are not used to calculate evaluation metrics. Extra Trees achieved validation MAE 86.6368 and RMSE 180.2481; on the internal test it achieved MAE 89.7306 and RMSE 187.6427. These results concern the competition’s food-service data, not a university canteen. Dataset provenance/licensing and several analysis-coverage gaps remain documented below.

## 3. Problem Statement

Food-service operators need demand estimates to plan meals and service capacity. This project formulates a regression task to predict `num_orders` for a meal-centre-week record using the week, meal and centre identifiers and metadata, price fields and promotion indicators.

The model’s output is a numerical estimate. It is not a causal estimate, guaranteed order quantity, inventory recommendation or forecast for a particular university.

## 4. Objectives

- Inspect and prepare the supplied competition data without fabricating records.
- Join meal and fulfilment-centre metadata using their documented keys.
- Exclude `id` from model features.
- Compare a baseline, individual regressors and ensemble methods with multiple regression metrics.
- Use chronological validation and keep an internal test period out of fitting and tuning.
- Persist the complete fitted preprocessing/model pipeline.
- Expose real inference through a validated local API and functional frontend.
- Explain the data scope, error behaviour, limitations and evidence gaps.

## 5. Domain and Real-World Context

The domain is food-service demand forecasting for fulfilment centres. Potential users include meal-planning and centre-operations staff who need a weekly demand estimate for a particular meal and centre.

The dataset is not university-specific. It contains no student counts, class schedules, campus events, holidays, weather, ingredient availability, stock-outs or kitchen-capacity fields. Therefore, the application cannot estimate those factors or make claims about a university population. Centre and meal fields describe the dataset’s records only.

## 6. Dataset Source and Description

The project identifies the local files as the Genpact Food Demand Forecasting competition dataset. The project references the Analytics Vidhya contest and two public GitHub repositories. The GitHub repositories are third-party references/mirrors, not asserted to be the original publisher.

| File | Rows | Columns | Role |
|---|---:|---:|---|
| `train.csv` | 456,548 | 9 | Labeled observations |
| `test.csv` | 32,573 | 8 | Unlabeled competition prediction inputs |
| `meal_info.csv` | 51 | 3 | Meal category/cuisine lookup |
| `fulfilment_center_info.csv` | 77 | 5 | Centre metadata lookup |

Training records contain `id`, `week`, `center_id`, `meal_id`, `checkout_price`, `base_price`, `emailer_for_promotion`, `homepage_featured` and `num_orders`. The test file has the same feature columns but omits `num_orders`. The metadata tables contain `meal_id, category, cuisine` and `center_id, city_code, region_code, center_type, op_area`.

The local files have not been independently traced to a particular download or mirror. Their schema is consistent with the documented competition dataset, but this alone does not establish provenance or redistribution rights. Licence and terms require confirmation before public redistribution.

## 7. Feature Description

| Feature | Kind in model | Description |
|---|---|---|
| `week` | Numeric | Dataset week index |
| `center_id` | Categorical | Fulfilment-centre identifier |
| `meal_id` | Categorical | Meal identifier |
| `checkout_price` | Numeric | Checkout price in dataset units |
| `base_price` | Numeric | Base price in dataset units |
| `emailer_for_promotion` | Categorical 0/1 | Email-promotion indicator |
| `homepage_featured` | Categorical 0/1 | Homepage-feature indicator |
| `category` | Categorical | Joined meal category |
| `cuisine` | Categorical | Joined cuisine |
| `city_code` | Categorical | Joined city code |
| `region_code` | Categorical | Joined region code |
| `center_type` | Categorical | Joined fulfilment-centre type |
| `op_area` | Numeric | Joined centre operating area |
| `price_discount_pct` | Numeric | Derived clipped price discount ratio |
| `price_ratio` | Numeric | Derived clipped checkout/base-price ratio |

`id` is excluded as an identifier. `num_orders` is the response variable and is not included in `X`.

## 8. Data Quality Analysis

The inspected training data has 456,548 rows and the test data has 32,573. No missing values were reported in either file. The notebook found no duplicate training rows, duplicate training IDs, duplicate centre-meal-week combinations, duplicate metadata keys or unmatched training meal/centre IDs. The dataset verification also confirmed that test IDs are unique and test metadata keys match the supplied lookup tables.

Training row count before cleaning was 456,548 and after cleaning remained 456,548. The target is integer-valued, with no negative or zero observations. Its observed range is 13–24,299; the verified mean was approximately 261.87 and the median was 136. The upper tail is substantial (the verified 99th percentile was 1,796). The maximum was not deleted automatically.

The full training week range is 1–145 and the competition test range is 146–155. No weeks are missing in the verified combined range. Price and other values should be interpreted in the dataset’s units; a currency is not asserted here.

## 9. EDA

The executed notebook contains:

- Target distribution, interpreted as right-skewed with a long high-demand tail.
- Checkout-price and week distributions.
- A sampled checkout-price versus `num_orders` plot; the notebook describes overlap and a non-linear relationship.
- A numeric correlation heatmap.
- Demand outlier analysis across weeks; the high-demand tail was retained.
- A weekly average-demand visualization showing temporal variation.
- A model-comparison plot.
- Feature and permutation-importance plots.
- Residual distribution, residual-versus-prediction, high-error cases and actual-versus-predicted plots.

The notebook supplies titles, axis labels and short interpretations. Figures are retained as notebook outputs rather than reproduced in this report; no separate chart images or screenshots were created for this document. Correlation and importance are not interpreted as causation.

## 10. Preprocessing

The training label is separated from `X`. The fitted `ColumnTransformer` applies `StandardScaler` to `week`, `checkout_price`, `base_price`, `op_area`, `price_discount_pct` and `price_ratio`. It applies `OneHotEncoder(handle_unknown="ignore")` to the remaining categorical fields.

Transformations are included in each scikit-learn pipeline and are fitted when the pipeline is fitted on training data. The internal validation and test partitions are not used to fit preprocessing or the estimator. Cleaning uses duplicate removal and missing-row removal; in the inspected training file, neither operation reduced the row count.

## 11. Feature Engineering

The notebook joins meal metadata by `meal_id` and centre metadata by `center_id`, preserving the training and test row counts. It derives:

```text
price_discount_pct = clip((base_price - checkout_price) / base_price, -1, 1)
price_ratio        = clip(checkout_price / base_price, 0, 2)
```

No lag or future-demand feature is created. The API checks that submitted derived values agree with these formulas.

## 12. Feature Selection

The retained 15 model inputs are listed in Section 7. `id` was removed because it identifies a row rather than describing meal demand; `num_orders` was reserved as the target. Meal and centre IDs were retained as categorical predictors, and the metadata fields were retained to describe those entities.

No separate statistical feature-selection algorithm was used. This is a documented manual inclusion/exclusion decision, not a claim that automated selection was performed.

## 13. Machine Learning Models

The notebook’s median `DummyRegressor` is the baseline. Individual models include Linear Regression, Ridge Regression, Decision Tree, Random Forest, Extra Trees, AdaBoost and Gradient Boosting.

The final saved estimator is an `ExtraTreesRegressor` with 35 trees, `max_depth=16`, `min_samples_leaf=10`, `n_jobs=-1` and `random_state=42`. Regression is evaluated using MAE, MSE, RMSE and R².

## 14. Model Comparison

The following table reports the executed **validation results for weeks 117–130**, not competition-test results.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Extra Trees | 86.636821 | 32,489.391572 | 180.248139 | 0.775634 |
| Random Forest | 91.816938 | 36,329.591970 | 190.603232 | 0.749115 |
| Decision Tree | 102.164090 | 45,679.044221 | 213.726564 | 0.684549 |
| Gradient Boosting | 130.793360 | 52,526.630626 | 229.186890 | 0.637261 |
| Ridge Regression | 151.823298 | 67,430.575671 | 259.673980 | 0.534337 |
| Linear Regression | 151.825116 | 67,432.167917 | 259.677045 | 0.534326 |
| Dummy median baseline | 197.143305 | 159,113.467872 | 398.890296 | -0.098808 |
| AdaBoost | 463.915191 | 345,549.690962 | 587.834748 | -1.386302 |

Extra Trees had the lowest validation MAE and RMSE among these candidates. AdaBoost performed poorly on this validation period. These comparisons do not establish performance on other datasets or operational settings.

## 15. Cross-Validation

The notebook defines four expanding, week-grouped folds within training weeks 1–116:

| Fold | Training weeks | Validation weeks |
|---|---|---|
| 1 | Up to 60 | 61–75 |
| 2 | Up to 75 | 76–90 |
| 3 | Up to 90 | 91–105 |
| 4 | Up to 105 | 106–116 |

Each fold refits the complete preprocessing/model pipeline. No week appears in both training and validation within a fold. Fold-wise MAE, MSE, RMSE and R² are reported for all seven individual algorithms and the VotingRegressor; the notebook includes all 32 model-fold rows. The table below reports the fold mean and sample standard deviation:

| Model | MAE mean ± SD | MSE mean ± SD | RMSE mean ± SD | R² mean ± SD |
|---|---:|---:|---:|---:|
| Extra Trees | 93.995 ± 3.190 | 39,559.614 ± 6,985.849 | 198.309 ± 17.634 | 0.726 ± 0.029 |
| Random Forest | 97.772 ± 4.223 | 42,592.799 ± 8,188.184 | 205.638 ± 20.197 | 0.705 ± 0.030 |
| Voting Regressor | 114.590 ± 2.737 | 49,319.887 ± 7,766.930 | 221.527 ± 18.093 | 0.658 ± 0.027 |
| Decision Tree | 108.656 ± 4.506 | 51,800.790 ± 9,223.238 | 226.895 ± 20.640 | 0.641 ± 0.036 |
| Gradient Boosting | 134.498 ± 2.308 | 57,494.471 ± 6,783.537 | 239.448 ± 14.566 | 0.600 ± 0.021 |
| Ridge Regression | 158.692 ± 3.097 | 72,253.768 ± 9,895.664 | 268.300 ± 18.941 | 0.498 ± 0.023 |
| Linear Regression | 158.724 ± 3.136 | 72,263.512 ± 9,906.946 | 268.317 ± 18.960 | 0.498 ± 0.023 |
| AdaBoost | 371.960 ± 54.657 | 229,843.053 ± 45,995.248 | 477.450 ± 50.132 | -0.592 ± 0.230 |

Extra Trees had the lowest mean CV RMSE. Its fold RMSEs were 219.024, 203.698, 193.442 and 177.071, showing meaningful differences across historical windows. Its CV RMSE mean (198.309) is higher than its separate validation RMSE (180.248); the final untouched-test RMSE is 187.643 (reported in Section 27). The test comparison is descriptive final evaluation only: the internal test period was excluded from CV, tuning and candidate selection, and did not change the saved model. The single-fold learning-curve measurements are reported in Section 21.

## 16. Hyperparameter Tuning

`RandomizedSearchCV` with the expanding-window splitter was used for Ridge and Random Forest. The best reported Ridge setting was `alpha=100.0`, with CV RMSE 268.096366. The best reported Random Forest settings were `n_estimators=40`, `max_depth=16`, `min_samples_leaf=10`, with CV RMSE 205.879744.

The tuned Random Forest validation result was MAE 91.814127, MSE 36,326.865339, RMSE 190.596079 and R² 0.749133. The tuned Ridge validation result was MAE 151.539685, MSE 67,443.109413, RMSE 259.698112 and R² 0.534250. Neither displaced Extra Trees as the validation winner. The internal test was not used for tuning.

## 17. Ensemble Learning

The notebook evaluates four ensemble methods:

| Method | Validation MAE | Validation MSE | Validation RMSE | Validation R² |
|---|---:|---:|---:|---:|
| Random Forest | 91.816938 | 36,329.591970 | 190.603232 | 0.749115 |
| AdaBoost | 463.915191 | 345,549.690962 | 587.834748 | -1.386302 |
| Gradient Boosting | 130.793360 | 52,526.630626 | 229.186890 | 0.637261 |
| VotingRegressor | 109.350974 | 44,776.447226 | 211.604459 | 0.690782 |

Random Forest is included; AdaBoost and Gradient Boosting satisfy the required boosting coverage; VotingRegressor supplies the voting ensemble. Extra Trees was compared as an individual tree-ensemble model and selected as the final model. The VotingRegressor did not outperform Extra Trees on the validation metrics shown.

## 18. Model Diversity

The notebook now compares residual errors (`actual − predicted`) and pairwise prediction disagreement on validation weeks 117–130. Error correlations for the VotingRegressor members were Ridge–Extra Trees **0.659**, Ridge–Gradient Boosting **0.804**, and Extra Trees–Gradient Boosting **0.747**. Their mean absolute prediction disagreements were respectively **122.390**, **118.969** and **89.048 orders**.

The members therefore make non-identical errors, but the positive correlations indicate shared error behaviour. Diversity alone did not make the VotingRegressor better: its validation RMSE was **211.604**, compared with **180.248** for Extra Trees. These are validation diagnostics; they did not use the internal test set or change the saved model.

## 19. Explainability and Feature Importance

The notebook reports a numerical impurity-importance ranking for the selected Extra Trees model, with one-hot category importance summed to the corresponding original input:

| Rank | Original input | Aggregated importance |
|---:|---|---:|
| 1 | `meal_id` | 0.205339 |
| 2 | `category` | 0.183442 |
| 3 | `homepage_featured` | 0.112282 |
| 4 | `op_area` | 0.066937 |
| 5 | `emailer_for_promotion` | 0.056997 |
| 6 | `center_id` | 0.051998 |
| 7 | `cuisine` | 0.051151 |
| 8 | `region_code` | 0.049908 |
| 9 | `checkout_price` | 0.041797 |
| 10 | `base_price` | 0.038534 |

This indicates that meal identity/category and promotion-related inputs are influential associations in this fitted model; it does not mean they cause demand. The notebook also computes SHAP values with `TreeExplainer` for a reproducible 250-row sample from validation weeks 117–130. Per-row one-hot attributions are summed back to the original input field before taking absolute values. The largest mean absolute input-field attributions were category **71.6434**, cuisine **64.7599**, meal ID **53.0153**, homepage featured **45.4380**, and operating area **33.1830**. SHAP values describe this model and sample, not causal effects or guaranteed business impacts. A validation permutation-importance analysis remains in the notebook; LIME was not used.

## 20. Error Analysis

The notebook evaluates residuals and actual-versus-predicted values on the validation period. Its largest displayed validation errors are underpredictions of high-demand observations. Examples include:

| Actual | Predicted | Residual (actual − predicted) | Week |
|---:|---:|---:|---:|
| 8,140 | 1,990.934 | 6,149.066 | 122 |
| 7,073 | 1,845.792 | 5,227.208 | 122 |
| 6,695 | 1,719.765 | 4,975.235 | 122 |

These examples show difficulty with some demand peaks; they do not prove a specific cause. The notebook suggests reviewing unusual prices, promotions or sparse centre-meal combinations, but does not establish those as causes.

## 21. Final Model Selection

Extra Trees was selected because it had the strongest validation result in the executed model comparison: MAE 86.636821, RMSE 180.248139 and R² 0.775634. It also had the lowest mean expanding-window CV RMSE (198.309, sample SD 17.634) among the evaluated candidates. The tuned Random Forest and VotingRegressor did not improve on the Extra Trees validation metrics.

The selected pipeline was then evaluated once on the untouched internal test period. That test result is reported separately in Section 27 and was not used to choose or tune the model. A formal weighted decision rubric for complexity, interpretability and operational utility was not recorded; selection is chiefly metric- and generalisation-evidence based.

As an additional sample-size diagnostic, Extra Trees was fitted on chronological subsets ending at weeks 20, 40 and 60, then evaluated on the fixed week-grouped fold at weeks 61–75. All rows remain within the training period; the fold is not the internal test set.

| Training weeks | Training rows | Training RMSE | Holdout weeks | Holdout rows | Holdout RMSE |
|---|---:|---:|---|---:|---:|
| 1–20 | 57,398 | 171.823 | 61–75 | 47,918 | 237.047 |
| 1–40 | 117,681 | 157.323 | 61–75 | 47,918 | 247.144 |
| 1–60 | 180,179 | 166.080 | 61–75 | 47,918 | 219.024 |

Holdout RMSE did not improve monotonically with the training subset size. Since this is one fixed historical fold, it is a limited diagnostic and not evidence of a stable learning-curve trend.

## 22. ML Pipeline and Model Persistence

The notebook exports the complete fitted preprocessing-plus-estimator pipeline to `models/model_pipeline.joblib`, reloads it and verifies predictions. The saved artifact is approximately 20.4 MB and contains:

1. A `ColumnTransformer` with numeric scaling and categorical one-hot encoding.
2. The fitted Extra Trees regressor.

The backend loads this artifact at startup and uses it for inference; it does not train a model per request. Inference uses the same feature names, metadata and price-feature formulas as the notebook.

## 23. Backend API Architecture

The Flask backend is in `backend/app.py` and `backend/routes/prediction.py`.

- `GET /health` reports service and model-load status.
- `GET /options` is an additional UI-support endpoint that returns known meal/centre choices and input bounds.
- `POST /predict` accepts the pipeline’s 15 feature fields and returns structured JSON containing the real `num_orders` prediction, model name and target.

The API rejects missing or unexpected fields, wrong types, non-finite/out-of-range values, unknown IDs, inconsistent centre/meal metadata and derived price features that do not match the formulas. Unexpected prediction errors are logged server-side and returned as a generic JSON server error. CORS is restricted to the two local Vite origins.

No probability or confidence score is returned for regression. The model pipeline and metadata CSVs must be available to start the API.

## 24. Frontend UI

The React/Vite frontend provides a responsive food-demand forecasting interface using a refined lagoon-teal, warm-ivory and sea-glass-mint visual direction. It includes a project overview, weekly prediction form, dataset-backed meal and centre selectors, numeric price/week inputs, promotion selectors, derived price display, loading/error states and a result panel.

The result panel displays the actual API response and identifies it as a regression estimate. It does not show a fabricated confidence score. It also warns that weeks after 116 exceed the model’s training period. Model and evaluation information displayed in the interface comes from the executed notebook.

## 25. Frontend–Backend–ML Integration

The verified flow is:

```text
User inputs -> React -> Flask POST /predict -> saved pipeline
            -> JSON response -> displayed React estimate
```

The local browser integration test used week 146, centre 55, meal 1885, checkout price 158.11 and base price 159.11. The API returned `num_orders = 188.79191899858046`; the browser displayed the same value. The selected centre and meal metadata were checked against the local lookup files.

Health, valid prediction, missing-field, invalid-category, malformed-JSON, unknown-field and out-of-range input tests were performed. Invalid inputs returned structured 400 responses. The frontend build succeeded, its browser test reported no console errors, and a 375-pixel viewport check found no horizontal overflow. These are local tests, not deployment evidence.

## 26. Deployment

The application has **not been deployed**. The tested development URLs are `http://127.0.0.1:5000` for Flask and `http://127.0.0.1:5173` for Vite. No public application URL or cloud deployment is claimed.

The Flask development server is suitable only for local development. Deployment steps, hosting decisions, production server configuration and live inference remain future work.

## 27. Results and Interpretation

On the validation partition (weeks 117–130), Extra Trees achieved MAE **86.6368**, MSE **32,489.3916**, RMSE **180.2481** and R² **0.7756**.

On the untouched internal test partition (weeks 131–145), it achieved MAE **89.7306**, MSE **35,209.7939**, RMSE **187.6427** and R² **0.7129**. The increase in error and reduction in R² compared with validation indicate weaker performance on the later holdout period. This holdout result is not a competition test score.

The competition test file covers weeks 146–155 and has no labels. The notebook reloads the artifact and verifies prediction on five rows from that file; no score is computed for those records. The API/browser demonstration returned a prediction for one supported input, but that prediction is not an observed ground-truth result.

## 28. Limitations

- Dataset records describe fulfilment centres and meals, not a university canteen.
- File-level provenance, licence and redistribution permission remain unverified.
- The dataset lacks weather, holiday, attendance, event, inventory, stock-out, capacity and ingredient data.
- The Extra Trees model was fitted through week 116. Later-week inputs, including the competition-test horizon, are outside the model’s training-week range and should be treated as extrapolations.
- The target distribution has a long high-demand tail; displayed error examples show underprediction of some peaks.
- Expanding-window CV scores vary across historical windows; the learning curve uses only one fixed training-period fold and is a sample-size diagnostic, not a robust multi-fold curve.
- SHAP is based on a 250-row validation sample, and LIME was not used. Neither SHAP nor impurity/permutation importance establishes causation.
- Group/time-based validation does not establish performance after changes in centres, meals, prices or operations.
- No production deployment, monitoring, security review or operational impact assessment has been completed.
- The output is an estimate, not a guaranteed quantity or an operational recommendation.

## 29. Future Improvements

Subject to project approval and additional time:

1. Establish source provenance, licence and redistribution terms for the actual files.
2. Extend the single-fold learning curve across additional chronological windows if computationally appropriate.
3. Reassess the model fitting horizon and back-test it on later chronological periods before operational forecasting.
4. Evaluate new external operational variables only after verifying their provenance and availability at prediction time.
5. If deployment is approved, use a production WSGI server, monitoring, versioned artifacts, input/output logging policies and operational review.

These items are proposals, not completed features or experimental results.

## 30. Conclusion

MessMate AI implements a complete local path from a competition-dataset ML workflow to a saved Extra Trees pipeline, validated Flask inference and a React interface. The selected model achieved MAE 89.7306 and RMSE 187.6427 on the untouched internal test weeks 131–145. API and browser integration were verified locally.

The system must be understood within its evidence limits: it represents food-service fulfilment-centre records rather than university-canteen data; test weeks 146–155 are unlabeled and later than the model’s fit period; source licensing remains unresolved; SHAP explains a sampled set of validation predictions rather than causes; and the learning curve is a single-fold diagnostic. No deployment or production readiness is claimed.

## 31. References

1. CSE305 CA4 professor requirements, [`docs/CA4_REQUIREMENTS.md`](./CA4_REQUIREMENTS.md) (project-provided specification).
2. Analytics Vidhya, “Genpact Machine Learning Hackathon 1,” <https://www.analyticsvidhya.com/datahack/contest/genpact-machine-learning-hackathon-1/>. Competition reference supplied for this project; access and dataset terms should be confirmed.
3. devarti19, `Food-Demand-Forecasting`, <https://github.com/devarti19/Food-Demand-Forecasting>. Third-party repository reference; not identified as the original dataset publisher.
4. koushiksoppa, `food-delivery-demand-forecasting`, <https://github.com/koushiksoppa/food-delivery-demand-forecasting>. Third-party repository reference; not identified as the original dataset publisher.
5. Project Jupyter Notebook, [`notebooks/final_ml_project.ipynb`](../notebooks/final_ml_project.ipynb), executed project implementation and outputs.
6. Saved model artifact, [`models/model_pipeline.joblib`](../models/model_pipeline.joblib), fitted pipeline used by the local API.

### Report-section and evidence audit

The following audit preserves the 31 required top-level report sections above. “Covered with gap” means the report documents what is available and explicitly identifies missing evidence.

| # | Required section | Evidence and status |
|---:|---|---|
| 1 | Project Title | Covered; title as approved for the project. |
| 2 | Abstract | Covered; summarizes scope and actual results. |
| 3 | Problem Statement | Covered; regression target and prediction unit stated. |
| 4 | Objectives | Covered; project objectives stated. |
| 5 | Domain and Real-World Context | Covered; explicitly distinguishes fulfilment-centre data from university data. |
| 6 | Dataset Source and Description | Covered with gap; dataset schema and references documented, local provenance/licensing unresolved. |
| 7 | Feature Description | Covered; model inputs and target described. |
| 8 | Data Quality Analysis | Covered; observed missingness, duplicates, target and row counts reported. |
| 9 | EDA | Covered; notebook visualizations and interpretations summarized. |
| 10 | Preprocessing | Covered; pipeline and leakage controls described. |
| 11 | Feature Engineering | Covered; two derived price features and joins documented. |
| 12 | Feature Selection | Covered with gap; manual identifier/target exclusion used; no separate statistical selector. |
| 13 | Machine Learning Models | Covered; baseline, individual algorithms and final estimator identified. |
| 14 | Model Comparison | Covered; executed validation metrics reported. |
| 15 | Cross-Validation | Covered; four expanding week-grouped folds report fold-wise and mean/sample-standard-deviation metrics for seven individual algorithms and VotingRegressor. |
| 16 | Hyperparameter Tuning | Covered; RandomizedSearchCV settings and results reported. |
| 17 | Ensemble Learning | Covered; Random Forest, two boosting methods and VotingRegressor compared. |
| 18 | Model Diversity | Covered; validation residual correlations and pairwise prediction disagreement are reported for individual models and VotingRegressor members. |
| 19 | Explainability and Feature Importance | Covered; numerical input-level feature ranking, permutation importance and sampled TreeExplainer SHAP values are reported; importance is not interpreted causally. |
| 20 | Error Analysis | Covered; residual analysis and actual high-error validation cases reported. |
| 21 | Final Model Selection | Covered with gap; validation evidence supports Extra Trees; no formal multi-criteria decision rubric was recorded. |
| 22 | ML Pipeline and Model Persistence | Covered; complete pipeline export/reload documented. |
| 23 | Backend API Architecture | Covered; Flask endpoints, validation and artifact loading described. |
| 24 | Frontend UI | Covered; implemented interface and actual model response described. |
| 25 | Frontend–Backend–ML Integration | Covered; local end-to-end prediction and error tests reported. |
| 26 | Deployment | Covered with gap; no deployment was performed or claimed. |
| 27 | Results and Interpretation | Covered; validation and untouched-test metrics distinguished from unlabeled competition inputs. |
| 28 | Limitations | Covered; data, validation, provenance, extrapolation and operational constraints stated. |
| 29 | Future Improvements | Covered; proposals clearly distinguished from completed work. |
| 30 | Conclusion | Covered; findings and limits summarized. |
| 31 | References | Covered with gap; project and supplied dataset references listed; licensing/provenance remains unresolved. |
