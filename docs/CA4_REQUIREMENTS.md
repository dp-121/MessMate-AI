# CSE305 CA4 — Professor Requirements
## MessMate AI: Smart Canteen Food Demand Forecasting System

> **Authority:** This document transcribes and organizes the professor-provided CA4 specification. It is the project's academic source of truth. If any implementation prompt, plan, or suggestion conflicts with this document, follow this document.
>
> **Project status:** Project title/domain/problem approval by faculty is compulsory before implementation. Do not assume approval has been granted.

## Assessment

| Component | Marks | Assessment focus |
|---|---:|---|
| Implementation | 10 | Correct, complete and working project |
| Viva | 10 | Conceptual understanding, project ownership and technical decisions |
| Report | 10 | Technical documentation, analysis and interpretation |
| **Total** | **30** | |

## 1. Project overview and expected workflow

The final project must apply Machine Learning concepts to a complete real-world ML application. It must demonstrate model development in a Jupyter Notebook and conversion of the trained model into a working application with a backend API and user interface.

Each student chooses a project title, domain, problem statement and suitable real-world dataset. The proposed project must be submitted to faculty and approved **before implementation**. Approval is compulsory.

The problem may be classification or regression. The goal is to demonstrate the complete process of converting a real-world problem into a reliable, evaluated, explainable and usable ML solution—not merely obtaining a high metric.

**Expected workflow:**

Problem Definition → Data Collection → Data Understanding → Data Cleaning → EDA → Preprocessing → Feature Engineering → Baseline Model → Multiple ML Models → Evaluation → Cross-Validation → Hyperparameter Tuning → Ensemble Learning → Model Diversity → Explainability → Error Analysis → Final Model Selection → Model Persistence → Backend API → Frontend UI → Integration → Deployment → Final Interpretation

## 2. Project selection requirements

Document:
- Meaningful professional project title.
- Problem domain.
- Real-world problem statement.
- Machine Learning objective: what the model predicts or identifies.
- Suitable real-world dataset from Kaggle, UCI, government/open data or another credible source.
- Target variable.
- Input features.
- Appropriate success criteria and evaluation metrics.

## 3. Required tasks

### Task 1 — Problem Definition and Project Objective
- Define the real-world problem and its importance.
- Identify users/stakeholders.
- Define classification or regression.
- Define target, expected output and success criteria.

### Task 2 — Dataset Selection and Data Collection
- Provide dataset source and reference.
- Explain dataset suitability.
- Describe records, features, target and major fields.
- Identify numerical and categorical features.
- Discuss dataset limitations.

### Task 3 — Dataset Understanding and Data Quality Analysis
- Inspect rows, columns and data types.
- Check missing values, duplicates and invalid/unusual values.
- Analyse target distribution.
- Document findings.
- Report rows before and after cleaning.

### Task 4 — Exploratory Data Analysis
- Analyse target distribution.
- Create meaningful feature and feature-target plots.
- Use correlation/relationship analysis where appropriate.
- Create domain-specific visualisations.
- Write interpretations for all important graphs.

### Task 5 — Data Preprocessing
- Separate X and y.
- Create train/validation/test partitions as appropriate.
- Use fixed `random_state`.
- Handle missing values.
- Encode categorical variables.
- Scale numerical features where required.
- Handle outliers when justified.
- Fit preprocessing only on training data to prevent leakage.
- Use a reproducible preprocessing pipeline.

### Task 6 — Feature Engineering and Feature Selection
- Create useful derived features where appropriate.
- Remove irrelevant identifiers.
- Apply useful transformations.
- Perform justified feature selection.
- Explain retained and removed features.

### Task 7 — Baseline Model
- Build an appropriate baseline.
- Record baseline metrics.
- Use it as a reference for improvement.

### Task 8 — Multiple Machine Learning Models
- Train at least four suitable ML algorithms.
- Compare performance.
- Explain strengths and limitations.
- Justify model selection.

### Task 9 — Model Evaluation
For classification, use appropriate metrics such as Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC and confusion matrix where applicable.

For regression, use:
- MAE
- MSE
- RMSE
- R²
- Residual analysis where applicable

Do not rely on a single metric. Present model comparison in a table.

### Task 10 — Cross-Validation
- Apply suitable cross-validation.
- Report results.
- Compare CV with validation/test results.
- Discuss generalisation and stability.

### Task 11 — Hyperparameter Tuning
- Use `GridSearchCV` or `RandomizedSearchCV`.
- Define a reasonable search space.
- Use CV during tuning.
- Report best parameters and CV score.
- Evaluate tuned model on untouched test data.
- Explain improvement or lack of improvement.

### Task 12 — Ensemble Learning
- Implement at least four ensemble approaches.
- Random Forest is compulsory.
- Use at least two boosting methods from AdaBoost, Gradient Boosting, XGBoost or LightGBM.
- Use at least one of Voting, Stacking or Blending.
- Compare ensemble methods with individual models.

### Task 13 — Model Diversity
- Explain why diversity matters.
- Discuss diversity through algorithms, data, features or hyperparameters.
- Analyse whether ensemble members make different errors.
- Use disagreement/correlation or another meaningful analysis where appropriate.

### Task 14 — Model Explainability and Feature Importance
- Analyse feature importance.
- Use model-based and/or permutation importance where appropriate.
- Explain influential features in plain language.
- Do not interpret importance as causation.
- Use SHAP/LIME where feasible and suitable.

### Task 15 — Error Analysis
- Identify incorrect predictions or large errors.
- For classification, analyse false positives/false negatives.
- For regression, analyse residuals/high-error cases.
- Identify error patterns and possible causes.
- Explain how error analysis affected conclusions.

### Task 16 — Final Model Selection
Select the final model using complete experimental evidence. Consider performance, generalisation, interpretability, complexity and real-world usefulness. Justify the final choice.

### Task 17 — Model Persistence: Export the Complete ML Pipeline
- Train the final preprocessing + model pipeline in the notebook.
- Save the complete fitted pipeline as `model_pipeline.joblib`.
- Do not save only the raw estimator when preprocessing is required.
- Reload the `.joblib` file and verify prediction.
- Document artifact filename/version.

### Task 18 — Backend API
- Use Flask, FastAPI, Django REST or another approved framework.
- Load the saved `.joblib` pipeline.
- Do not retrain for each request.
- Implement `GET /health`.
- Implement `POST /predict`.
- Return structured JSON.
- Return probability/confidence where appropriate.
- Validate input and handle errors.

### Task 19 — User Interface
- Create a functional React or approved frontend.
- Provide home/dashboard.
- Provide prediction input form.
- Call the backend API.
- Display the real prediction and relevant probability/confidence.
- Include project/model information.
- Static screenshots are insufficient.

### Task 20 — Frontend–Backend–ML Integration
Demonstrate the complete flow:

User Input → Frontend → API → Saved ML Pipeline → Prediction → API Response → Frontend Result

- Verify successful communication.
- Demonstrate at least one end-to-end prediction.
- Handle invalid input/API errors.

### Task 21 — Deployment
- Deploy the working application where feasible.
- Provide frontend/backend URLs where applicable.
- Demonstrate a real prediction after deployment.
- Document deployment steps.

### Task 22 — Reproducibility and Project Structure
- Use Git/GitHub or equivalent.
- Provide `requirements.txt`.
- Provide `README.md`.
- Use fixed `random_state` where appropriate.
- Avoid hardcoded absolute paths.
- Organise dataset, notebook, model, backend and frontend.
- Document installation and execution.

### Task 23 — Final Business / Real-World Interpretation
- Explain what the prediction means.
- Explain how the system could support users or an organisation.
- Discuss limitations and relevant ethical/privacy/fairness risks.
- Suggest realistic future improvements.
- Explain production-readiness requirements.

## 4. Required Machine Learning coverage

The project must cover:
- ML problem formulation and workflow.
- Train/validation/test separation and leakage prevention.
- Data cleaning and EDA.
- Feature engineering and selection.
- Encoding and scaling.
- At least four ML algorithms.
- Appropriate evaluation metrics.
- Cross-validation.
- `GridSearchCV` or `RandomizedSearchCV`.
- Random Forest.
- At least two boosting algorithms: AdaBoost, Gradient Boosting, XGBoost or LightGBM.
- Voting, Stacking or Blending.
- Model diversity.
- Feature importance/explainability.
- Error analysis.
- Final model selection.
- ML pipeline and model persistence.
- Backend API.
- Frontend UI.
- Frontend-backend integration.
- Deployment and reproducibility.

## 5. Exact required notebook structure

Preserve these 33 sections and their order:

1. Project Title and Objective
2. Problem Statement
3. Dataset Source and Description
4. Import Libraries
5. Load Dataset
6. Dataset Inspection
7. Data-Quality Checks
8. Data Cleaning
9. EDA
10. Feature Engineering
11. Feature Selection
12. Train/Validation/Test Split
13. Preprocessing Pipeline
14. Baseline Model
15. Multiple ML Models
16. Model Evaluation and Comparison
17. Cross-Validation
18. GridSearchCV / RandomizedSearchCV
19. Ensemble Learning
20. Model Diversity
21. Feature Importance / Explainability
22. Error Analysis
23. Final Model Selection
24. Final Preprocessing + Model Pipeline
25. Export model_pipeline.joblib
26. Reload and Verify Saved Pipeline
27. Project Architecture
28. Backend API
29. Frontend Integration
30. Final Findings
31. Limitations
32. Future Improvements
33. Conclusion

## 6. Required visualisations

Include applicable visualisations:
- Target distribution.
- Important feature distributions.
- Feature-target relationships.
- Correlation heatmap or equivalent.
- Outlier analysis where relevant.
- Model comparison.
- Confusion matrix for classification.
- ROC and Precision-Recall curves where appropriate.
- Learning curve where appropriate.
- Feature importance.
- Permutation importance where appropriate.
- Residual/error analysis for regression.
- Error-case analysis.
- At least one meaningful domain-specific visualisation.

Every visualisation must have a meaningful title, labelled axes where applicable, a legend where appropriate, and a short written interpretation.

Do not force classification-only visualisations into a regression project. Clearly explain when a visualisation is not applicable.

## 7. Model persistence and application architecture

The Jupyter Notebook is the development/training layer, not the final production application.

Required flow:

Dataset → Jupyter Notebook → Final Preprocessing + Model Pipeline → `model_pipeline.joblib` → Backend API → Frontend UI → User Prediction

Recommended export:

```python
joblib.dump(final_pipeline, "model_pipeline.joblib")
```

The backend must load the saved pipeline and use it for inference. The preprocessing used during training must not be manually recreated differently inside the API.

Recommended inference pattern:

```python
model = joblib.load("model_pipeline.joblib")
prediction = model.predict(input_data)
```

## 8. Recommended project structure

```text
project/
├── dataset/
├── notebooks/
│   └── final_ml_project.ipynb
├── models/
│   └── model_pipeline.joblib
├── backend/
│   ├── app.py
│   ├── routes/
│   └── requirements.txt
├── frontend/
│   ├── src/
│   └── package.json
├── architecture.png
├── README.md
└── requirements.txt
```

This is a recommended structure; adapt only as needed while retaining all required deliverables and clear organisation.

## 9. Technical constraints

- ML must remain the core of the project.
- Use a sufficiently meaningful real-world dataset.
- Compare at least four ML algorithms.
- Random Forest is compulsory.
- Use at least two boosting algorithms.
- Use at least one of Voting, Stacking or Blending.
- Demonstrate `GridSearchCV` or `RandomizedSearchCV`.
- Never use test data for training or hyperparameter selection.
- Save the complete preprocessing + model pipeline as `.joblib`.
- Backend must provide `/health` and `/predict`.
- Frontend must use the actual backend prediction.
- Static UI/screenshots are insufficient.
- Do not hardcode absolute paths.
- Use reproducible `random_state` values where applicable.
- Base conclusions on actual outputs.
- Students must be able to explain the implementation during viva.

## 10. Final deliverables

A. **Jupyter Notebook:** Complete ML implementation, experiments, evaluation, ensemble learning, explainability, error analysis and final model export.

B. **Model Artifact:** Complete fitted preprocessing + model pipeline as `.joblib` with reload verification.

C. **Backend/API:** Working `/health` and `/predict` endpoints loading the saved model.

D. **Frontend/UI:** Functional prediction interface connected to the backend.

E. **Deployment:** Deployment information and live links where applicable.

F. **Project Report:** Technical report covering problem, dataset, methodology, experiments, results, architecture, limitations and conclusion.

G. **README and Requirements:** Installation, execution, API usage, dependencies and reproducibility instructions.

H. **Project Demonstration:** Working end-to-end demonstration during evaluation.

## 11. Exact project report structure

Preserve these 31 sections and their order:

1. Project Title
2. Abstract
3. Problem Statement
4. Objectives
5. Domain and Real-World Context
6. Dataset Source and Description
7. Feature Description
8. Data Quality Analysis
9. EDA
10. Preprocessing
11. Feature Engineering
12. Feature Selection
13. Machine Learning Models
14. Model Comparison
15. Cross-Validation
16. Hyperparameter Tuning
17. Ensemble Learning
18. Model Diversity
19. Explainability and Feature Importance
20. Error Analysis
21. Final Model Selection
22. ML Pipeline and Model Persistence
23. Backend API Architecture
24. Frontend UI
25. Frontend–Backend–ML Integration
26. Deployment
27. Results and Interpretation
28. Limitations
29. Future Improvements
30. Conclusion
31. References

## 12. Minimum project standard

The following are explicitly insufficient:
- Only basic EDA.
- Only one ML algorithm.
- Only one evaluation metric.
- Notebook-only submission.
- Static UI/screenshots.
- API that retrains the model for each request.
- Saved model artifact that omits required preprocessing.
- Test data used for model selection/tuning.
- Graphs without interpretation.

Students must understand and explain their own implementation.

## 13. Rubric

| Component | Marks | Expected evidence | Evaluation focus |
|---|---:|---|---|
| Implementation | 10 | Notebook + model pipeline + API + UI + working integration | Correctness, completeness and working application |
| Viva | 10 | Project demonstration and technical explanation | Conceptual understanding, ownership and technical reasoning |
| Report | 10 | PDF/DOCX technical report | Documentation, analysis and interpretation |
| **Total** | **30** | | |

---

# Project-specific decisions — not additional professor requirements

The following are current design/planning decisions. They do not override or expand the academic requirements above.

- Working project title: **MessMate AI — Smart Canteen Food Demand Forecasting System**.
- Proposed ML task: regression, with the target and feature set to be confirmed after dataset verification and faculty approval.
- Proposed dataset candidate: Genpact Food Demand Forecasting dataset. This is **not yet approved/finalized**. Its source, access, suitability, actual schema and limitations must be verified. Do not describe it as data from our university canteen unless that is demonstrably true.
- Proposed frontend visual direction: **Editorial Intelligence × Food-tech Command Centre**.
- Proposed palette: lagoon teal, warm ivory and sea-glass mint.
- Proposed stack: Python/Jupyter/scikit-learn, Joblib, Flask and React/Vite, subject to compatibility and project needs.
- No extra commercial features. Build only what is required to meet the professor's specification and what is technically necessary for a working implementation.

# Instructions to GitHub Copilot and all implementation agents

1. Read this file before planning or changing the project.
2. Treat the professor's requirements above as authoritative.
3. Do not omit any compulsory requirement.
4. Do not add unrelated features or unnecessary complexity.
5. Do not fabricate data, metrics, predictions, plots, citations, deployment links or completed work.
6. Do not use test data for training, tuning or model selection.
7. Preserve the exact notebook and report section order.
8. Verify every phase against the requirements before declaring it complete.
9. If a requirement is ambiguous, technically infeasible, or conflicts with another requirement, explain the issue and ask for a decision rather than silently guessing.
10. Project approval by faculty is required before implementation. Confirm approval status before starting implementation.
11. Dataset selection is pending verification and user approval.
12. Do not begin implementation merely because this requirements file exists. Follow the user's phase-by-phase approval workflow.
