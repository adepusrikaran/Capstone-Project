
# Tata Play Subscriber Retention & Support Copilot

## Overview

This project analyses Tata Play subscriber data to support customer retention and customer support operations.

The project includes data preparation, churn prediction, customer segmentation, recharge spend prediction, revenue-at-risk analysis, ticket classification, and a policy-based RAG support copilot.

## Reproduce

The project uses Python 3.12 and the libraries listed in `requirements.txt`.

### Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

## Part B – Churn Prediction You Can Trust

### 1. Frame the Problem

The objective is to predict which Tata Play subscribers are likely to churn next month so that the retention team can take preventive action.

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether a subscriber should receive a retention intervention. |
| Who acts on the prediction? | The retention team, which contacts high-risk subscribers and offers suitable retention support. |
| What is the exact target column? | churned |
| Is the target a number, category or absent? | Category: binary classification (0 = No Churn, 1 = Churn). |
| What does a wrong prediction cost? | Missing a subscriber who leaves costs INR 1,200. Offering a retention deal to someone who would stay costs INR 300. |

**Class Balance**

- Total subscribers: 2,400
- Churned subscribers: 514 (21.42%)
- Subscribers who stayed: 1,886 (78.58%)

The dataset has an imbalanced target, with churn representing 21.42% of subscribers.

### 2. Build the Modelling Table, Split, and Find Leakage

**Modelling table:**
- Rows: 2,400
- Numeric features: 12
- Categorical features: 4
- Missing `recency_days`: 76

**Data split (stratified, random_state=42):**

| Dataset | Rows | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Training data is used to fit models. Validation data is used for model comparison and threshold selection. Test data is reserved for final evaluation and must not be used during model selection.

**Leakage columns excluded from production features:**
- `closure_request_logged`
- `next_cycle_recharge_inr`

**Validation leakage experiment:**

| Model | Accuracy | Churn F1 |
|---|---:|---:|
| Without leakage | 0.823 | 0.509 |
| With leakage | 0.983 | 0.961 |

The leakage columns are not available at prediction time. Including them produces unrealistically high validation scores, so they must be excluded from the production model.

### 3. Preprocess Without Leakage

A single ColumnTransformer was created with the following steps:

- Numeric columns: SimpleImputer(strategy="median") followed by StandardScaler.
- Categorical columns: SimpleImputer(strategy="most_frequent") followed by OneHotEncoder(handle_unknown="ignore").

The preprocessor was fitted only on the training data. Validation and test data were transformed using the already-fitted preprocessor.

**Preprocessing results:**

| Measurement | Result |
|---|---:|
| Output columns | 31 |
| Learned median age | 38.0 |
| Scaler mean tenure_months | 22.65 |
| Full-data mean tenure_months | 22.46 |

The scaler mean differs from the full-data mean because the scaler was fitted only on training rows, preventing data leakage.

Missing value checks after transformation:
- Training: No missing values
- Validation: No missing values
- Test: No missing values

### Baseline Models and Overfitting

Validation results:

| Model | Accuracy | Precision | Recall | Churn F1 |
|---|---:|---:|---:|---:|
| Majority Baseline | 0.785 | - | - | 0.000 |
| Logistic Regression | 0.833 | 0.646 | 0.495 | 0.560 |

Unrestricted model results:

| Model | Training Accuracy | Validation Churn F1 |
|---|---:|---:|
| Decision Tree | 1.000 | 0.459 |
| Random Forest | 1.000 | 0.514 |

Decision Tree depth sweep:

| Max Depth | Training Accuracy | Validation Churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.862 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Best Decision Tree depth: 6.

The widening gap between training accuracy and validation performance indicates overfitting. A greedy decision tree repeatedly selects splits that improve training performance, potentially learning noise and patterns that do not generalize to unseen data.

### Hyperparameter Tuning and Cross-Validation

Used StratifiedKFold with 5 splits, shuffle=True, and random_state=42.

Logistic Regression:
- Grid combinations: 5
- Best parameter: C = 100
- Best CV F1: 0.507
- CV F1 standard deviation: 0.035
- Total CV fits: 25

Random Forest:
- Grid combinations: 45
- Best parameters: max_depth=8, max_features=5, n_estimators=100
- Best CV F1: 0.439
- CV F1 standard deviation: 0.061
- Total CV fits: 225

Logistic Regression was more consistent across the cross-validation folds because its standard deviation (0.035) was lower than Random Forest's (0.061). It also achieved a higher mean CV F1 score (0.507 compared with 0.439).

### Hyperparameter Tuning and Cross-Validation

Used StratifiedKFold with 5 splits, shuffle=True, and random_state=42.

Logistic Regression:
- Grid combinations: 5
- Best parameter: C = 100
- Best CV F1: 0.507
- CV F1 standard deviation: 0.035
- Total CV fits: 25

Random Forest:
- Grid combinations: 45
- Best parameters: max_depth=8, max_features=5, n_estimators=100
- Best CV F1: 0.439
- CV F1 standard deviation: 0.061
- Total CV fits: 225

Logistic Regression was more consistent across the cross-validation folds because its standard deviation (0.035) was lower than Random Forest's (0.061). It also achieved a higher mean CV F1 score (0.507 compared with 0.439).

### Threshold Selection and Test Evaluation

Business costs:
- False Negative (missed churner): INR 1,200
- False Positive (unnecessary retention offer): INR 300

Thresholds were selected using validation data only.

| Model | Selected Threshold | Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | INR 56,400 |
| Random Forest | 0.30 | INR 53,100 |

Random Forest was selected based on its lower validation cost.

Final test results:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| TN | 275 | 310 |
| FP | 102 | 67 |
| FN | 17 | 29 |
| TP | 86 | 74 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 | 0.591 | 0.607 |
| Test Cost | INR 51,000 | INR 54,900 |

Cost baselines:
- No-action cost: INR 123,600
- Offer-everyone cost: INR 113,100
- Selected Random Forest test cost: INR 54,900

The Random Forest was selected using validation cost, not test performance. It achieved a validation cost of INR 53,100 and a test F1 of 0.607 with recall of 0.718. Its test cost was approximately 55.6% lower than the no-action cost. Logistic Regression achieved higher recall, but Random Forest had better precision and F1 and fewer false positive alerts.

### Feature Importance, Model Persistence and Scoring

Top five Random Forest feature importances:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.196122 |
| recency_days | 0.090646 |
| tenure_months | 0.081846 |
| n_success_6m | 0.078591 |
| hd_hours_per_week | 0.066802 |

Logistic Regression coefficients:

| Feature | Coefficient | Interpretation |
|---|---:|---|
| support_calls_90d | +1.074682 | More support calls are associated with higher churn tendency. |
| tenure_months | -0.511159 | Longer tenure is associated with lower churn tendency. |
| n_failed_6m | +0.211074 | More failed recharges are associated with higher churn tendency. |

The selected Random Forest pipeline was saved as `outputs/churn_model.joblib`.

Test predictions were saved as `outputs/test_scores.csv` with 480 subscriber rows and the columns subscriber_id, churn_probability, and churned.

The saved model was reloaded and its predictions exactly matched the original predictions.

The data was split into training, validation, and test sets. Preprocessing and model fitting used training data only. Hyperparameter tuning and threshold selection used training and validation data. Test data was used only for final evaluation and scoring.


## Part C - Task 3: Collinearity and Spend Model

### Multicollinearity Analysis
The correlation matrix shows five feature pairs with
an absolute correlation greater than 0.9.
The strongest correlation is between hours watched
and HD hours (0.979).

### Lasso Feature Selection
Lasso assigned zero coefficients to tenure_months,
hours_watched_per_week, and channels_watched.
This demonstrates how Lasso can perform feature selection.

### Coefficient Stability Experiment
The population standard deviation was 1.9451
for Linear Regression and 0.8955 for Ridge Regression
(alpha=30). Ridge showed lower coefficient variation.


## Part C - Task 4: Revenue at Risk

The best Ridge Regression model from the spend prediction task
was used to predict next-cycle recharge for all 480 test subscribers,
including subscribers who actually churned.

Revenue at Risk was calculated using:

Revenue at Risk = Churn Probability * Predicted Next-Cycle Recharge

The top 15 subscribers were selected by sorting Revenue at Risk
in descending order.

### Results
- Total Revenue at Risk for the top 15: INR 8716.53
- Total priority subscribers: 15
- Actually churned subscribers among the top 15: 15

The priority list is based on test subscribers whose outcomes
are already known. It demonstrates the prioritization method
and is not a forward-looking evaluation.

Output file: outputs/retention_priority.csv


## Part D — Task 1: Reliable LLM Client

Implemented `src/llm_client.py` using the supplied `mock_llm.py` offline API.

Features:
- Configurable mock and live API modes.
- Sends chat messages with model, temperature and token limit.
- Handles HTTP 429 rate-limit errors with automatic retries.
- Detects truncated responses using the finish reason.
- Raises clear errors for authentication and other API failures.
- Uses environment variables for API credentials.

Tests performed:
1. Basic LLM communication — Passed.
2. HTTP 429 automatic retry — Passed.
3. Token truncation warning — Passed.
4. HTTP 401 authentication error handling — Passed.

The offline mock API was used for testing. No paid API key was required.


## Part D — Task 2: Prompt Design and Few-Shot Ticket Classification

Created `src/prompts.py` containing the few-shot ticket classification prompt.

The classifier uses four permitted categories:
- billing
- signal
- plan_change
- cancellation

The prompt includes labelled examples and instructions to return only one category.

Testing:
- Four basic test tickets classified correctly.
- One additional ticket with a payment and service symptom was initially misclassified.
- The prompt was improved with an additional example and a rule to identify the main issue.
- The additional ticket was retested and correctly classified as billing.

The classifier was tested using the supplied offline mock LLM.


## Part D — Task 3: Validated Ticket Extraction

Created:
- `src/prompts.py` — ticket extraction instructions.
- `src/ticket_extractor.py` — extraction and validation logic.

The extractor returns four fields:
- subscriber_id
- category
- urgency
- wants_refund

Validation checks:
- Valid JSON structure and required fields.
- Subscriber ID format (TP followed by five digits) or null.
- Category belongs to the four permitted categories.
- Urgency is an integer between 1 and 5.
- wants_refund is a Boolean value.

If validation fails, the system sends a correction message to the LLM and retries, up to three attempts.

Tests:
1. Invalid category "Billing Issue" was detected and corrected to "billing".
2. A ticket without a subscriber ID was correctly extracted with subscriber_id=null.
3. Both final extraction results passed validation.

The supplied offline mock LLM was used for testing.


## Part D – Task 5: Retention Brief Generation

### Implementation

Created `src/copilot.py` with the `build_brief(subscriber_id)` function.

For each of the 15 subscribers in `outputs/retention_priority.csv`, the
copilot:
- Reads subscriber and recharge information from the SQLite database.
- Uses the shared feature-building function from `src/features.py`.
- Re-scores the subscriber using `outputs/churn_model.joblib`.
- Verifies that the re-scored probability agrees with the saved priority CSV
  to four decimal places.
- Assigns a High, Medium, or Low risk band.
- Retrieves the top three relevant policy chunks.
- Generates and validates a structured retention brief using Pydantic.
- Saves the results to `outputs/retention_briefs.jsonl`.

### Retention Brief Results

- Total briefs generated: **15**
- Valid briefs: **15**
- Policy-rule validation: **15/15 passed**
- Policy-source validation: **15/15 passed**

### Risk Band Distribution

| Risk Band | Subscriber Count |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |
| **Total** | **15** |

### Recommended Action Distribution

| Recommended Action | Count |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on next three recharges | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer; continue monitoring | 1 |
| **Total** | **15** |

### Verified Retention Policy Rules

All 15 generated briefs were checked against these rules:

| Condition | Required Recommendation |
|---|---|
| High risk and at least 3 failed recharges | Auto-renew setup call and 7-day grace extension |
| Otherwise, High risk and tenure of at least 12 months | 15% loyalty discount on next three recharges |
| Otherwise, High risk | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

Every generated brief passed the recommendation consistency check and cited
`retention_offers_policy.txt` as its policy source.

### Output

`outputs/retention_briefs.jsonl`


### Chunk Size Comparison

Two chunking configurations were evaluated using 12 answerable policy questions.

| Configuration | Total Chunks | Expected Facts in Top 3 | Grounded Answers Containing Expected Fact |
|---|---:|---:|---:|
| 400 characters / 60 overlap | 13 | 11/12 | 6/12 |
| 200 characters / 30 overlap | 25 | 9/12 | 5/12 |

The 400/60 configuration performed better in this experiment.
Smaller chunks sometimes separated related policy wording, reducing
the context available to retrieval and answer generation.

The original persistent ChromaDB collection uses 400/60 chunking.
The 200/30 comparison used a separate temporary collection.

### Grounded and Ungrounded Evaluation

All 16 evaluation questions were processed using grounded and ungrounded
prompts. The results were saved to `outputs/rag_eval.csv`.
Retrieval Recall@3 was 100% (16/16).


## Limitations

1. **Synthetic dataset:** The project uses synthetic subscriber and recharge
   data. Results may differ on real Tata Play customer data.

2. **Limited observation period:** Features and churn predictions use a
   fixed historical observation window ending on 2026-03-31.

3. **Mock LLM:** LLM tasks use a deterministic offline mock service rather
   than a production language model. Real-world answer quality may differ.

4. **Limited priority sample:** Retention briefs were generated for the
   top 15 subscribers in the retention priority output, not the entire
   subscriber population.

5. **Policy retrieval limitations:** Retrieval quality depends on the
   policy documents, chunking configuration, embedding model and similarity
   threshold. The 400/60 experiment did not retrieve every expected fact
   in the top three chunks.

6. **Model compatibility:** The saved model produced scikit-learn version
   compatibility warnings when loaded in a different runtime version.
   A consistent dependency environment is recommended for reproducibility.

## Next Steps

1. Validate the churn model using real, appropriately governed subscriber
   data when available.
2. Evaluate model performance on future time periods.
3. Test the RAG system with more policy questions and human-reviewed answers.
4. Replace the mock LLM with an approved hosted model when API access
   and budget are available.
5. Integrate the retention copilot with a customer support workflow and
   monitor recommendation outcomes.
