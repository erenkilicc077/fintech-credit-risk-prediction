# Credit card default prediction

How well can six months of payment history identify customers who will default next month?

The tuned Random Forest identified **362 of 995 customers who defaulted** in the test split. It missed 633 and flagged 205 customers who did not default. These counts explain why accuracy alone gives an incomplete picture of credit risk detection.

[Explore the analysis notebook](notebooks/credit_risk_analysis.ipynb) · [View the confusion matrix](reports/figures/confusion_matrix.png)

## Data and prediction task

The dataset contains 30,000 credit card clients in Taiwan, with 23 original predictors and monthly records from April through September 2005. The binary target, renamed `DEFAULT`, equals 1 for default in the following month. The positive class accounts for 22.12% of records. Customer IDs were excluded from the predictors.

**Source and license** — I-Cheng Yeh, [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), UCI Machine Learning Repository. The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebook applies the transformations below in memory and preserves the source spreadsheet.

## Modeling decisions

- Group undocumented education codes 5 and 6 with code 0 as unknown. Retain negative statement balances and high credit limits because their values alone do not establish a recording error.
- Add four features per customer. Credit utilization divides the latest statement balance by the credit limit. Average payment includes all six months, including zeros. Delay count measures months with a positive delay code. Maximum delay is the largest code, floored at zero.
- Split by target class into training (21,000), validation (4,500) and test (4,500) sets with random seed 42.
- Apply one-hot encoding and robust scaling to separate column groups. Select 20 transformed features using ANOVA F scores. Keep these steps inside each scikit-learn pipeline so they are fitted on the training portion of each fold.

## Model selection

The majority-class baseline reached 77.87% validation accuracy while detecting zero defaults. F1 was used to compare precision and recall for the default class. The table shows mean scores from five stratified folds **within the training set**, before tuning.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.8218 | 0.6761 | 0.3742 | **0.4815** |
| Decision Tree | 0.8213 | **0.6830** | 0.3589 | 0.4702 |
| Logistic Regression | 0.8097 | 0.6519 | 0.3010 | 0.4116 |

![Mean classification metrics across five folds](reports/figures/model_comparison.png)

GridSearchCV compared 100 and 200 trees with maximum depths of 10, 20 and no fixed limit. The best combination used 100 trees with no fixed depth limit. Mean cross-validation F1 rose from 0.4815 to 0.4820, a small improvement.

## Test results and limitations

| Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 81.38% | 63.84% | 36.38% | 46.35% |

| Actual outcome | Predicted no default | Predicted default |
|---|---:|---:|
| No default | 3,300 | 205 |
| Default | 633 | 362 |

The test split was accessed during development, which limits its independence. Evaluation on a fresh, later cohort would provide stronger evidence of generalization. The historical Taiwan sample also limits transfer to current lending markets. Calibration, group-level fairness and the costs of missed defaults and false alarms remain unassessed.

## What the forest used

Credit utilization and average monthly payment ranked highest. All four engineered features passed selection and together accounted for 28.76% of the forest's impurity-based importance. These scores do not establish causality, the direction of an effect or the performance gain from adding a feature.

![Ranked importance of the 20 selected features](reports/figures/feature_importances_cleaned.png)

## Explaining individual predictions with SHAP

For the first 100 validation customers, I used SHAP to examine what pushed the predicted probability of default up or down. The latest payment status ranked first by mean absolute contribution. All four engineered features appeared in the top five, alongside that payment status.

![SHAP contributions to predicted default for 100 validation customers](reports/figures/shap_summary_plot.png)

Each dot represents one customer. Points to the right increased the model's default prediction relative to its baseline. Color shows the feature value, with red for higher values and blue for lower ones. The ranking describes this subset and may differ across samples.

## Run locally

Tested on Windows with Python 3.12. Install the Python and Jupyter extensions in VS Code.

1. Clone [the repository](https://github.com/erenkilicc077/fintech-credit-risk-prediction) and open its root folder in VS Code.
2. Create a virtual environment with `py -3.12 -m venv .venv`. Install dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
3. Check for `data/raw/default of credit card clients.xls`. If absent, download the UCI archive linked above and extract the original Excel file to that path.
4. Ensure `models/` and `reports/figures/` exist. Open the notebook and select the project's Python 3.12 environment as the kernel. The notebook expects the working directory to be `notebooks/`.
5. Restart the kernel and run all cells in order. This reruns cross-validation and grid search and regenerates the figures, including the SHAP summary. The fitted pipeline is saved locally as `models/credit_risk_model.joblib` and is excluded from Git.

## Local Turkish dashboard

After training the notebook pipeline, run the following from the project root in PowerShell. Only load a model you trained or trust. The dashboard uses a separate environment.

```powershell
py -3.12 -m venv .venv-ai
.\.venv-ai\Scripts\python.exe -m pip install -r requirements-ai.txt
.\start.cmd
```

Open [Risk Lab](http://127.0.0.1:8510). Choose a synthetic profile, edit its monthly amounts or status codes, and inspect the next-month score and individual SHAP contributions. The interface orders months from April to September and reverses them for the pipeline. The waterfall groups the 15 smaller contributions into one step. Its reference is the explainer's expected output. The demonstration threshold is 50%. Scores are uncalibrated. Demographic inputs are fixed across presets. No fairness evaluation has been performed. Use synthetic data only.

### Optional offline report

Request access to [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) and review its license and custom code. Install Ollama locally. Run the following once with internet access.

```powershell
.\.venv-ai\Scripts\hf.exe auth login
.\.venv-ai\Scripts\hf.exe download BILGEM-AI/Bilge-embedding-1B --revision fe80faa4a8fbf0844916e9e6933da7984f9ec229
ollama pull qwen3:8b
```

Keep Ollama running locally and select **Yerel rapor oluştur**. Bilge embeds nine Turkish project notes on CPU. Cosine similarity retrieves three using the top SHAP labels. Qwen3 8B selects one note using a constrained response through the Ollama loopback API. Python formats the figures and contribution directions. Review the selected note for relevance. The score and chart work independently of both language models. No credentials or model weights are included. This is an independent educational project.

Run `.\.venv-ai\Scripts\python.exe -m unittest discover -s tests` to check month order, engineered features and SHAP consistency. Restart Streamlit after source edits.

## Next experiments

Compare class weights and decision thresholds on development data, then evaluate the chosen approach on a fresh holdout. Repeat the comparison without the engineered features to measure their contribution to predictive performance.


## Acknowledgements

**[Built with Bilge](https://bilge.gov.tr/license)**

The optional local report uses BILGEM-AI/Bilge-embedding-1B to retrieve relevant project notes and Qwen3 8B via Ollama to select an explanation. This is an independent educational project.
