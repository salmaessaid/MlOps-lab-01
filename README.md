# MLOps Lab 01 — Local model lifecycle

**MLOps Pipeline Labs · 1 of 3** · [Lab 02 — Promotion and versioning](https://github.com/salmaessaid/MlOps-lab-02) · [Lab 03 — DVC and CI](https://github.com/salmaessaid/MlOps-lab-03)

This lab uses synthetic customer data to illustrate a churn prediction workflow. It prepares the data, trains a scikit-learn classifier, evaluates a model candidate and applies an F1 threshold before promotion. The repository also includes a FastAPI service, a drift-monitoring script and a rollback command.

```mermaid
flowchart LR
    A[Synthetic data] --> B[Preparation]
    B --> C[Training and threshold selection]
    C --> D[Held-out evaluation]
    D --> E[Model registry]
    E --> F[FastAPI predictions]
    F --> G[Drift monitoring]
```

## Run on Windows

Open PowerShell from the repository root. The following installation uses a virtual environment and the Python packages imported by the lab.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install numpy pandas scikit-learn joblib fastapi uvicorn
& $python src/generate_data.py
& $python src/prepare_data.py
& $python src/train.py --version v1
& $python src/evaluate.py
& $python src/register.py --gate-f1 0.70
```

Check `reports/metrics.json` and `registry/metadata.json` before starting the API. Promotion requires an F1 score of at least 0.70 and an improvement over the baseline.

```powershell
& $python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window at the repository root, check the active model and send a sample request.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '{"tenure_months":30,"num_complaints":30,"avg_session_minutes":35,"plan_type":"basic","region":"EU","request_id":"drift-test"}'
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
.\.venv\Scripts\python.exe src/monitor_drift.py
```

Open [the FastAPI schema](http://127.0.0.1:8000/docs) for the request fields. The drift script compares recent requests from `logs/predictions.log` with the active model's training data. Rollback requires an earlier accepted model. Run `src/rollback.py --help` with the virtual environment's Python to see the available options.
