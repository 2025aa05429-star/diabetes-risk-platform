# Diabetes Risk Platform --- EC2 Deployment Guide

This README describes how to start the three application components on
the Amazon Linux 2023 EC2 instance:

1.  **DataOps scheduler** --- runs preprocessing and EDA immediately,
    then every two minutes.
2.  **FastAPI/Uvicorn** --- serves application, health,
    pipeline-monitoring and prediction APIs on port `8000`.
3.  **Streamlit** --- serves the monitoring dashboard on port `8501`.

> **Memory warning:** The tested `t3a.micro` has approximately 1 GB RAM
> and 1 GB swap. All three services previously ran under significant
> memory pressure. Check memory throughout startup. If the instance
> becomes unstable, stop the scheduler first. Consider an allowed larger
> instance only if lab rules and credits permit.

## 1. Prerequisites

-   Amazon Linux 2023 EC2 instance in `ap-south-1`.
-   Project cloned to `~/diabetes-risk-platform`.
-   Python 3.11, virtual environment and dependencies installed.
-   Dataset at `data/raw/diabetes_prediction_dataset.csv`.
-   Model at `models/diabetes_risk_model.joblib` (transferred
    separately; not committed to Git).
-   Elastic IP associated with the instance.
-   PEM key on your local machine.

## 2. Security group

Configure inbound rules, restricting sources to your current public IP:

  Protocol     Port Source   Purpose
  ---------- ------ -------- -----------
  TCP            22 My IP    SSH
  TCP          8000 My IP    FastAPI
  TCP          8501 My IP    Streamlit

Do not expose these ports to `0.0.0.0/0`.

## 3. Connect from Windows PowerShell

Replace `YOUR-ELASTIC-IP` with the current Elastic IP:

``` powershell
ssh -i "C:\Users\dchak\Downloads\diabetes-platform-key.pem" ec2-user@YOUR-ELASTIC-IP
```

Keep the private key secure. Never commit it to Git.

## 4. Prepare the environment

Run on EC2:

``` bash
cd ~/diabetes-risk-platform
source .venv/bin/activate
python --version
python -m pip check
```

Expected Python version is 3.11.x and `pip check` should report no
broken requirements.

If the virtual environment does not exist:

``` bash
cd ~/diabetes-risk-platform
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-cache-dir -r requirements.txt
```

Verify the data and model files:

``` bash
ls -lh data/raw/diabetes_prediction_dataset.csv
ls -lh models/diabetes_risk_model.joblib
```

Restore any missing file from the project's approved source before
starting the services.

## 5. Start the DataOps scheduler --- SSH Terminal 1

Connect in the first SSH terminal and run:

``` bash
cd ~/diabetes-risk-platform
source .venv/bin/activate
python -m src.scheduler
```

The scheduler runs the pipeline immediately and then every two minutes.
It performs preprocessing and EDA and writes execution details under
`logs/`.

Keep this terminal open.

Useful monitoring commands from another terminal:

``` bash
tail -f ~/diabetes-risk-platform/logs/pipeline.log
tail -5 ~/diabetes-risk-platform/logs/pipeline_history.jsonl
cat ~/diabetes-risk-platform/logs/pipeline_summary.json
```

Stop the scheduler with `Ctrl+C` in Terminal 1.

## 6. Start FastAPI/Uvicorn --- SSH Terminal 2

Open a second PowerShell window, SSH into EC2, then run:

``` bash
cd ~/diabetes-risk-platform
source .venv/bin/activate
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Keep this terminal open.

Replace `YOUR-ELASTIC-IP` in the following URLs:

  --------------------------------------------------------------------------------------------------------
  Method                  URL                                                      Purpose
  ----------------------- -------------------------------------------------------- -----------------------
  GET                     `http://YOUR-ELASTIC-IP:8000/`                           Application details

  GET                     `http://YOUR-ELASTIC-IP:8000/health`                     Health check

  GET                     `http://YOUR-ELASTIC-IP:8000/pipeline/status`            Latest pipeline status

  GET                     `http://YOUR-ELASTIC-IP:8000/pipeline/history?limit=5`   Recent pipeline history

  POST                    `http://YOUR-ELASTIC-IP:8000/predict?threshold=0.30`     Model prediction

  GET                     `http://YOUR-ELASTIC-IP:8000/docs`                       Swagger UI
  --------------------------------------------------------------------------------------------------------

Successful GET requests should return HTTP `200`. Invalid prediction
input should return HTTP `422`.

### Example prediction request

Use Postman or another API client:

-   Method: `POST`
-   URL: `http://YOUR-ELASTIC-IP:8000/predict?threshold=0.30`
-   Header: `Content-Type: application/json`

Request body:

``` json
{
  "gender": "Male",
  "age": 60,
  "hypertension": 1,
  "heart_disease": 0,
  "smoking_history": "never",
  "bmi": 32.5,
  "HbA1c_level": 8.2,
  "blood_glucose_level": 200
}
```

The response includes the prediction, estimated risk probability,
threshold, risk category and disclaimer. Results depend on the deployed
model. This experimental output is not a medical diagnosis.

Stop Uvicorn with `Ctrl+C` in Terminal 2.

## 7. Start Streamlit --- SSH Terminal 3

Open a third SSH terminal, connect to EC2, then run:

``` bash
cd ~/diabetes-risk-platform
source .venv/bin/activate
streamlit run dashboard/app.py \
  --server.address 0.0.0.0 \
  --server.port 8501
```

Keep this terminal open. Open the dashboard:

``` text
http://YOUR-ELASTIC-IP:8501
```

The dashboard displays available pipeline monitoring information and EDA
charts, including execution status/history, dataset statistics and
visual analysis outputs.

Stop Streamlit with `Ctrl+C` in Terminal 3.

## 8. Verify all services --- SSH Terminal 4

Open another SSH session and run:

``` bash
pgrep -af "src.scheduler|uvicorn|streamlit"
```

Look for processes corresponding to:

-   `python -m src.scheduler`
-   `uvicorn api.main:app --host 0.0.0.0 --port 8000`
-   `streamlit run dashboard/app.py`

Check RAM and swap:

``` bash
free -h
```

Identify the largest memory consumers:

``` bash
ps aux --sort=-%mem | head -10
```

Check logs and history:

``` bash
tail -20 ~/diabetes-risk-platform/logs/pipeline.log
tail -5 ~/diabetes-risk-platform/logs/pipeline_history.jsonl
cat ~/diabetes-risk-platform/logs/pipeline_summary.json
```

## 9. Recommended startup sequence

1.  Connect to EC2.
2.  Activate the virtual environment.
3.  Check available memory using `free -h`.
4.  Start the scheduler in Terminal 1.
5.  Confirm a pipeline run completes.
6.  Start Uvicorn in Terminal 2.
7.  Verify `/health` and `/docs`.
8.  Start Streamlit in Terminal 3.
9.  Open the dashboard and verify the monitoring data and charts.
10. Check processes, logs and memory from Terminal 4.

These are foreground processes. Keep their SSH sessions open while
demonstrating the application.

## 10. Stop the deployment

Press `Ctrl+C` in each service's own terminal:

  Service     Terminal   Stop action
  ----------- ---------- -------------
  Scheduler   1          `Ctrl+C`
  Uvicorn     2          `Ctrl+C`
  Streamlit   3          `Ctrl+C`

If a terminal is unavailable, identify the process first:

``` bash
pgrep -af "src.scheduler|uvicorn|streamlit"
```

Avoid broad process-kill commands that might stop an unintended service.

## 11. Restart after EC2 stop/start

After stopping and starting the EC2 instance:

1.  Reconnect using the Elastic IP.
2.  Confirm the Elastic IP is still associated with the instance.
3.  Verify the project, `.venv`, dataset and model files.
4.  Activate the virtual environment.
5.  Restart the scheduler, Uvicorn and Streamlit using Sections 5--7.

Foreground processes do not automatically resume after an EC2
stop/start. EBS-backed files normally persist, but verify them before
launching services.

## 12. Troubleshooting

### API or dashboard does not open

-   Confirm the process is running.
-   Confirm the Elastic IP is correct.
-   Check the security group rule for TCP `8000` or `8501` and its
    source IP.
-   Inspect the corresponding terminal for errors.

### Model loading fails

``` bash
ls -lh ~/diabetes-risk-platform/models/diabetes_risk_model.joblib
cd ~/diabetes-risk-platform
source .venv/bin/activate
python -m pip check
```

Restore the model file if it is missing.

### Scheduler is not producing runs

``` bash
pgrep -af "src.scheduler"
tail -30 ~/diabetes-risk-platform/logs/pipeline.log
```

### EC2 becomes slow or unresponsive

``` bash
free -h
ps aux --sort=-%mem | head -10
```

If memory pressure is severe, stop the scheduler first using `Ctrl+C` in
its terminal. Keep only the services needed for the immediate
demonstration. Swap does not make a memory-constrained instance
equivalent to one with more RAM.

## 13. Assignment evidence checklist

Capture screenshots of:

1.  EC2 instance running.
2.  Streamlit dashboard overview.
3.  Dataset summary and EDA charts.
4.  Pipeline execution history with timestamps and statuses.
5.  API root response showing application details.
6.  `/health` response.
7.  `/pipeline/status` response.
8.  `/pipeline/history` response.
9.  Swagger UI at `/docs`.
10. Successful Postman prediction request with HTTP `200`.
11. Invalid-input request with HTTP `422`.
12. Scheduler logs showing recurring successful executions.

Do not include private keys, credentials or secrets in screenshots or
the submission.

## 14. Deployment summary

  Component              Technology          Port / schedule
  ---------------------- ------------------- -----------------
  DataOps scheduler      APScheduler         Every 2 minutes
  REST API               FastAPI + Uvicorn   TCP `8000`
  Monitoring dashboard   Streamlit           TCP `8501`
  SSH administration     OpenSSH             TCP `22`

This deployment is for academic demonstration. The diabetes risk model
is experimental and must not be used for clinical decisions.
