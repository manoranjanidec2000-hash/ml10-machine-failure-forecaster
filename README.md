# Workshop Machine Failure Forecaster (ML-10)
1. `pip install -r requirements.txt`
2. `streamlit run app.py`
3. Tests: `python tests.py`
4. Retrain: put the 5 PdM CSV files in `data/`, then `python train.py`

Data: Kaggle "Microsoft Azure Predictive Maintenance" (arnabbiswas1). License shown as Unknown: confirm with mentor.
Assumptions: 24 h horizon, 1 record = 1 operating hour, 2 h per inspection. No temperature or load columns.
AI usage: code was drafted with Claude (AI assistant).
