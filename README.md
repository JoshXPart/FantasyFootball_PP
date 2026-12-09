# Fantasy Football Point Prediction
Authors: Yannik Alinyoh, Joshua Partridge | Data Mining, Fall 2026

Predicts weekly PPR fantasy points for QB, RB, WR, and TE using nflverse data.

## Setup
pip install -r requirements.txt

## Run
1. python fantasy_model.py     (full pipeline, a few minutes; writes results/)
2. python error_analysis.py    (error breakdown from results/predictions_2025.csv)
3. streamlit run dashboard.py  (interactive dashboard; reads results/)

## Files
- fantasy_model.py   - data, features, models, intervals, evaluation, SHAP
- error_analysis.py  - errors by tier, experience, season phase, boom/bust
- dashboard.py       - Streamlit dashboard
- results/           - saved predictions and metrics

Demo video: <paste link>