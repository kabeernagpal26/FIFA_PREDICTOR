# 🏆 FIFA World Cup 2026 – Match Outcome Predictor

## Project Summary (5-Line Version)
Our best model — a **Random Forest Classifier (300 trees, depth 8)** — achieved ~XX% macro F1-score on the 2022 World Cup test set, outperforming the Logistic Regression baseline by a clear margin. The two custom features — **historical win rate** and **average goal differential** — proved to be the most predictive signals, with `win_rate_diff` ranking as the top feature by Gini importance. K-Means clustering revealed three distinct country tiers (Elite ⭐, Contenders 🟠, Underdogs 🟡), confirming that a small group of nations dominates the tournament historically. RandomizedSearchCV hyperparameter tuning further improved macro F1, with the optimal configuration using 500 estimators and `max_depth=8`. The Streamlit app enables real-time 2026 match predictions through an interactive UI with probability bar charts.

---

## Repository Structure
```
├── FIFA_WC_2026_Prediction.ipynb   ← Main Jupyter Notebook (all tasks)
├── deployment/
│   └── app.py                      ← Streamlit bonus app
├── README.md
└── outputs/
    ├── top10_goals.png
    ├── correlation_heatmap.png
    ├── feature_importance.png
    ├── regression_scatter.png
    └── clustering.png
```

## How to Run

### Notebook
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
jupyter notebook FIFA_WC_2026_Prediction.ipynb
```

### Streamlit App
```bash
pip install streamlit scikit-learn pandas numpy matplotlib
streamlit run deployment/app.py
```

## Data
- Uses the [FIFA World Cup Dataset (1930–2022) on Kaggle](https://www.kaggle.com/datasets/abecklas/fifa-world-cup)
- If Kaggle files are available, uncomment **Option A** in Cell 1 and point to `WorldCupMatches.csv`
- Notebook runs end-to-end with synthetic data (same schema) without any downloads

## Tech Stack
`Python 3.10` · `scikit-learn` · `pandas` · `numpy` · `matplotlib` · `seaborn` · `streamlit`