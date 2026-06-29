"""
FIFA World Cup 2026 – Match Outcome Predictor
Streamlit App (Bonus Deliverable)

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# ─── Synthetic Training Data (replace with real CSV if available) ─
np.random.seed(42)
TEAMS = [
    'Brazil','Germany','Italy','Argentina','France',
    'Spain','England','Netherlands','Uruguay','Portugal',
    'Belgium','Croatia','Mexico','United States','South Korea',
    'Japan','Australia','Senegal','Morocco','Ghana',
    'Poland','Denmark','Switzerland','Sweden','Canada',
    'Ecuador','Saudi Arabia','Cameroon','Nigeria','Ivory Coast',
    'Tunisia','Algeria','Iran','Qatar','Serbia',
]

YEARS = list(range(1930, 2023, 4))

def build_dataset():
    rows = []
    for year in YEARS:
        for _ in range(60):
            home, away = np.random.choice(TEAMS, 2, replace=False)
            hg, ag = np.random.poisson(1.4), np.random.poisson(1.1)
            result = 0 if hg > ag else (1 if ag > hg else 2)
            rows.append({'Year': year, 'Home': home, 'Away': away,
                         'HG': hg, 'AG': ag, 'Result': result})
    return pd.DataFrame(rows)

def compute_stats(df):
    win_rate, goal_diff = {}, {}
    for team in TEAMS:
        hdf = df[df['Home'] == team]
        adf = df[df['Away'] == team]
        wins  = (hdf['Result'] == 0).sum() + (adf['Result'] == 1).sum()
        total = len(hdf) + len(adf)
        win_rate[team] = wins / total if total else 0.33
        hd = (hdf['HG'] - hdf['AG']).sum() + (adf['AG'] - adf['HG']).sum()
        goal_diff[team] = hd / total if total else 0.0
    return win_rate, goal_diff

def make_features(home, away, wr, gd):
    h_wr = wr.get(home, 0.33); a_wr = wr.get(away, 0.33)
    h_gd = gd.get(home, 0.0);  a_gd = gd.get(away, 0.0)
    return [[h_wr, a_wr, h_gd, a_gd, h_wr-a_wr, h_gd-a_gd]]

@st.cache_resource
def train_model():
    df = build_dataset()
    wr, gd = compute_stats(df)
    X, y = [], []
    for _, row in df.iterrows():
        X.append(make_features(row['Home'], row['Away'], wr, gd)[0])
        y.append(row['Result'])
    clf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
    clf.fit(X, y)
    return clf, wr, gd

# ─── Streamlit UI ─────────────────────────────────────────────────
st.set_page_config(page_title="FIFA WC 2026 Predictor", page_icon="⚽", layout="centered")
st.title("🏆 FIFA World Cup 2026 – Match Predictor")
st.markdown("Select two teams to predict the match outcome probabilities.")

clf, wr, gd = train_model()

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("🏠 Home Team", TEAMS, index=0)
with col2:
    away_teams = [t for t in TEAMS if t != home_team]
    away_team  = st.selectbox("✈️ Away Team", away_teams, index=4)

if st.button("⚽ Predict Match Outcome", use_container_width=True):
    X_input = make_features(home_team, away_team, wr, gd)
    proba   = clf.predict_proba(X_input)[0]

    home_win = round(proba[0]*100, 1)
    away_win = round(proba[1]*100, 1)
    draw     = round(proba[2]*100, 1)

    st.markdown("---")
    st.subheader(f"📊 {home_team}  vs  {away_team}")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"🏠 {home_team} Win", f"{home_win}%")
    c2.metric("🤝 Draw",             f"{draw}%")
    c3.metric(f"✈️ {away_team} Win",  f"{away_win}%")

    best = max([(home_win, f"🏠 {home_team}"), (draw, "🤝 Draw"), (away_win, f"✈️ {away_team}")])
    st.success(f"*Most likely outcome: {best[1]}* ({best[0]}%)")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5,3))
    ax.bar([f'{home_team}\nWin', 'Draw', f'{away_team}\nWin'],
           [home_win, draw, away_win],
           color=['#2196F3','#FF9800','#F44336'])
    ax.set_ylabel('Probability (%)')
    ax.set_title('Match Outcome Probabilities')
    ax.set_ylim(0, 100)
    for i, v in enumerate([home_win, draw, away_win]):
        ax.text(i, v+1, f'{v}%', ha='center', fontweight='bold')
    st.pyplot(fig)

st.markdown("---")
st.caption("Built with ❤️ using scikit-learn + Streamlit | FIFA WC 2026 Prediction Project")