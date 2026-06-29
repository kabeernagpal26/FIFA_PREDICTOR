"""
FIFA World Cup 2026 – Match Outcome & Goal Predictor
Streamlit App (Phase 4)

Run:  streamlit run deployment/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# Custom CSS for a more premium look
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    h1, h2, h3 {
        color: #1e3d59;
    }
    .stButton>button {
        background-color: #ff6e40;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #ff521b;
        transform: scale(1.02);
    }
    .metric-container {
        background: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ─── Data Ingestion & Preprocessing ─────────────────────────────────

@st.cache_data
def load_and_preprocess_data():
    # Adjust paths based on where app is run (root vs deployment folder)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    matches_path = os.path.join(base_dir, 'storage', 'matches_1930_2022.csv')
    wc_path = os.path.join(base_dir, 'storage', 'world_cup.csv')
    
    # Fallback if running from root directly
    if not os.path.exists(matches_path):
        matches_path = 'storage/matches_1930_2022.csv'
        wc_path = 'storage/world_cup.csv'

    matches = pd.read_csv(matches_path)
    world_cups = pd.read_csv(wc_path)
    
    # Country Mapping Pipeline
    country_mapping = {
        'USA': 'United States',
        'Korea Republic': 'South Korea',
        'IR Iran': 'Iran',
        "Côte d'Ivoire": "Ivory Coast",
        'West Germany': 'Germany',
        'Soviet Union': 'Russia',
        'Zaire': 'DR Congo',
        'FR Yugoslavia': 'Serbia',
        'Serbia and Montenegro': 'Serbia',
        'Yugoslavia': 'Serbia',
        'Czechoslovakia': 'Czechia',
        'Czech Republic': 'Czechia',
        'Dutch East Indies': 'Indonesia'
    }
    
    matches['home_team'] = matches['home_team'].replace(country_mapping).str.strip()
    matches['away_team'] = matches['away_team'].replace(country_mapping).str.strip()
    world_cups['Champion'] = world_cups['Champion'].replace(country_mapping).str.strip()
    
    # Sort chronologically
    matches = matches.sort_values(by=['Year', 'Date']).reset_index(drop=True)
    
    return matches, world_cups

# ─── Feature Engineering & Model Training ─────────────────────────

@st.cache_resource
def train_models():
    matches, world_cups = load_and_preprocess_data()
    
    # Target Encoding for Classification
    def encode_result(row):
        if pd.isna(row['home_score']) or pd.isna(row['away_score']):
            return np.nan
        if row['home_score'] > row['away_score']: return 0
        elif row['away_score'] > row['home_score']: return 1
        else: return 2
    
    matches['Match_Result'] = matches.apply(encode_result, axis=1)
    matches['Total_Goals'] = matches['home_score'] + matches['away_score']
    matches = matches.dropna(subset=['Match_Result'])
    
    # Feature Extraction logic
    def get_historical_goals(team, current_index, current_year):
        past = matches.iloc[:current_index]
        h_goals = past.loc[past['home_team'] == team, 'home_score'].sum()
        a_goals = past.loc[past['away_team'] == team, 'away_score'].sum()
        return h_goals + a_goals

    def get_past_tournament_wins(team, current_year):
        past_wcs = world_cups[world_cups['Year'] < current_year]
        return (past_wcs['Champion'] == team).sum()
    
    # Precompute features for the historical dataset
    home_hist_goals, away_hist_goals = [], []
    for idx, row in matches.iterrows():
        home_hist_goals.append(get_historical_goals(row['home_team'], idx, row['Year']))
        away_hist_goals.append(get_historical_goals(row['away_team'], idx, row['Year']))
        
    matches['home_historical_goals'] = home_hist_goals
    matches['away_historical_goals'] = away_hist_goals
    matches['home_past_tournament_wins'] = matches.apply(lambda r: get_past_tournament_wins(r['home_team'], r['Year']), axis=1)
    matches['away_past_tournament_wins'] = matches.apply(lambda r: get_past_tournament_wins(r['away_team'], r['Year']), axis=1)
    
    # Filter columns for training
    features = ['home_historical_goals', 'away_historical_goals', 'home_past_tournament_wins', 'away_past_tournament_wins']
    X = matches[features]
    y_clf = matches['Match_Result']
    y_reg = matches['Total_Goals']
    
    # Train Models (Using 1930-2022 to maximize data for future predictions)
    clf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
    clf.fit(X, y_clf)
    
    reg = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
    reg.fit(X, y_reg)
    
    # Precalculate current stats (as of end of 2022) for fast 2026 inference
    latest_idx = len(matches)
    current_year = 2026
    
    all_teams = sorted(list(set(matches['home_team'].unique()) | set(matches['away_team'].unique())))
    
    team_stats = {}
    for team in all_teams:
        team_stats[team] = {
            'goals': get_historical_goals(team, latest_idx, current_year),
            'wins': get_past_tournament_wins(team, current_year)
        }
        
    return clf, reg, team_stats, all_teams

# ─── Streamlit UI ─────────────────────────────────────────────────

st.set_page_config(page_title="FIFA WC 2026 Predictor", page_icon="🏆", layout="centered")

st.markdown("<h1 style='text-align: center;'> FIFA World Cup 2026 – Advanced Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666;'>Powered by Random Forest Ensembles & Historical Real-World Data (1930-2022)</p>", unsafe_allow_html=True)

with st.spinner("Loading models and historical dataset..."):
    clf, reg, team_stats, TEAMS = train_models()

st.markdown("---")
st.subheader("🛠️ Configure Matchup")

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("🏠 Home Team", TEAMS, index=TEAMS.index("Argentina") if "Argentina" in TEAMS else 0)
with col2:
    away_teams = [t for t in TEAMS if t != home_team]
    away_team  = st.selectbox("✈️ Away Team", away_teams, index=away_teams.index("France") if "France" in away_teams else 1)

if st.button("⚽ Predict Match Outcome", use_container_width=True):
    # Retrieve current stats
    h_goals = team_stats[home_team]['goals']
    a_goals = team_stats[away_team]['goals']
    h_wins = team_stats[home_team]['wins']
    a_wins = team_stats[away_team]['wins']
    
    X_input = pd.DataFrame([[h_goals, a_goals, h_wins, a_wins]], 
                           columns=['home_historical_goals', 'away_historical_goals', 
                                    'home_past_tournament_wins', 'away_past_tournament_wins'])
    
    # Predict Classification
    proba = clf.predict_proba(X_input)[0]
    home_win_pct = round(proba[0]*100, 1)
    away_win_pct = round(proba[1]*100, 1)
    draw_pct     = round(proba[2]*100, 1)
    
    # Predict Regression
    expected_goals = reg.predict(X_input)[0]
    
    st.markdown("---")
    st.markdown(f"<h2 style='text-align: center;'>📊 {home_team} vs {away_team}</h2>", unsafe_allow_html=True)
    
    # Metrics
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='metric-container'><h3>🏠 {home_team} Win</h3><h2 style='color:#2196F3'>{home_win_pct}%</h2></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-container'><h3>🤝 Draw</h3><h2 style='color:#FF9800'>{draw_pct}%</h2></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-container'><h3>✈️ {away_team} Win</h3><h2 style='color:#F44336'>{away_win_pct}%</h2></div>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    c_goal1, c_goal2, c_goal3 = st.columns([1,2,1])
    with c_goal2:
        st.markdown(f"<div class='metric-container' style='background:#e8f4f8'><h3>🥅 Expected Total Goals</h3><h2 style='color:#0d47a1'>{expected_goals:.2f}</h2></div>", unsafe_allow_html=True)
    
    # Most likely outcome logic
    outcomes = [(home_win_pct, f"🏠 {home_team} Win"), (draw_pct, "🤝 Draw"), (away_win_pct, f"✈️ {away_team} Win")]
    best_outcome = max(outcomes, key=lambda x: x[0])
    st.success(f"**Verdict:** The most likely outcome is a **{best_outcome[1]}** ({best_outcome[0]}%). Expecting approximately **{round(expected_goals)}** goals in total.")
    
    # Chart
    fig, ax = plt.subplots(figsize=(7,4))
    bars = ax.bar([f'{home_team}\nWin', 'Draw', f'{away_team}\nWin'],
                  [home_win_pct, draw_pct, away_win_pct],
                  color=['#2196F3','#FF9800','#F44336'], edgecolor='black')
    
    ax.set_ylabel('Probability (%)', fontsize=12)
    ax.set_title('Match Outcome Probabilities', fontsize=14, pad=15)
    ax.set_ylim(0, max([home_win_pct, draw_pct, away_win_pct]) + 15)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 2, f'{yval}%', ha='center', fontweight='bold', fontsize=11)
        
    st.pyplot(fig)
    
    # Phase 5: Team Insights & Historical Statistics (Bonus Feature)
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        clusters_path = os.path.join(base_dir, 'outputs', 'country_clusters.csv')
        if not os.path.exists(clusters_path):
            clusters_path = 'outputs/country_clusters.csv'
            
        if os.path.exists(clusters_path):
            clusters_df = pd.read_csv(clusters_path)
            
            with st.expander("🔍 Team Insights & Historical Statistics"):
                st.markdown("Discover the clustering tier and historical performance of each team, powered by K-Means unsupervised learning.")
                
                h_stats = clusters_df[clusters_df['Team'] == home_team]
                a_stats = clusters_df[clusters_df['Team'] == away_team]
                
                i_col1, i_col2 = st.columns(2)
                
                with i_col1:
                    st.markdown(f"**{home_team}**")
                    if not h_stats.empty:
                        st.markdown(f"- **Tier:** `{h_stats.iloc[0]['Tier']}`")
                        st.markdown(f"- **Win Ratio:** {h_stats.iloc[0]['Win_Ratio']:.2%}")
                        st.markdown(f"- **Historical Goal Diff:** {h_stats.iloc[0]['Goal_Difference']}")
                    else:
                        st.write("Insufficient historical data for clustering.")
                        
                with i_col2:
                    st.markdown(f"**{away_team}**")
                    if not a_stats.empty:
                        st.markdown(f"- **Tier:** `{a_stats.iloc[0]['Tier']}`")
                        st.markdown(f"- **Win Ratio:** {a_stats.iloc[0]['Win_Ratio']:.2%}")
                        st.markdown(f"- **Historical Goal Diff:** {a_stats.iloc[0]['Goal_Difference']}")
                    else:
                        st.write("Insufficient historical data for clustering.")
    except Exception as e:
        pass

st.markdown("---")
st.caption("Built with ❤️ using scikit-learn + Streamlit | FIFA WC 2026 Prediction Project | Real Data Edition")