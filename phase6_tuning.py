import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score

# Create outputs directory
os.makedirs('outputs', exist_ok=True)

# 1. Load Data
matches = pd.read_csv('storage/matches_1930_2022.csv')
world_cups = pd.read_csv('storage/world_cup.csv')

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

# Target encoding
def encode_result(row):
    if pd.isna(row['home_score']) or pd.isna(row['away_score']): return np.nan
    if row['home_score'] > row['away_score']: return 0
    elif row['away_score'] > row['home_score']: return 1
    return 2

matches['Match_Result'] = matches.apply(encode_result, axis=1)
matches = matches.dropna(subset=['Match_Result'])
matches = matches.sort_values(by=['Year', 'Date']).reset_index(drop=True)

# Feature Extraction
def get_historical_goals(team, current_index, current_year):
    past = matches.iloc[:current_index]
    h_goals = past.loc[past['home_team'] == team, 'home_score'].sum()
    a_goals = past.loc[past['away_team'] == team, 'away_score'].sum()
    return h_goals + a_goals

def get_past_tournament_wins(team, current_year):
    past_wcs = world_cups[world_cups['Year'] < current_year]
    return (past_wcs['Champion'] == team).sum()

home_hist_goals, away_hist_goals = [], []
for idx, row in matches.iterrows():
    home_hist_goals.append(get_historical_goals(row['home_team'], idx, row['Year']))
    away_hist_goals.append(get_historical_goals(row['away_team'], idx, row['Year']))
    
matches['home_historical_goals'] = home_hist_goals
matches['away_historical_goals'] = away_hist_goals
matches['home_past_tournament_wins'] = matches.apply(lambda r: get_past_tournament_wins(r['home_team'], r['Year']), axis=1)
matches['away_past_tournament_wins'] = matches.apply(lambda r: get_past_tournament_wins(r['away_team'], r['Year']), axis=1)

features = ['home_historical_goals', 'away_historical_goals', 'home_past_tournament_wins', 'away_past_tournament_wins']

# 2. Train / Test Split
train_df = matches[matches['Year'] <= 2018]
test_df = matches[matches['Year'] == 2022]

X_train = train_df[features]
y_train = train_df['Match_Result']
X_test = test_df[features]
y_test = test_df['Match_Result']

# 3. Baseline RF Classifier (Current implementation)
baseline_rf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
baseline_rf.fit(X_train, y_train)
baseline_preds = baseline_rf.predict(X_test)
baseline_acc = accuracy_score(y_test, baseline_preds)

# 4. Hyperparameter Tuning using RandomizedSearchCV
param_grid = {
    'n_estimators': [100, 200, 300, 400, 500],
    'max_depth': [3, 5, 8, 12, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}

rf = RandomForestClassifier(random_state=42)
rs = RandomizedSearchCV(estimator=rf, param_distributions=param_grid, 
                        n_iter=20, cv=3, scoring='accuracy', random_state=42, n_jobs=-1)
rs.fit(X_train, y_train)

# 5. Evaluate Tuned Model
tuned_rf = rs.best_estimator_
tuned_preds = tuned_rf.predict(X_test)
tuned_acc = accuracy_score(y_test, tuned_preds)

improvement = tuned_acc - baseline_acc

# 6. Save Model and Document Results
joblib.dump(tuned_rf, 'outputs/tuned_rf_classifier.pkl')

report = f"""Hyperparameter Tuning Report
============================
Baseline Accuracy (2022 Set): {baseline_acc:.4f}
Tuned Accuracy (2022 Set):    {tuned_acc:.4f}
Accuracy Improvement:         {improvement:+.4f}

Best Parameter Set Found:
{rs.best_params_}

Best Cross-Validation Score (Accuracy): {rs.best_score_:.4f}

Note: The tuned model is saved in outputs/tuned_rf_classifier.pkl. 
The core pipeline (app.py) remains unaffected to guarantee stability.
"""

with open('outputs/tuning_report.txt', 'w') as f:
    f.write(report)

print("Phase 6 Completed. Model and report saved to 'outputs/' directory.")
print(report)
