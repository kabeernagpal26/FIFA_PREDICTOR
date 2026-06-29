import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# Create outputs directory if not exists
os.makedirs('outputs', exist_ok=True)

# 1. Load Data & Standardize Names
matches = pd.read_csv('storage/matches_1930_2022.csv')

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

# Handle match results
def get_result(row):
    if pd.isna(row['home_score']) or pd.isna(row['away_score']): return np.nan
    if row['home_score'] > row['away_score']: return 'home_win'
    elif row['away_score'] > row['home_score']: return 'away_win'
    return 'draw'

matches['result'] = matches.apply(get_result, axis=1)
matches = matches.dropna(subset=['result'])

# 2. Aggregate Historical Statistics
teams = list(set(matches['home_team'].unique()) | set(matches['away_team'].unique()))

stats = []
for team in teams:
    home_games = matches[matches['home_team'] == team]
    away_games = matches[matches['away_team'] == team]
    
    total_matches = len(home_games) + len(away_games)
    if total_matches == 0: continue
    
    goals_scored = home_games['home_score'].sum() + away_games['away_score'].sum()
    goals_conceded = home_games['away_score'].sum() + away_games['home_score'].sum()
    
    wins = len(home_games[home_games['result'] == 'home_win']) + len(away_games[away_games['result'] == 'away_win'])
    draws = len(home_games[home_games['result'] == 'draw']) + len(away_games[away_games['result'] == 'draw'])
    losses = len(home_games[home_games['result'] == 'away_win']) + len(away_games[away_games['result'] == 'home_win'])
    
    stats.append({
        'Team': team,
        'Matches': total_matches,
        'Avg_Goals_Scored': goals_scored / total_matches,
        'Avg_Goals_Conceded': goals_conceded / total_matches,
        'Win_Ratio': wins / total_matches,
        'Draw_Ratio': draws / total_matches,
        'Loss_Ratio': losses / total_matches,
        'Goal_Difference': goals_scored - goals_conceded
    })

df_stats = pd.DataFrame(stats)

# We want to cluster on performance metrics
features = ['Avg_Goals_Scored', 'Avg_Goals_Conceded', 'Win_Ratio', 'Loss_Ratio']
X = df_stats[features]

# 3. Standardize Numerical Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Apply K-Means Clustering (K=3)
kmeans = KMeans(n_clusters=3, random_state=42)
df_stats['Cluster_ID'] = kmeans.fit_predict(X_scaled)

# 5. Assign Human-Readable Labels
# We can determine the "best" cluster by looking at average Win_Ratio per cluster
cluster_perf = df_stats.groupby('Cluster_ID')['Win_Ratio'].mean().sort_values()
# cluster_perf is sorted ascending, so:
underdogs_id = cluster_perf.index[0]
challengers_id = cluster_perf.index[1]
elite_id = cluster_perf.index[2]

cluster_map = {
    underdogs_id: 'Underdogs',
    challengers_id: 'Strong Challengers',
    elite_id: 'Elite Contenders'
}

df_stats['Tier'] = df_stats['Cluster_ID'].map(cluster_map)

# 6. Save results
df_stats.to_csv('outputs/country_clusters.csv', index=False)

# Centroids
centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=features)
centroids['Cluster_ID'] = range(3)
centroids['Tier'] = centroids['Cluster_ID'].map(cluster_map)
centroids.to_csv('outputs/cluster_centroids.csv', index=False)

# Scatter Plot (Win_Ratio vs Avg_Goals_Scored)
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df_stats, x='Avg_Goals_Scored', y='Win_Ratio', hue='Tier', 
                palette={'Elite Contenders': 'gold', 'Strong Challengers': 'blue', 'Underdogs': 'gray'},
                s=100, alpha=0.8)

# Annotate some top teams
top_teams = df_stats.nlargest(10, 'Win_Ratio')
for _, row in top_teams.iterrows():
    plt.text(row['Avg_Goals_Scored'] + 0.02, row['Win_Ratio'], row['Team'], fontsize=9)

plt.title('K-Means Clustering: World Cup Teams (1930-2022)')
plt.xlabel('Average Goals Scored per Match')
plt.ylabel('Historical Win Ratio')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('outputs/clustering_scatter.png')

print("Phase 4 Completed. Results saved to 'outputs/' directory.")
