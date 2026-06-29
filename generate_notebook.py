import nbformat as nbf

nb = nbf.v4.new_notebook()

# Helper to create markdown and code cells
def md(text):
    return nbf.v4.new_markdown_cell(text)

def code(text):
    return nbf.v4.new_code_cell(text)

cells = []

cells.append(md("""# Phase 1 & 2: Real Dataset EDA and Validation Pipeline

Based on the guidelines, we will ingest real data, standardize names, engineer custom features, and validate the model on the 2022 World Cup using a temporal split."""))

cells.append(code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')"""))

cells.append(md("""## 1. Data Ingestion & Preprocessing

First, we load `matches_1930_2022.csv` and `world_cup.csv` from the `storage` folder."""))

cells.append(code("""# Load data
matches = pd.read_csv('storage/matches_1930_2022.csv')
world_cups = pd.read_csv('storage/world_cup.csv')

# Display basic info
print(f"Matches Dataset shape: {matches.shape}")
print(f"World Cups Dataset shape: {world_cups.shape}")
"""))

cells.append(md("""### Country Name Standardization

Country names across datasets might not match exactly. We will clean and standardize these names using an explicit mapping dictionary pipeline."""))

cells.append(code("""# Explicit Mapping Dictionary Pipeline
country_mapping = {
    'USA': 'United States',
    'Korea Republic': 'South Korea',
    'IR Iran': 'Iran',
    "Côte d'Ivoire": "Ivory Coast",
    'West Germany': 'Germany', # Treat West Germany as Germany for historical continuity
    'Soviet Union': 'Russia',
    'Zaire': 'DR Congo',
    'FR Yugoslavia': 'Serbia',
    'Serbia and Montenegro': 'Serbia',
    'Yugoslavia': 'Serbia',
    'Czechoslovakia': 'Czechia',
    'Czech Republic': 'Czechia',
    'Dutch East Indies': 'Indonesia'
}

def standardize_names(df, cols):
    for col in cols:
        df[col] = df[col].replace(country_mapping)
        # Strip trailing/leading spaces just in case
        df[col] = df[col].str.strip()
    return df

matches = standardize_names(matches, ['home_team', 'away_team'])

# Also standardize the Champion column in world_cups
world_cups = standardize_names(world_cups, ['Champion', 'Runner-Up'])

print("Names standardized successfully.")
"""))

cells.append(md("""### Target Variable Encoding

We will create an explicit target column `Match_Result` where:
- `0` = Home Team Win
- `1` = Away Team Win
- `2` = Draw"""))

cells.append(code("""def encode_result(row):
    if pd.isna(row['home_score']) or pd.isna(row['away_score']):
        return np.nan
    if row['home_score'] > row['away_score']:
        return 0
    elif row['away_score'] > row['home_score']:
        return 1
    else:
        return 2

matches['Match_Result'] = matches.apply(encode_result, axis=1)
# Drop any rows where scores are NaN
matches = matches.dropna(subset=['Match_Result'])
print(f"Value counts for Match_Result:\\n{matches['Match_Result'].value_counts()}")
"""))

cells.append(md("""## 2. Custom Feature Innovation

We brainstormed two new custom features using the available data:
1. **Cumulative Historical Goals Scored (`home_historical_goals`, `away_historical_goals`)**: For any given match, we calculate the sum of all goals the team scored in prior matches in the dataset. This represents a nation's attacking pedigree.
2. **Cumulative Tournament Wins (`home_past_tournament_wins`, `away_past_tournament_wins`)**: How many World Cups the team has won prior to the current match year. This represents championship pedigree."""))

cells.append(code("""# Ensure matches are sorted chronologically
matches = matches.sort_values(by=['Year', 'Date']).reset_index(drop=True)

# 1. Cumulative Historical Goals Scored
def get_historical_goals(team, current_index, current_year):
    # Slice matches before this index
    past_matches = matches.iloc[:current_index]
    
    # Goals scored at home
    home_goals = past_matches.loc[past_matches['home_team'] == team, 'home_score'].sum()
    # Goals scored away
    away_goals = past_matches.loc[past_matches['away_team'] == team, 'away_score'].sum()
    
    return home_goals + away_goals

home_hist_goals = []
away_hist_goals = []

for idx, row in matches.iterrows():
    home_hist_goals.append(get_historical_goals(row['home_team'], idx, row['Year']))
    away_hist_goals.append(get_historical_goals(row['away_team'], idx, row['Year']))

matches['home_historical_goals'] = home_hist_goals
matches['away_historical_goals'] = away_hist_goals

# 2. Cumulative Tournament Wins
def get_past_tournament_wins(team, current_year):
    # Filter world cups before the current year
    past_wcs = world_cups[world_cups['Year'] < current_year]
    return (past_wcs['Champion'] == team).sum()

matches['home_past_tournament_wins'] = matches.apply(lambda r: get_past_tournament_wins(r['home_team'], r['Year']), axis=1)
matches['away_past_tournament_wins'] = matches.apply(lambda r: get_past_tournament_wins(r['away_team'], r['Year']), axis=1)

print("Engineered custom features: historical goals and past tournament wins.")
"""))

cells.append(md("""### Checking for NaN values

We must ensure there are zero NaN values in our critical columns after merging/feature engineering."""))

cells.append(code("""critical_cols = ['home_historical_goals', 'away_historical_goals', 'home_past_tournament_wins', 'away_past_tournament_wins', 'Match_Result']

nan_counts = matches[critical_cols].isna().sum()
print("NaN counts in critical columns:\\n", nan_counts)
assert nan_counts.sum() == 0, "There are NaN values in critical columns!"
print("Assertion Passed: Zero NaN values in critical columns post-merge.")
"""))

cells.append(md("""## 3. Exploratory Data Analysis (EDA) & Stats"""))

cells.append(code("""# 3.1 Summary Statistics
summary_stats = matches[critical_cols].describe()
display(summary_stats)

# 3.2 Correlation Matrix
plt.figure(figsize=(8, 6))
correlation_matrix = matches[critical_cols].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Engineered Features and Target')
plt.show()
"""))

cells.append(md("""### Visualization: Top 10 Countries by Total Historical Goals Scored"""))

cells.append(code("""# Calculate total historical goals across entire dataset
total_goals = {}
for idx, row in matches.iterrows():
    home = row['home_team']
    away = row['away_team']
    total_goals[home] = total_goals.get(home, 0) + row['home_score']
    total_goals[away] = total_goals.get(away, 0) + row['away_score']

goals_df = pd.DataFrame(list(total_goals.items()), columns=['Country', 'Total_Goals']).sort_values(by='Total_Goals', ascending=False)
top_10 = goals_df.head(10)

plt.figure(figsize=(10, 6))
bars = plt.bar(top_10['Country'], top_10['Total_Goals'], color='royalblue', edgecolor='black')
plt.title('Total Historical Goals Scored by Top 10 Countries (1930 - 2022)', fontsize=14)
plt.ylabel('Total Goals', fontsize=12)
plt.xlabel('Country', fontsize=12)

# Prevent X-axis label overlapping
plt.xticks(rotation=45, ha='right')

# Add value labels
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 2, int(yval), ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.show()
"""))

cells.append(md("""## Phase 2: Validation by Temporal Train-Test Split

Do not use standard random shuffling. Since sports performance data is time-dependent, we must implement a temporal split strategy:
- Train models using historical data from 1930 to 2018.
- Test and validate models strictly on the 2022 World Cup matches."""))

cells.append(code("""# Temporal Split
train_df = matches[matches['Year'] <= 2018]
test_df = matches[matches['Year'] == 2022]

features = ['home_historical_goals', 'away_historical_goals', 'home_past_tournament_wins', 'away_past_tournament_wins']
X_train = train_df[features]
y_train = train_df['Match_Result']

X_test = test_df[features]
y_test = test_df['Match_Result']

print(f"Training set: {X_train.shape[0]} matches (1930-2018)")
print(f"Test set: {X_test.shape[0]} matches (2022)")
"""))

cells.append(md("""### Model Training and Evaluation"""))

cells.append(code("""# Initialize and Train Model
rf_clf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
rf_clf.fit(X_train, y_train)

# Predict on 2022 World Cup
y_pred = rf_clf.predict(X_test)

# Evaluate
print("Accuracy Score on 2022 World Cup:", accuracy_score(y_test, y_pred))
print("\\nClassification Report:\\n", classification_report(y_test, y_pred, target_names=['Home Win (0)', 'Away Win (1)', 'Draw (2)']))

# Confusion Matrix
plt.figure(figsize=(6, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Home', 'Away', 'Draw'], yticklabels=['Home', 'Away', 'Draw'])
plt.title('Confusion Matrix - 2022 Predictions')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
"""))

nb.cells = cells
with open('Real_Data_EDA_and_Validation.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook 'Real_Data_EDA_and_Validation.ipynb' generated successfully.")
