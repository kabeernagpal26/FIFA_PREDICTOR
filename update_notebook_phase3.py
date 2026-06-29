import nbformat as nbf

# Load the existing notebook
with open('Real_Data_EDA_and_Validation.ipynb', 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

def md(text):
    return nbf.v4.new_markdown_cell(text)

def code(text):
    return nbf.v4.new_code_cell(text)

# Add Phase 3 markdown
nb.cells.append(md("""# Phase 3: Core Machine Learning Frameworks

In this section, we implement both baseline and advanced classifiers to predict match outcomes, and a regression model to predict the total number of goals scored in a match. We will also forecast the probabilities for the first 10 fixtures of the 2026 World Cup."""))

# A. Classification Comparison
nb.cells.append(md("""## A. Classification (Match Outcome Prediction)

### 1. Baseline Model vs Advanced Model
We will train a Logistic Regression model as our baseline and compare it against the Random Forest Classifier we trained in Phase 2 using Accuracy, Precision, Recall, and Macro F1-Score."""))

nb.cells.append(code("""from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

# Train Logistic Regression Baseline
lr_clf = LogisticRegression(random_state=42, max_iter=1000)
lr_clf.fit(X_train, y_train)

# Predict using Baseline
y_pred_lr = lr_clf.predict(X_test)

# Calculate metrics for Random Forest (Advanced)
rf_prec, rf_rec, rf_f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro')
rf_acc = accuracy_score(y_test, y_pred)

# Calculate metrics for Logistic Regression (Baseline)
lr_prec, lr_rec, lr_f1, _ = precision_recall_fscore_support(y_test, y_pred_lr, average='macro')
lr_acc = accuracy_score(y_test, y_pred_lr)

# Display Comparison
comparison_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)'],
    'Baseline (Logistic Regression)': [lr_acc, lr_prec, lr_rec, lr_f1],
    'Advanced (Random Forest)': [rf_acc, rf_prec, rf_rec, rf_f1]
})

print("Model Performance Comparison (Evaluated on 2022 World Cup):")
display(comparison_df.round(4))
"""))

# 2026 Prediction
nb.cells.append(md("""### 2. Probability Forecasting (2026 World Cup)
We will load `schedule_2026.csv`, process the first 10 group-stage fixtures, and use `.predict_proba()` from our Advanced Classifier to forecast the exact percentages for a Home Win, Away Win, or Draw."""))

nb.cells.append(code("""# Load 2026 schedule and take first 10 matches
schedule_2026 = pd.read_csv('storage/schedule_2026.csv')
top_10_2026 = schedule_2026.head(10).copy()

# Standardize names just like the training data
top_10_2026 = standardize_names(top_10_2026, ['home_team', 'away_team'])

# We need to construct the features for these 10 matches. 
# We'll use the most recent stats (end of 2022) for historical goals and past wins.
current_year = 2026
latest_idx = len(matches) # All historical matches

features_2026 = []
for _, row in top_10_2026.iterrows():
    h_team = row['home_team']
    a_team = row['away_team']
    
    h_goals = get_historical_goals(h_team, latest_idx, current_year)
    a_goals = get_historical_goals(a_team, latest_idx, current_year)
    
    h_wins = get_past_tournament_wins(h_team, current_year)
    a_wins = get_past_tournament_wins(a_team, current_year)
    
    features_2026.append([h_goals, a_goals, h_wins, a_wins])

X_2026 = pd.DataFrame(features_2026, columns=['home_historical_goals', 'away_historical_goals', 'home_past_tournament_wins', 'away_past_tournament_wins'])

# Predict Probabilities
probas = rf_clf.predict_proba(X_2026)

# The classes in rf_clf are [0, 1, 2] -> [Home Win, Away Win, Draw]
# We will format this nicely
prob_df = top_10_2026[['Date', 'home_team', 'away_team']].copy()
prob_df['Home Win %'] = (probas[:, 0] * 100).round(1).astype(str) + '%'
prob_df['Away Win %'] = (probas[:, 1] * 100).round(1).astype(str) + '%'
prob_df['Draw %']     = (probas[:, 2] * 100).round(1).astype(str) + '%'

print("Probability Forecasting for First 10 Fixtures of 2026:")
display(prob_df)
"""))

# B. Regression Framework
nb.cells.append(md("""## B. Regression (Goal Scoring Prediction)

We will train a `RandomForestRegressor` to predict the Total Goals Scored in a match (`home_score` + `away_score`). We evaluate using Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE)."""))

nb.cells.append(code("""from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Create Target Variable for Regression
train_df['Total_Goals'] = train_df['home_score'] + train_df['away_score']
test_df['Total_Goals']  = test_df['home_score'] + test_df['away_score']

y_train_reg = train_df['Total_Goals']
y_test_reg  = test_df['Total_Goals']

# Train Regressor
rf_reg = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
rf_reg.fit(X_train, y_train_reg)

# Predict on 2022
y_pred_reg = rf_reg.predict(X_test)

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
mae = mean_absolute_error(y_test_reg, y_pred_reg)

reg_metrics = pd.DataFrame({
    'Metric': ['Root Mean Squared Error (RMSE)', 'Mean Absolute Error (MAE)'],
    'Value': [rmse, mae]
})

print("Regression Model Performance (Total Goals Prediction):")
display(reg_metrics.round(4))
"""))

# Write back to notebook
with open('Real_Data_EDA_and_Validation.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook updated successfully with Phase 3 sections!")
