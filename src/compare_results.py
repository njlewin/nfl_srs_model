import pandas as pd
import numpy as np
import os
import re
from statistics import NormalDist
from config import *

WEEK_POST_PATTERN = re.compile(r"week\d{1,2}_prediction_post\.csv")

# Load every weekly post-view prediction file
predictions_list = []
for file in [f for f in os.listdir(PREDICTION_DIR) if WEEK_POST_PATTERN.fullmatch(f)]:
    df_t = pd.read_csv(PREDICTION_DIR + file)
    predictions_list.append(df_t)
predictions = pd.concat(predictions_list, ignore_index=True)

# Attach actual results
past = pd.read_csv(PAST_FILE)
predictions = predictions.merge(
    past[['season', 'week', 'home_team', 'away_team', 'winner', 'actual_margin', 'spread_line']],
    on=['season', 'week', 'home_team', 'away_team'],
).rename(columns={'spread_line': 'betting_margin'})

# Put everything in the home team's perspective.
# actual_margin and betting_margin are already home-perspective (positive = home);
# the model's pred_margin and pred_win_prob are from its predicted winner's side.
pred_home = predictions['pred_winner'] == predictions['home_team']
model_home_margin = np.where(pred_home, predictions['pred_margin'], -predictions['pred_margin'])
model_home_prob = np.where(pred_home, predictions['pred_win_prob'], 1 - predictions['pred_win_prob'])

# The line has no win probability, so treat the home margin as
# Normal(betting_margin, G2G_NOISE), the same noise the model is built on.
betting_home_prob = np.array([1 - NormalDist(m, G2G_NOISE).cdf(0) for m in predictions['betting_margin']])

# Home result: 1 = home won, 0 = home lost, 0.5 = tie
home_outcome = np.sign(predictions['actual_margin']) * 0.5 + 0.5


def evaluate(home_margin, home_prob):
    """Score one predictor. A pick'em (prob exactly 0.5) gets half credit."""
    home_margin = np.asarray(home_margin, dtype=float)
    home_prob = np.asarray(home_prob, dtype=float)
    pick_score = np.where(home_prob == 0.5, 0.5, (home_prob > 0.5) == (home_outcome > 0.5))
    pick_score = np.where(home_outcome == 0.5, 0.5, pick_score)  # ties: half credit either way
    return {
        'games': len(home_margin),
        'correct': pick_score.sum(),
        'accuracy': pick_score.mean(),
        'probability_rmse': np.sqrt(np.mean((home_outcome - home_prob) ** 2)),
        'margin_rmse': np.sqrt(np.mean((predictions['actual_margin'] - home_margin) ** 2)),
    }


results = pd.DataFrame({
    'SRS model': evaluate(model_home_margin, model_home_prob),
    'Betting line': evaluate(predictions['betting_margin'], betting_home_prob),
})

agree = ((model_home_prob > 0.5) == (betting_home_prob > 0.5)).sum()

for name, r in results.items():
    print(f"\n{name}")
    print(f"  Games: {r['games']:.0f}")
    print(f"  Correct picks: {r['correct']:g} ({r['accuracy']:.1%})")
    print(f"  Probability RMSE: {r['probability_rmse']:.4f}")
    print(f"  Margin RMSE: {r['margin_rmse']:.2f}")
print(f"\nModel and line picked the same winner in {agree} of {len(predictions)} games")

