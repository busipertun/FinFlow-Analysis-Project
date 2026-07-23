import pandas as pd

# Load dataset
try:
    df = pd.read_csv('data/finflow_users.csv')
except FileNotFoundError:
    raise SystemExit("ERROR: Could not find 'data/finflow_users.csv'. "
                     "Ensure the dataset is placed in the data/ subdirectory "
                     "relative to milestone_01.py.")

n = len(df)

# ============================================
# PART 1: SAMPLE SPACES & BASIC PROBABILITY
# ============================================

# Sample space for premium_user (binary outcome)
sample_space_premium = set(df['premium_user'].unique())  # {0, 1}

# P(premium_user = 1)
p_premium = (df['premium_user'] == 1).mean()

# P(score_views >= 5)
p_high_engagement = (df['score_views'] >= 5).mean()

# P(risk_profile = 'aggressive')
p_aggressive = (df['risk_profile'] == 'aggressive').mean()

# Joint probability P(score_views >= 5 AND premium_user = 1)
p_joint = ((df['score_views'] >= 5) & (df['premium_user'] == 1)).mean()

# ============================================
# PART 2: CONDITIONAL PROBABILITY & BAYES
# ============================================

# P(premium = 1 | score_views >= 3)
engaged = df[df['score_views'] >= 3]
p_premium_given_engaged = (engaged['premium_user'] == 1).mean()

# P(score_views >= 3 | premium = 1)
premium = df[df['premium_user'] == 1]
p_engaged_given_premium = (premium['score_views'] >= 3).mean()

# P(score_views >= 3)
p_engaged = (df['score_views'] >= 3).mean()

# Verify Bayes' theorem
bayes_check = (p_engaged_given_premium * p_premium) / p_engaged

# Odds ratio
odds_ratio = ((p_premium_given_engaged / (1 - p_premium_given_engaged)) /
              (p_premium / (1 - p_premium)))

# ============================================
# PART 3: RANDOM VARIABLE CLASSIFICATION
# ============================================

classifications = {
    'days_active': {
        'type': 'discrete',
        'support': 'positive integers {1, 2, 3, ...}',
        'distribution': 'Poisson',
        'justification': 'Count of active days over a fixed window, taking non-negative integer values.'
    },
    'score_views': {
        'type': 'discrete',
        'support': 'non-negative integers {0, 1, 2, ...}',
        'distribution': 'Poisson',
        'justification': 'Count of independent events (score views) over fixed period'
    },
    'session_minutes': {
        'type': 'continuous',
        'support': 'non-negative real numbers [0, ∞)',
        'distribution': 'Normal',
        'justification': 'Duration is measured on a continuous scale and can take any real value within an interval.'
    },
    'risk_profile': {
        'type': 'categorical',
        'support': "{'conservative', 'moderate', 'aggressive'}",
        'distribution': 'Categorical (Multinomial)',
        'justification': 'Unordered labels with no inherent numeric value, modelled by category probabilities.'
    },
    'premium_user': {
        'type': 'binary',
        'support': '{0, 1}',
        'distribution': 'Bernoulli',
        'justification': 'Single trial with two mutually exclusive outcomes (premium or not).'
    }
}

# Validation checks (do not modify)
assert 0 <= p_premium <= 1, "P(premium) must be between 0 and 1"
assert 0 <= p_high_engagement <= 1, "P(high engagement) must be between 0 and 1"
assert 0 <= p_aggressive <= 1, "P(aggressive) must be between 0 and 1"
assert 0 <= p_joint <= 1, "Joint probability must be between 0 and 1"
assert abs(p_premium_given_engaged - bayes_check) < 0.01, "Bayes' theorem verification failed"
assert odds_ratio > 0, "Odds ratio must be positive"
assert all(classifications[var]['type'] for var in classifications), "All variables must be classified"

# ============================================
# BUSINESS INTERPRETATION
# ============================================

print("="*70)
print("PART 1: BASIC PROBABILITIES")
print("="*70)
print(f"P(premium user): {p_premium:.1%}")
print(f"  → Interpretation: About {p_premium:.1%} of users convert to premium, the base conversion rate.")
print(f"\nP(high engagement): {p_high_engagement:.1%}")
print(f"  → Interpretation: {p_high_engagement:.1%} of users are highly engaged (≥5 score views).")
print(f"\nP(aggressive risk profile): {p_aggressive:.1%}")
print(f"  → Interpretation: {p_aggressive:.1%} of users self-select an aggressive risk profile.")
print(f"\nJoint probability (high engagement AND premium): {p_joint:.1%}")
print(f"  → Interpretation: {p_joint:.1%} of all users are both highly engaged and premium subscribers.")

print("\n" + "="*70)
print("PART 2: CONDITIONAL PROBABILITY & BAYES")
print("="*70)
print(f"P(premium | engaged): {p_premium_given_engaged:.1%}")
print(f"P(engaged | premium): {p_engaged_given_premium:.1%}")
print(f"\nBayes' theorem verification: {bayes_check:.3f} ≈ {p_premium_given_engaged:.3f} ✓")
print(f"\nOdds ratio: {odds_ratio:.2f}x")
print(f"  → Interpretation: Engaged users (≥3 score views) have {odds_ratio:.2f}x the odds "
      f"of converting versus the baseline; driving score views is a strong lever for "
      f"conversion and should be optimized via onboarding nudges and feature prompts.")

print("\n" + "="*70)
print("PART 3: VARIABLE CLASSIFICATION")
print("="*70)
print(f"{'Variable':<20} {'Type':<15} {'Distribution':<15} {'Support'}")
print("-"*70)
for var, props in classifications.items():
    print(f"{var:<20} {props['type']:<15} {props['distribution']:<15} {props['support']}")
print("="*70)

# Critical thinking question
print("\n❓ Why is score_views discrete but session_minutes continuous?")
print("   → Answer: score_views is a countable tally of events that can only take "
      "non-negative integer values (you cannot view 2.5 scores), whereas session_minutes "
      "is a measurement of time on a continuous scale that can take any real value within "
      "an interval (e.g., 14.63 minutes), so it admits infinitely fine gradations.")
