import pandas as pd
import numpy as np
from scipy import stats

try:
    df = pd.read_csv('data/finflow_users.csv')
except FileNotFoundError:
    raise SystemExit("ERROR: Could not find 'data/finflow_users.csv'. "
                     "Ensure the dataset is placed in the data/ subdirectory "
                     "relative to milestone_02.py.")

session_minutes = df['session_minutes'].values
score_views = df['score_views'].values

# ============================================
# PART 1: MOMENTS & SHAPE ANALYSIS
# ============================================

mean_minutes = np.mean(session_minutes)
variance_minutes = np.var(session_minutes, ddof=1)
skewness_minutes = stats.skew(session_minutes, bias=False)
kurtosis_minutes = stats.kurtosis(session_minutes, bias=False)  # excess kurtosis

# ============================================
# PART 2: STANDARD DISTRIBUTIONS
# ============================================

# Poisson MLE for a count variable = sample mean (rate). stats.poisson has no .fit(),
# so the MLE of lambda is simply the mean of the counts.
lambda_poisson = np.mean(score_views)

# Normal MLE: mu = mean, sigma = population std (ddof=0)
mu_normal = np.mean(session_minutes)
sigma_normal = np.std(session_minutes, ddof=0)

# KS test for Poisson fit (discrete -> use CDF of fitted Poisson)
ks_stat_poisson, p_value_poisson = stats.kstest(
    score_views, 'poisson', args=(lambda_poisson,))

# KS test for Normal fit
ks_stat_normal, p_value_normal = stats.kstest(
    session_minutes, 'norm', args=(mu_normal, sigma_normal))

# ============================================
# PART 3: SAMPLING DISTRIBUTIONS & CLT
# ============================================

pop_mean = session_minutes.mean()
pop_std = session_minutes.std(ddof=1)
sample_sizes = [10, 30, 100]
n_reps = 10000

rng = np.random.default_rng(42)

sampling_distributions = {}
for n in sample_sizes:
    # Draw n_reps samples of size n (with replacement) and compute their means
    samples = rng.choice(session_minutes, size=(n_reps, n), replace=True)
    sampling_distributions[n] = samples.mean(axis=1)

empirical_ses = {}
for n, means in sampling_distributions.items():
    empirical_ses[n] = np.std(means, ddof=1)

theoretical_ses = {n: pop_std / np.sqrt(n) for n in sample_sizes}

# Minimum n where sampling distribution of means is approximately Normal (|skew| < 0.5)
min_n_normal = None
sampling_skews = {}
for n in sample_sizes:
    s = stats.skew(sampling_distributions[n], bias=False)
    sampling_skews[n] = s
    if min_n_normal is None and abs(s) < 0.5:
        min_n_normal = n

# ============================================
# VALIDATION CHECKS
# ============================================

assert mean_minutes > 0, "Mean must be positive"
assert variance_minutes > 0, "Variance must be positive"
assert lambda_poisson > 0, "Poisson lambda must be positive"
assert sigma_normal > 0, "Normal sigma must be positive"

for n in sample_sizes:
    assert abs(empirical_ses[n] - theoretical_ses[n]) / theoretical_ses[n] < 0.1, \
        f"SE mismatch for n={n}: empirical={empirical_ses[n]:.2f}, theoretical={theoretical_ses[n]:.2f}"

# ============================================
# RESULTS & INTERPRETATION
# ============================================

skew_dir = "right-skewed" if skewness_minutes > 0 else ("left-skewed" if skewness_minutes < 0 else "symmetric")
kurt_desc = ("heavy-tailed (leptokurtic, more extreme outliers than Normal)" if kurtosis_minutes > 0
             else "light-tailed (platykurtic, fewer extreme outliers than Normal)")

print("SESSION DURATION MOMENTS")
print("="*50)
print(f"Mean:     {mean_minutes:.2f} minutes")
print(f"Variance: {variance_minutes:.2f} (SD = {variance_minutes**0.5:.2f})")
print(f"Skewness: {skewness_minutes:.2f}")
print(f"Kurtosis: {kurtosis_minutes:.2f} (excess)")
print("\nSHAPE INTERPRETATION:")
print(f"  Skewness ({skewness_minutes:.2f}): Distribution is {skew_dir}; most users have "
      f"shorter sessions while a minority of power users have much longer ones.")
print(f"  Kurtosis ({kurtosis_minutes:.2f}): Distribution is {kurt_desc}.")
print(f"\nBUSINESS IMPLICATION:")
print(f"  Because session length is {skew_dir}, the mean overstates the typical user; report "
      f"the median for 'typical' behaviour and segment power users separately for retention strategy.")

print("\n" + "="*60)
print("DISTRIBUTION FITTING RESULTS")
print("="*60)
print(f"{'Distribution':<15} {'Parameter(s)':<25} {'KS Stat':<10} {'p-value':<10}")
print("-"*60)
print(f"Poisson         λ = {lambda_poisson:.2f}{'':<15} {ks_stat_poisson:.3f}    {p_value_poisson:.3f}")
print(f"Normal          μ = {mu_normal:.2f}, σ = {sigma_normal:.2f}   {ks_stat_normal:.3f}    {p_value_normal:.3f}")
print("="*60)
poisson_fit = "poor fit (p < 0.05)" if p_value_poisson < 0.05 else "adequate fit (p >= 0.05)"
normal_fit = "poor fit (p < 0.05)" if p_value_normal < 0.05 else "adequate fit (p >= 0.05)"
print("\nGOODNESS-OF-FIT INTERPRETATION:")
print(f"  Poisson fit: {poisson_fit} for score_views.")
print(f"  Normal fit: {normal_fit} for session_minutes.")
print(f"\nRECOMMENDATION FOR SIMULATION MODELS:")
if p_value_normal >= 0.05:
    print(f"  Use the Normal(μ={mu_normal:.2f}, σ={sigma_normal:.2f}) model for session_minutes simulation.")
else:
    print(f"  The Normal fit is rejected by the KS test; consider a right-skewed model "
          f"(log-normal or gamma) for session_minutes, and Poisson(λ={lambda_poisson:.2f}) "
          f"as a first approximation for score_views.")

print("\n" + "="*60)
print("CLT CONVERGENCE RESULTS")
print("="*60)
print(f"{'Sample Size (n)':<20} {'Empirical SE':<18} {'Theoretical SE':<18} {'Ratio'}")
print("-"*60)
for n in sample_sizes:
    ratio = empirical_ses[n] / theoretical_ses[n]
    print(f"{n:<20} {empirical_ses[n]:<18.2f} {theoretical_ses[n]:<18.2f} {ratio:.3f}")
print("="*60)
print("\nSampling distribution skewness by n:")
for n in sample_sizes:
    print(f"  n={n:<4} skew = {sampling_skews[n]:.3f}")
print(f"\nMinimum n for approximate Normality (|skew| < 0.5): {min_n_normal}")
print(f"\nBUSINESS IMPLICATION:")
print(f"  For reliable A/B test inference on session_minutes, use at least n={min_n_normal} per "
      f"group so the sampling distribution of the mean is approximately Normal and standard "
      f"errors / confidence intervals are trustworthy.")
