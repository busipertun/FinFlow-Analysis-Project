import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

try:
    df = pd.read_csv('data/finflow_users.csv')
except FileNotFoundError:
    raise SystemExit("ERROR: Could not find 'data/finflow_users.csv'. "
                     "Ensure the dataset is placed in the data/ subdirectory "
                     "relative to milestone_03.py.")

# ============================================
# PART 1: CONFIDENCE INTERVALS
# ============================================

n = len(df)
mean_minutes = df['session_minutes'].mean()
sd_minutes = df['session_minutes'].std(ddof=1)
se_minutes = sd_minutes / np.sqrt(n)
t_crit = stats.t.ppf(0.975, df=n - 1)
ci_mean_lower = mean_minutes - t_crit * se_minutes
ci_mean_upper = mean_minutes + t_crit * se_minutes
margin_error_mean = t_crit * se_minutes

# 95% Wilson score interval for premium conversion proportion
successes = df['premium_user'].sum()
n_total = len(df)
ci_prop_lower, ci_prop_upper = proportion_confint(successes, n_total, alpha=0.05, method='wilson')
p_hat = successes / n_total
margin_error_prop = (ci_prop_upper - ci_prop_lower) / 2

# ============================================
# PART 2: BOOTSTRAP METHODS
# ============================================

session_minutes = df['session_minutes'].values
n_boot = 10000
rng = np.random.default_rng(42)

bootstrap_medians = np.zeros(n_boot)
for i in range(n_boot):
    sample = rng.choice(session_minutes, size=len(session_minutes), replace=True)
    bootstrap_medians[i] = np.median(sample)

ci_boot_lower = np.percentile(bootstrap_medians, 2.5)
ci_boot_upper = np.percentile(bootstrap_medians, 97.5)
point_estimate_median = np.median(session_minutes)

# ============================================
# PART 3: HYPOTHESIS TESTING I (T-TEST)
# ============================================

free_users = df[df['premium_user'] == 0]['session_minutes']
premium_users = df[df['premium_user'] == 1]['session_minutes']

h0_ttest = "H₀: μ_premium ≤ μ_free (premium users do not have longer sessions)"
ha_ttest = "Hₐ: μ_premium > μ_free (premium users have longer sessions)"

# Shapiro-Wilk caps at 5000 samples; subsample if larger to avoid errors
def shapiro_p(x):
    x = np.asarray(x)
    if len(x) > 5000:
        x = rng.choice(x, size=5000, replace=False)
    return stats.shapiro(x).pvalue

shapiro_free_p = shapiro_p(free_users)
shapiro_premium_p = shapiro_p(premium_users)
normality_ok = (shapiro_free_p > 0.05) and (shapiro_premium_p > 0.05)

# Levene's test for equal variance
levene_stat, levene_p = stats.levene(free_users, premium_users)
equal_var = levene_p > 0.05

# Welch's t-test (one-tailed)
t_stat, p_two_tail = stats.ttest_ind(premium_users, free_users, equal_var=False)
p_value_ttest = p_two_tail / 2 if t_stat > 0 else 1 - p_two_tail / 2
reject_h0_ttest = p_value_ttest < 0.05

# Cohen's d (pooled SD)
n1, n2 = len(free_users), len(premium_users)
sd1, sd2 = free_users.std(ddof=1), premium_users.std(ddof=1)
pooled_sd = np.sqrt(((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (n1 + n2 - 2))
cohens_d = (premium_users.mean() - free_users.mean()) / pooled_sd

# Approximate per-group sample size for 80% power, one-tailed alpha=0.05
z_alpha = stats.norm.ppf(1 - 0.05)
z_beta = stats.norm.ppf(0.80)
n_needed_ttest = ((z_alpha + z_beta) ** 2) * 2 / (cohens_d ** 2) if cohens_d != 0 else float('inf')

# ============================================
# PART 4: HYPOTHESIS TESTING II (CHI-SQUARE)
# ============================================

contingency_table = pd.crosstab(df['risk_profile'], df['premium_user'])
chi2_stat, p_value_chi2, dof_chi2, expected = chi2_contingency(contingency_table)

min_expected = expected.min()
assumption_met = min_expected >= 5 or (np.sum(expected >= 5) / expected.size >= 0.8 and min_expected >= 1)

n_chi2 = contingency_table.sum().sum()
cramers_v = np.sqrt(chi2_stat / (n_chi2 * min(contingency_table.shape[0] - 1,
                                              contingency_table.shape[1] - 1)))

# ============================================
# PART 5: MULTIPLE COMPARISONS (A/B TEST)
# ============================================

try:
    ab_df = pd.read_csv('data/finflow_ab_test.csv')
except FileNotFoundError:
    raise SystemExit("ERROR: Could not find 'data/finflow_ab_test.csv'. "
                     "Ensure the A/B test dataset is placed in the data/ subdirectory "
                     "relative to milestone_03.py.")

conversion_rates = ab_df.groupby('variant')['converted'].mean()
control_rate = conversion_rates['control']

results = []
variants_to_test = ['variant_a', 'variant_b', 'variant_c', 'variant_d']
alpha = 0.05
m = len(variants_to_test)
alpha_adj = alpha / m

control_data = ab_df[ab_df['variant'] == 'control']
n_control = len(control_data)
successes_control = control_data['converted'].sum()

for variant in variants_to_test:
    variant_data = ab_df[ab_df['variant'] == variant]
    n_variant = len(variant_data)
    successes_variant = variant_data['converted'].sum()

    count = np.array([successes_variant, successes_control])
    nobs = np.array([n_variant, n_control])
    stat, p_value_ab = proportions_ztest(count, nobs, alternative='larger')

    significant = p_value_ab < alpha_adj

    variant_rate = conversion_rates[variant]
    abs_lift = variant_rate - control_rate
    rel_lift = (variant_rate - control_rate) / control_rate

    results.append({
        'variant': variant,
        'conversion_rate': variant_rate,
        'p_value': p_value_ab,
        'significant': significant,
        'abs_lift': abs_lift,
        'rel_lift': rel_lift
    })

results_df = pd.DataFrame(results)

# ============================================
# VALIDATION CHECKS
# ============================================

assert ci_mean_lower < mean_minutes < ci_mean_upper, "Mean CI must contain point estimate"
assert ci_prop_lower < p_hat < ci_prop_upper, "Proportion CI must contain point estimate"
assert ci_boot_lower < point_estimate_median < ci_boot_upper, "Bootstrap CI must contain median"
assert cohens_d > 0, "Cohen's d should be positive (premium > free)"
assert 0 <= p_value_chi2 <= 1, "p-value must be between 0 and 1"
assert len(results_df) == 4, "Must test 4 variants"

# ============================================
# RESULTS & INTERPRETATION
# ============================================

print("CONFIDENCE INTERVALS (95%)")
print("="*70)
print(f"{'Metric':<25} {'Point Estimate':<20} {'95% CI':<30} {'Margin of Error'}")
print("-"*70)
print(f"{'Session duration (min)':<25} {mean_minutes:<20.1f} ({ci_mean_lower:.1f}, {ci_mean_upper:.1f}){'':<10} ±{margin_error_mean:.1f}")
print(f"{'Premium conversion':<25} {p_hat:<20.1%} ({ci_prop_lower:.1%}, {ci_prop_upper:.1%}){'':<8} ±{margin_error_prop:.1%}")
print("="*70)
print("\nBUSINESS INTERPRETATION:")
print(f"  Mean session duration: We are 95% confident the true average session lies between "
      f"{ci_mean_lower:.1f} and {ci_mean_upper:.1f} minutes.")
print(f"  Premium conversion rate: We are 95% confident the true conversion rate lies between "
      f"{ci_prop_lower:.1%} and {ci_prop_upper:.1%}.")
print(f"\nRISK ASSESSMENT (lower bound scenario):")
print(f"  Even in the worst case, conversion is at least {ci_prop_lower:.1%}; capacity and revenue "
      f"forecasts should be planned against this lower bound to stay conservative.")

print("\n" + "="*70)
print("BOOTSTRAP VS PARAMETRIC CONFIDENCE INTERVALS")
print("="*70)
boot_width = ci_boot_upper - ci_boot_lower
param_width = ci_mean_upper - ci_mean_lower
print(f"{'Statistic':<15} {'Point Estimate':<20} {'95% CI Width':<20} {'Relative Width'}")
print("-"*70)
print(f"{'Median (boot)':<15} {point_estimate_median:<20.1f} {boot_width:<20.1f} 1.00x")
print(f"{'Mean (param)':<15} {mean_minutes:<20.1f} {param_width:<20.1f} {param_width/boot_width:.2f}x")
print("="*70)
print("\nBOOTSTRAP INTERPRETATION:")
print(f"  Median session duration: {point_estimate_median:.1f} min (95% CI: {ci_boot_lower:.1f} to {ci_boot_upper:.1f})")
print(f"  → Interpretation: The median is estimated precisely; since session_minutes is right-skewed, "
      f"the median better represents the typical user than the mean.")
print(f"\nRECOMMENDATION:")
print(f"  Report the median for 'typical' user behaviour and reserve the mean for revenue/aggregate "
      f"capacity calculations where total volume matters.")

print("\n" + "="*70)
print("HYPOTHESIS TEST: PREMIUM VS FREE SESSION DURATION")
print("="*70)
print(f"Hypotheses:")
print(f"  {h0_ttest}")
print(f"  {ha_ttest}")
print(f"\nAssumption Checks:")
print(f"  Normality (Shapiro-Wilk): free p={shapiro_free_p:.3f}, premium p={shapiro_premium_p:.3f} → {'OK' if normality_ok else 'VIOLATED'}")
print(f"  Equal variance (Levene): p={levene_p:.3f} → {'OK' if equal_var else 'VIOLATED (use Welch)'}")
print(f"\nTest Results (Welch's t-test, one-tailed):")
print(f"  t = {t_stat:.2f}, p = {p_value_ttest:.4f}")
print(f"  Decision: {'REJECT H₀' if reject_h0_ttest else 'FAIL TO REJECT H₀'}")
print(f"\nEffect Size:")
d_mag = 'small' if abs(cohens_d) < 0.2 else 'medium' if abs(cohens_d) < 0.5 else 'large'
print(f"  Cohen's d = {cohens_d:.2f} ({d_mag})")
print(f"  Required n per group for 80% power: ~{n_needed_ttest:.0f}")
print("="*70)
print("\nBUSINESS INTERPRETATION:")
print(f"  Premium status is associated with longer sessions (not necessarily causal); engaged users "
      f"may self-select into premium, so this supports — but does not prove — that premium features drive engagement.")

print("\n" + "="*70)
print("CHI-SQUARE TEST: RISK PROFILE vs PREMIUM CONVERSION")
print("="*70)
print("Contingency Table (Observed Counts):")
print(contingency_table)
print(f"\nExpected Counts (under independence):")
print(pd.DataFrame(expected, index=contingency_table.index, columns=contingency_table.columns).round(1))
print(f"\nAssumption Check: min expected count = {min_expected:.1f} → {'OK' if assumption_met else 'VIOLATED'}")
print(f"\nTest Results:")
print(f"  χ² = {chi2_stat:.2f}, df = {dof_chi2}, p = {p_value_chi2:.4f}")
v_mag = 'very weak' if cramers_v < 0.1 else 'weak' if cramers_v < 0.3 else 'moderate' if cramers_v < 0.5 else 'strong'
print(f"  Cramér's V = {cramers_v:.3f} ({v_mag})")
print("="*70)
print("\nBUSINESS INTERPRETATION:")
sig_word = "a statistically significant" if p_value_chi2 < 0.05 else "no statistically significant"
print(f"  There is {sig_word} association between risk profile and premium conversion, "
      f"with a {v_mag} effect size (Cramér's V = {cramers_v:.3f}).")
print(f"\nMARKETING RECOMMENDATION:")
if p_value_chi2 < 0.05 and cramers_v >= 0.1:
    print(f"  Risk profile is a usable targeting signal; tailor premium offers toward the profile(s) "
          f"with the highest observed conversion.")
else:
    print(f"  Risk profile is too weak a signal to drive targeting on its own; combine it with "
          f"engagement metrics rather than using it alone.")

print("\n" + "="*80)
print("A/B TEST RESULTS WITH BONFERRONI CORRECTION")
print("="*80)
print(f"Control conversion rate: {control_rate:.2%}")
print(f"Bonferroni-adjusted α: {alpha:.2f}/{m} = {alpha_adj:.4f}\n")
print(results_df.to_string(index=False,
    formatters={'conversion_rate': '{:.2%}'.format,
                'p_value': '{:.4f}'.format,
                'abs_lift': '{:+.2%}'.format,
                'rel_lift': '{:+.1%}'.format}))
print("="*80)

significant_variants = results_df[results_df['significant']]
if len(significant_variants) > 0:
    best = significant_variants.loc[significant_variants['abs_lift'].idxmax()]
    print(f"\nDEPLOY VARIANT {best['variant'].upper()}:")
    print(f"   Lift: {best['abs_lift']:+.2%} absolute ({best['rel_lift']:+.0%} relative)")
    print(f"   p-value: {best['p_value']:.4f} < {alpha_adj:.4f} (Bonferroni-adjusted)")
    print(f"\n   This variant survives family-wise error correction and shows the largest absolute lift, "
          f"making it the safest evidence-backed choice for deployment.")
else:
    print(f"\nNO VARIANTS SURVIVE BONFERRONI CORRECTION")
    print(f"   Best performer: {results_df.loc[results_df['abs_lift'].idxmax(), 'variant']}")
    print(f"   Run a larger test (more power) or iterate on the design before committing to any variant.")
