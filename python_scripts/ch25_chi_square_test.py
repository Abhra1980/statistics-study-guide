"""
Chapter 25: Chi-Square Goodness-of-Fit Test
===========================================

What you'll learn:
  - The chi-square test checks claims about PROPORTIONS of categories (counts, not averages).
  - Expected count = sample size * claimed proportion.
  - chi-square = sum of (observed - expected)^2 / expected, by hand and with scipy.
  - Degrees of freedom = number of categories - 1, and the critical value from chi2.ppf.
  - Chi-square tests are right-tailed: only BIG values (big mismatches) count as evidence.

Run:  python3 ch25_chi_square_test.py   (add --show to open the plots)
"""
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def save_plot(filename):
    """Save the current figure into figures/ (and open it too if --show was passed)."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=100)
    print(f"  [plot saved] figures/{filename}")
    if "--show" in sys.argv:
        plt.show()
    plt.close()


groups = ["under 18", "18-35", "over 35"]
census_2000 = np.array([0.20, 0.30, 0.50])  # proportions in the 2000 census
observed_2010 = np.array([121, 288, 91])     # what a 2010 sample of 500 people showed
n = observed_2010.sum()
alpha = 0.05

# --- Example 1: Expected counts ---
heading("Example 1: What would we EXPECT if nothing had changed?")
print("Question: has the town's age distribution changed since the 2000 census?")
print("H0: the 2010 population still has 20% / 30% / 50% in the three age groups.")
print("H1: the distribution has changed.")
expected = n * census_2000
table = pd.DataFrame({"2000 proportion": census_2000, "expected (n * p)": expected,
                      "observed 2010": observed_2010}, index=groups)
print(f"\nSample size n = {n}")
print(table.to_string())
print("-> If nothing changed, a sample of 500 should look roughly like 100 / 150 / 250.")

# --- Example 2: The chi-square statistic by hand ---
heading("Example 2: chi-square statistic, step by step")
pieces = (observed_2010 - expected) ** 2 / expected
for g, o, e, piece in zip(groups, observed_2010, expected, pieces):
    print(f"  {g:<9}: ({o} - {e:.0f})^2 / {e:.0f} = {(o - e) ** 2:.0f} / {e:.0f} = {piece:.2f}")
chi_sq = pieces.sum()
print(f"chi-square = {' + '.join(f'{x:.2f}' for x in pieces)} = {chi_sq:.2f}")

df = len(groups) - 1
critical = stats.chi2.ppf(1 - alpha, df)
p_value = stats.chi2.sf(chi_sq, df)
print(f"\nDegrees of freedom = categories - 1 = {len(groups)} - 1 = {df}")
print(f"Critical value = chi2.ppf(0.95, df={df}) = {critical:.2f}")
print(f"p-value = chi2.sf({chi_sq:.2f}, df={df}) = {p_value:.2e}")

# --- Example 3: Same answer with one scipy call ---
heading("Example 3: scipy.stats.chisquare does it in one line")
result = stats.chisquare(f_obs=observed_2010, f_exp=expected)
print(f"stats.chisquare -> statistic = {result.statistic:.2f}, p-value = {result.pvalue:.2e}")

if result.pvalue <= alpha:
    print(f"\nDecision: {chi_sq:.2f} > {critical:.2f} (p <= {alpha}) -> REJECT H0.")
    print("-> The 2010 age distribution is different from 2000: far more 18-35s and far fewer over-35s")
    print("   than the census proportions predict.")
else:
    print(f"\nDecision: p > {alpha} -> FAIL TO REJECT H0. No evidence the distribution changed.")
print("\nWhy only the right tail? chi-square adds up SQUARED gaps, so it can never be negative.")
print("A small value = observed matches expected; only a LARGE value is evidence against H0.")

# --- Picture: observed vs expected, and the chi-square curve ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
xpos = np.arange(len(groups))
axes[0].bar(xpos - 0.2, expected, width=0.4, label="expected (if H0 true)", color="lightgray")
axes[0].bar(xpos + 0.2, observed_2010, width=0.4, label="observed 2010", color="steelblue")
axes[0].set_xticks(xpos)
axes[0].set_xticklabels(groups)
axes[0].set_ylabel("People")
axes[0].set_title("Observed vs expected counts")
axes[0].legend()

xs = np.linspace(0, 15, 400)
axes[1].plot(xs, stats.chi2.pdf(xs, df), color="black")
axes[1].fill_between(xs, stats.chi2.pdf(xs, df), where=xs >= critical, color="crimson", alpha=0.5,
                     label=f"rejection region (> {critical:.2f})")
axes[1].annotate(f"our chi-square = {chi_sq:.1f}\n(way off to the right) ->", xy=(14.5, 0.3), ha="right")
axes[1].set_title(f"Chi-square distribution, df = {df} (right tail only)")
axes[1].legend()
save_plot("ch25_chi_square.png")
