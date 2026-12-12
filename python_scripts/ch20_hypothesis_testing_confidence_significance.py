"""
Chapter 20: Hypothesis Testing, Confidence Level and Significance Value
=======================================================================

What you'll learn:
  - The 4 steps: state H0 and H1 -> choose alpha -> compute a test statistic / p-value -> decide.
  - For 100 tosses of a fair coin, the "normal zone" is roughly 40 to 60 heads (mean 50, SD 5).
  - How to test a coin with scipy.stats.binomtest and with the normal (z) approximation.
  - The decision rule: p <= alpha -> REJECT H0;  p > alpha -> FAIL TO REJECT H0.
  - Significance level alpha and confidence level go together: confidence = 1 - alpha.

Run:  python3 ch20_hypothesis_testing_confidence_significance.py   (add --show to open the plots)
"""
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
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


n = 100       # tosses
p0 = 0.5      # what H0 says the chance of a head is
alpha = 0.05  # significance level: how much false-alarm risk we accept

# --- Example 1: Set up the test ---
heading("Example 1: Setting up the test - is the coin fair?")
print("Step 1: H0 (null)        : the coin is fair, P(head) = 0.5")
print("        H1 (alternative) : the coin is NOT fair, P(head) != 0.5  (two-sided)")
print(f"Step 2: significance level alpha = {alpha}  ->  confidence level = {1 - alpha:.0%}")

mean = n * p0                      # expected heads if fair = 50
sd = np.sqrt(n * p0 * (1 - p0))    # spread of the head count = sqrt(100 * 0.5 * 0.5) = 5
z_crit = stats.norm.ppf(1 - alpha / 2)
low, high = mean - z_crit * sd, mean + z_crit * sd
print(f"\nIf the coin is fair: mean = n * p = {mean:.0f} heads, SD = sqrt(n * p * (1 - p)) = {sd:.0f}")
print(f"95% 'normal zone' = mean +/- {z_crit:.2f} * SD = {low:.1f} to {high:.1f} heads (about 40 to 60)")
print("-> A fair coin lands inside this zone 95% of the time. Outside it = suspicious.")

# The exact binomial test draws the same line, just without the bell-curve shortcut:
ks = np.arange(0, n + 1)
exact_p = np.array([stats.binomtest(int(k), n, p0).pvalue for k in ks])
inside = exact_p > alpha  # True where we would FAIL TO REJECT H0
print(f"Exact binomtest: {ks[inside].min()} to {ks[inside].max()} heads -> fail to reject; "
      f"{ks[inside].min() - 1} or fewer, or {ks[inside].max() + 1} or more -> reject.")

# --- Example 2: Test several outcomes ---
heading("Example 2: Testing 30, 10, 55 and 95 heads")
print(f"{'heads':>6}{'z':>8}{'p (normal approx)':>19}{'p (exact binomtest)':>21}   decision")
for heads in [30, 10, 55, 95]:
    z = (heads - mean) / sd                            # Step 3a: test statistic by hand
    p_normal = 2 * stats.norm.sf(abs(z))               # two-sided: both tails
    p_exact = stats.binomtest(heads, n, p0, alternative="two-sided").pvalue
    decision = "REJECT H0" if p_exact <= alpha else "FAIL TO REJECT H0"  # Step 4
    print(f"{heads:>6}{z:>8.1f}{p_normal:>19.2e}{p_exact:>21.2e}   {decision}")

print("\nReading the results (rule: p <= 0.05 -> reject H0, p > 0.05 -> fail to reject):")
print(" - 30 heads: z = -4. A fair coin almost never does this (p ~ 0.0001) -> reject: coin looks unfair.")
print(" - 10 heads: z = -8. Astronomically unlikely for a fair coin -> reject.")
print(" - 55 heads: z = +1. Inside 40-60; a fair coin lands at least this far from 50 about 37% of")
print("             the time (p = 0.37 > 0.05) -> fail to reject.")
print("             (That does NOT prove the coin is fair - we just have no evidence it isn't.)")
print(" - 95 heads: z = +9. Reject H0 - definitely a biased coin.")

# --- Example 3: Significance level vs confidence level ---
heading("Example 3: alpha (significance) <-> confidence level")
print(f"{'alpha':>7}{'confidence':>12}{'two-sided z cut-off':>22}{'normal zone (heads)':>22}")
for a in [0.05, 0.20, 0.30]:
    zc = stats.norm.ppf(1 - a / 2)
    print(f"{a:>7.2f}{1 - a:>12.0%}{zc:>22.3f}{mean - zc * sd:>13.1f} to {mean + zc * sd:<6.1f}")
print("-> Bigger alpha = lower confidence = narrower 'normal zone' = we cry 'unfair!' more easily.")
print("   alpha is the false-alarm rate we accept: with alpha = 0.05 a FAIR coin still gets")
print("   wrongly rejected about 5% of the time (chapter 21 calls that a Type I error).")

# --- Picture: the fair-coin distribution with the rejection regions ---
pmf = stats.binom.pmf(ks, n, p0)
plt.figure(figsize=(9, 4.5))
plt.bar(ks[inside], pmf[inside], color="steelblue", label="95% normal zone (fail to reject)")
plt.bar(ks[~inside], pmf[~inside], color="crimson", label="rejection region (reject H0)")
for heads in [30, 10, 55, 95]:
    plt.axvline(heads, color="black", linestyle=":", lw=1)
    plt.text(heads + 1, pmf.max() * 0.45, str(heads))
plt.xlabel("Number of heads in 100 tosses (if the coin is fair)")
plt.ylabel("Probability")
plt.title("Is the coin fair? Results far from 50 land in the red rejection region")
plt.legend(loc="upper left")
save_plot("ch20_coin_test_regions.png")
