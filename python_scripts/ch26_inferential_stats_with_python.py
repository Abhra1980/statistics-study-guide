"""
Chapter 26: Inferential Statistics with Python (z-test, t-test, reading p-values)
=================================================================================

What you'll learn:
  - Run a one-sample z-test with statsmodels and a one-sample t-test with scipy in one line each.
  - Both return a test statistic and a p-value; the p-value is what you compare with alpha.
  - A tiny helper, decide(p, alpha), that ALWAYS applies the rule correctly:
        p <= alpha -> reject H0         p > alpha -> fail to reject H0
  - Why p = 0.11 with alpha = 0.05 means FAIL TO REJECT (the lecture said this backwards).
  - alpha is chosen by the domain (0.01 strict, 0.05 usual, 0.10 relaxed).

Run:  python3 ch26_inferential_stats_with_python.py   (add --show to open the plots)
"""
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from statsmodels.stats.weightstats import ztest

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


def decide(p, alpha=0.05):
    """Print and return the correct decision for a p-value at significance level alpha."""
    if p <= alpha:
        verdict = "REJECT H0"
        reason = f"p = {p:.4g} <= alpha = {alpha}"
    else:
        verdict = "FAIL TO REJECT H0"
        reason = f"p = {p:.4g} >  alpha = {alpha}"
    print(f"  {reason}  ->  {verdict}")
    return verdict


# IQ scores of 20 patients after a treatment (fixed numbers so you get the same results every run)
iq = np.array([98, 105, 110, 92, 101, 115, 99, 104, 107, 96,
               112, 103, 100, 94, 108, 111, 97, 102, 106, 109])

# --- Example 1: z-test with statsmodels ---
heading("Example 1: One-sample z-test with statsmodels")
print("IQ scores:", iq.tolist())
print(f"n = {len(iq)}, mean = {iq.mean():.2f}, sample SD = {iq.std(ddof=1):.2f}")
print("H0: the patients' mean IQ = 100     H1: it is not 100")
z_stat, p_z = ztest(iq, value=100)  # returns (z statistic, p-value)
print(f"ztest(iq, value=100) -> z = {z_stat:.3f}, p = {p_z:.4f}")
decide(p_z)
print("-> The patients' average IQ (103.45) is significantly different from 100.")

print("\nSame data, but now H0 says the mean is 105:")
z_105, p_105 = ztest(iq, value=105)
print(f"ztest(iq, value=105) -> z = {z_105:.3f}, p = {p_105:.4f}")
decide(p_105)
print("-> 103.45 is close enough to 105 that the gap could easily be luck. No evidence against H0.")
print("   (Fail to reject is NOT the same as proving the mean IS 105.)")

# --- Example 2: t-test with scipy ---
heading("Example 2: One-sample t-test with scipy (sigma unknown -> t is the safer choice)")
res = stats.ttest_1samp(iq, popmean=100)
t_hand = (iq.mean() - 100) / (iq.std(ddof=1) / np.sqrt(len(iq)))
print(f"By hand: t = (x-bar - 100) / (s / sqrt(n)) = {t_hand:.3f}")
print(f"stats.ttest_1samp(iq, popmean=100) -> t = {res.statistic:.3f}, p = {res.pvalue:.4f}")
decide(res.pvalue)
print(f"-> Note the t-test's p ({res.pvalue:.4f}) is a bit bigger than the z-test's ({p_z:.4f}):")
print("   with only 20 values, t adds caution for having to estimate the spread.")

# --- Example 3: Reading p-values correctly ---
heading("Example 3: Reading p-values the right way")
print("Rule: p <= alpha -> reject H0;  p > alpha -> fail to reject H0.")
print("Meaning of p: IF H0 were true, the chance of a result at least this extreme.")
print("(It is NOT the probability that H0 is true.)\n")
for p in [0.11, 0.002, 0.05, 0.049, 0.30]:
    decide(p)
print("\n-> The lecture said p = 0.11 means 'reject' - that's backwards. 0.11 > 0.05, so we FAIL TO REJECT:")
print("   results like ours would turn up 11% of the time even if H0 were true - not rare enough.")

# --- Example 4: Choosing alpha depends on the domain ---
heading("Example 4: The same p-value under different alphas")
p = 0.03
for a in [0.01, 0.05, 0.10]:
    print(f"alpha = {a:<5}", end="")
    decide(p, alpha=a)
print("-> Medicine might demand alpha = 0.01 (be very sure); quick A/B tests might accept 0.10.")
print("   Choose alpha BEFORE looking at the data, never after.")

# --- Picture: the data, H0's value, and the 95% confidence interval ---
lo, hi = stats.t.interval(0.95, len(iq) - 1, loc=iq.mean(), scale=stats.sem(iq))
plt.figure(figsize=(8, 3.5))
plt.scatter(iq, np.zeros(len(iq)), s=60, alpha=0.6, color="steelblue", label="patients' IQ")
plt.axvspan(lo, hi, color="orange", alpha=0.3, label=f"95% CI for the mean: {lo:.1f} to {hi:.1f}")
plt.axvline(100, color="red", linestyle="--", label="H0: mean = 100 (outside the CI -> reject)")
plt.axvline(105, color="green", linestyle=":", label="H0: mean = 105 (inside the CI -> fail to reject)")
plt.yticks([])
plt.xlabel("IQ")
plt.title("A 95% CI and a two-sided test at alpha = 0.05 tell the same story")
plt.legend(fontsize=8, loc="upper left")
save_plot("ch26_iq_ci_and_tests.png")
