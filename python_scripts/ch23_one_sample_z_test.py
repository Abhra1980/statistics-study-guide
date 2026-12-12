"""
Chapter 23: One-Sample Z-test
=============================

What you'll learn:
  - When to use a z-test: comparing a sample mean with a claimed mean when the POPULATION
    standard deviation (sigma) is known.
  - The 5 steps: H0/H1 -> alpha -> decision rule (critical values) -> test statistic -> conclusion.
  - z = (x-bar - mu) / (sigma / sqrt(n)).
  - Running the same test with statsmodels' ztest on raw data.

Run:  python3 ch23_one_sample_z_test.py   (add --show to open the plots)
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
rng = np.random.default_rng(42)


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


def z_test_by_hand(x_bar, mu, sigma, n, alpha=0.05):
    """Two-tailed one-sample z-test, step by step."""
    print(f"Step 1: H0: mu = {mu}   H1: mu != {mu}  (medication could raise OR lower IQ -> two-tailed)")
    print(f"Step 2: alpha = {alpha}  ->  confidence = {1 - alpha:.0%}")
    z_crit = stats.norm.ppf(1 - alpha / 2)
    print(f"Step 3: decision rule: reject H0 if z < -{z_crit:.2f} or z > +{z_crit:.2f}")
    se = sigma / np.sqrt(n)
    z = (x_bar - mu) / se
    p = 2 * stats.norm.sf(abs(z))
    print(f"Step 4: z = ({x_bar} - {mu}) / ({sigma} / sqrt({n})) = {x_bar - mu} / {se:.4f} = {z:.2f}")
    print(f"        p-value (two-tailed) = {p:.2e}")
    if p <= alpha:  # same as |z| > z_crit
        print(f"Step 5: |z| = {abs(z):.2f} > {z_crit:.2f} and p <= {alpha} -> REJECT H0.")
    else:
        print(f"Step 5: |z| = {abs(z):.2f} <= {z_crit:.2f} and p > {alpha} -> FAIL TO REJECT H0.")
    return z, p


# --- Example 1: IQ medication, sample mean 140 ---
heading("Example 1: Does a medication change IQ? (x-bar = 140)")
print("Population: mean IQ = 100, sigma = 15. 30 people took the medication; their mean IQ = 140.")
z1, _ = z_test_by_hand(x_bar=140, mu=100, sigma=15, n=30)
print("-> z is huge and positive: the medication is linked to HIGHER IQ.")

# --- Example 2: Same question, sample mean 110 ---
heading("Example 2: A milder result (x-bar = 110)")
z2, _ = z_test_by_hand(x_bar=110, mu=100, sigma=15, n=30)
print("-> Even a 10-point rise is 3.65 standard errors away from 100: still significant.")

# --- Example 3: The same test on raw data with statsmodels ---
heading("Example 3: statsmodels ztest on 20 patients' IQ scores")
iq = rng.normal(110, 15, size=20).round()
print("IQ scores:", iq.astype(int).tolist())
print(f"Sample mean = {iq.mean():.2f}, sample SD = {iq.std(ddof=1):.2f}")
z_sm, p_sm = ztest(iq, value=100)  # H0: mean = 100, two-sided by default
z_hand = (iq.mean() - 100) / (iq.std(ddof=1) / np.sqrt(len(iq)))
print(f"statsmodels ztest(iq, value=100) -> z = {z_sm:.3f}, p = {p_sm:.4f}")
print(f"By hand (uses the SAMPLE SD, like statsmodels does): z = {z_hand:.3f}")
alpha = 0.05
if p_sm <= alpha:
    print(f"Decision: p = {p_sm:.4f} <= {alpha} -> REJECT H0. These patients' average IQ differs from 100.")
else:
    print(f"Decision: p = {p_sm:.4f} > {alpha} -> FAIL TO REJECT H0. No evidence their average IQ differs from 100.")
print("Note: statsmodels' ztest estimates the spread from the data. With a sample this small,")
print("a t-test (next chapter) is the more careful choice - but with n >= 30 the two agree closely.")

# --- Picture: where z = 3.65 falls on the standard normal curve ---
xs = np.linspace(-5, 5, 400)
crit = stats.norm.ppf(0.975)
plt.figure(figsize=(8, 4))
plt.plot(xs, stats.norm.pdf(xs), color="black")
plt.fill_between(xs, stats.norm.pdf(xs), where=np.abs(xs) >= crit, color="crimson", alpha=0.5,
                 label="rejection regions (2.5% each side)")
plt.axvline(z2, color="darkorange", lw=2, label=f"z for x-bar = 110: {z2:.2f}")
plt.annotate(f"z for x-bar = 140 is {z1:.1f}\n(far off this chart) ->", xy=(4.9, 0.15), ha="right")
plt.xlabel("z")
plt.title("One-sample z-test: is our z inside the red rejection regions?")
plt.legend(loc="upper left")
save_plot("ch23_z_test_regions.png")
