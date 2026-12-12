"""
Chapter 24: One-Sample t-test
=============================

What you'll learn:
  - Use a t-test (not z) when the POPULATION SD is unknown and you only have the sample SD (s).
  - Degrees of freedom = n - 1, and how the t critical value shrinks toward 1.96 as n grows.
  - t = (x-bar - mu) / (s / sqrt(n)), by hand and with scipy.stats.ttest_1samp.
  - A one-tailed business example: should a bank open an ATM in a new area?

Run:  python3 ch24_one_sample_t_test.py   (add --show to open the plots)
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
rng = np.random.default_rng(42)
alpha = 0.05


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


# --- Example 1: IQ medication, but now sigma is unknown ---
heading("Example 1: IQ medication with only the SAMPLE SD known")
mu, n, x_bar, s = 100, 30, 140, 20
df = n - 1
print(f"Population mean IQ = {mu}. Sample: n = {n}, mean = {x_bar}, sample SD s = {s}.")
print(f"Step 1: H0: mu = {mu}   H1: mu != {mu}  (two-tailed)")
print(f"Step 2: alpha = {alpha}")
print(f"Step 3: degrees of freedom = n - 1 = {df}")
t_crit = stats.t.ppf(1 - alpha / 2, df)
print(f"Step 4: decision rule from the t-table (df = {df}): reject H0 if |t| > {t_crit:.3f}")
se = s / np.sqrt(n)
t_stat = (x_bar - mu) / se
p = 2 * stats.t.sf(abs(t_stat), df)
print(f"Step 5: t = ({x_bar} - {mu}) / ({s} / sqrt({n})) = {x_bar - mu} / {se:.3f} = {t_stat:.2f}")
print(f"        p-value (two-tailed) = {p:.1e}")
decision = "REJECT H0" if p <= alpha else "FAIL TO REJECT H0"
print(f"Conclusion: |t| = {t_stat:.2f} > {t_crit:.3f} and p <= {alpha} -> {decision}.")
print("-> The medication group's IQ is clearly higher than 100.")

# --- Example 2: The same kind of test on raw data with scipy ---
heading("Example 2: scipy.stats.ttest_1samp on raw data")
iq = rng.normal(108, 20, size=30).round()
print("IQ after medication:", iq.astype(int).tolist())
x_bar2, s2 = iq.mean(), iq.std(ddof=1)
t_hand = (x_bar2 - 100) / (s2 / np.sqrt(len(iq)))
result = stats.ttest_1samp(iq, popmean=100)
print(f"By hand : x-bar = {x_bar2:.2f}, s = {s2:.2f}, t = {t_hand:.3f}")
print(f"scipy   : t = {result.statistic:.3f}, p = {result.pvalue:.4f}")
if result.pvalue <= alpha:
    print(f"Decision: p = {result.pvalue:.4f} <= {alpha} -> REJECT H0: average IQ differs from 100.")
else:
    print(f"Decision: p = {result.pvalue:.4f} > {alpha} -> FAIL TO REJECT H0: no evidence it differs from 100.")

# --- Example 3: t critical values approach the z value 1.96 ---
heading("Example 3: t critical values (95%, two-tailed) shrink toward 1.96")
print(f"{'df':>6}{'t critical':>12}")
for d in [5, 10, 24, 29, 100]:
    print(f"{d:>6}{stats.t.ppf(0.975, d):>12.3f}")
print(f"{'inf':>6}{stats.norm.ppf(0.975):>12.3f}   <- this is just the z value")
print("-> Small samples get a bigger cut-off (more caution). With lots of data, t behaves like z.")

xs = np.linspace(-4, 4, 400)
plt.figure(figsize=(8, 4))
plt.plot(xs, stats.norm.pdf(xs), color="black", lw=2, label="standard normal (z)")
for d, colour in [(2, "crimson"), (5, "darkorange"), (29, "steelblue")]:
    plt.plot(xs, stats.t.pdf(xs, d), color=colour, linestyle="--", label=f"t, df = {d}")
plt.title("t distributions have fatter tails; they approach the normal as df grows")
plt.xlabel("value")
plt.legend()
save_plot("ch24_t_vs_normal.png")

# --- Example 4: ATM practice problem (one-tailed) ---
heading("Example 4: Should the bank open an ATM here? (one-tailed t-test)")
# Story: an ATM only pays for itself if average daily withdrawals exceed Rs 2,00,000.
# The bank ran a trial kiosk for 40 days and recorded the daily withdrawals.
break_even = 200_000
withdrawals = rng.normal(215_000, 40_000, size=40).round(-2)
print(f"Trial: {len(withdrawals)} days, mean = Rs {withdrawals.mean():,.0f}, SD = Rs {withdrawals.std(ddof=1):,.0f}")
print(f"H0: true mean daily withdrawal <= Rs {break_even:,}  (not worth it)")
print(f"H1: true mean daily withdrawal  > Rs {break_even:,}  (profitable)  -> ONE-tailed (right)")
se_atm = withdrawals.std(ddof=1) / np.sqrt(len(withdrawals))
t_atm = (withdrawals.mean() - break_even) / se_atm
p_atm = stats.t.sf(t_atm, len(withdrawals) - 1)  # only the right tail
res = stats.ttest_1samp(withdrawals, popmean=break_even, alternative="greater")
print(f"By hand: t = {t_atm:.3f}, one-tailed p = {p_atm:.4f}")
print(f"scipy  : t = {res.statistic:.3f}, p = {res.pvalue:.4f}  (alternative='greater')")
print(f"One-tailed critical value (df = {len(withdrawals) - 1}) = {stats.t.ppf(1 - alpha, len(withdrawals) - 1):.3f}")
if res.pvalue <= alpha:
    print(f"Decision: p = {res.pvalue:.4f} <= {alpha} -> REJECT H0. The data supports opening the ATM.")
else:
    print(f"Decision: p = {res.pvalue:.4f} > {alpha} -> FAIL TO REJECT H0. Not enough evidence it would pay off.")
