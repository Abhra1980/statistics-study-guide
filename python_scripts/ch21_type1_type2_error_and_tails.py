"""
Chapter 21: Type I and Type II Errors, and One- vs Two-Tailed Tests
===================================================================

What you'll learn:
  - Type I error  = rejecting H0 when H0 is actually TRUE  (false positive / false alarm).
  - Type II error = failing to reject H0 when H0 is actually FALSE (false negative / a miss).
  - With alpha = 0.05, about 5% of tests on a TRUE H0 still reject it (we show this by simulation).
  - Power = 1 - P(Type II error) = the chance of catching a real effect.
  - One-tailed vs two-tailed tests, with the college placement example (z ~ 9.19).

Run:  python3 ch21_type1_type2_error_and_tails.py   (add --show to open the plots)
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


# --- Example 1: The four outcomes (court analogy + confusion matrix) ---
heading("Example 1: The four possible outcomes of a test")
# Court analogy: H0 = "the accused is innocent". The jury either convicts (reject H0) or acquits.
#   Convicting an innocent person   -> Type I error  (false positive)
#   Acquitting a guilty person      -> Type II error (false negative)
print(f"{'':28}{'H0 is TRUE (innocent)':<26}{'H0 is FALSE (guilty)'}")
print(f"{'Reject H0 (convict)':28}{'TYPE I error (FP)':<26}{'Correct! (TP) = power'}")
print(f"{'Fail to reject (acquit)':28}{'Correct! (TN)':<26}{'TYPE II error (FN)'}")
print("-> alpha = P(Type I error). beta = P(Type II error). Power = 1 - beta.")

# --- Example 2: Simulate Type I errors (H0 is true) ---
heading("Example 2: When H0 is TRUE, how often do we wrongly reject it?")
mu0, sigma, n, alpha = 100, 15, 30, 0.05   # H0: average IQ = 100; known sigma = 15
experiments = 10_000
se = sigma / np.sqrt(n)                    # standard error of the sample mean
samples = rng.normal(mu0, sigma, size=(experiments, n))  # H0 really is true here
z = (samples.mean(axis=1) - mu0) / se
p = 2 * stats.norm.sf(np.abs(z))
type1_rate = np.mean(p <= alpha)
print(f"Ran {experiments:,} experiments (n = {n} each) where the true mean really IS {mu0}.")
print(f"Rejected H0 in {type1_rate:.2%} of them (alpha = {alpha:.0%}).")
print("-> Those rejections are all Type I errors (false alarms). Their rate matches alpha,")
print("   which is exactly what alpha promises.")

# --- Example 3: Simulate Type II errors and power (H0 is false) ---
heading("Example 3: When H0 is FALSE, how often do we miss it?")
print(f"{'true mean':>10}{'power (caught it)':>20}{'Type II (missed it)':>22}")
for true_mu in [102, 105, 108]:
    samples = rng.normal(true_mu, sigma, size=(experiments, n))
    p = 2 * stats.norm.sf(np.abs((samples.mean(axis=1) - mu0) / se))
    power = np.mean(p <= alpha)
    print(f"{true_mu:>10}{power:>20.1%}{1 - power:>22.1%}")
print("-> Small real differences (102 vs 100) are usually missed with n = 30: lots of Type II errors.")
print("   Bigger differences, or bigger samples, raise the power.")

# Picture: alpha and beta as areas under two bell curves (true mean 105 example)
xs = np.linspace(90, 115, 500)
crit = mu0 + stats.norm.ppf(1 - alpha / 2) * se    # upper cut-off for the sample mean
h0_curve, h1_curve = stats.norm.pdf(xs, mu0, se), stats.norm.pdf(xs, 105, se)
plt.figure(figsize=(9, 4.5))
plt.plot(xs, h0_curve, color="steelblue", label="sample means if H0 true (mean 100)")
plt.plot(xs, h1_curve, color="darkorange", label="sample means if truth is 105")
plt.fill_between(xs, h0_curve, where=xs >= crit, color="steelblue", alpha=0.5, label="alpha/2 (Type I)")
plt.fill_between(xs, h1_curve, where=xs < crit, color="darkorange", alpha=0.3, label="beta (Type II)")
plt.axvline(crit, color="black", linestyle="--", label=f"cut-off = {crit:.1f}")
plt.xlabel("Sample mean IQ (n = 30)")
plt.title("Type I vs Type II error: moving the cut-off trades one for the other")
plt.legend(fontsize=8)
save_plot("ch21_type1_type2_areas.png")

# --- Example 4: One-tailed vs two-tailed (college placements) ---
heading("Example 4: One-tailed vs two-tailed - college placement rate")
pop_rate, sample_rate, sd_pct, n_students = 85, 88, 4, 150
print(f"Karnataka colleges place {pop_rate}% of students on average. A new college's sample of")
print(f"{n_students} students shows {sample_rate}%, with SD {sd_pct}%. Is the new college different / better?")
z_stat = (sample_rate - pop_rate) / (sd_pct / np.sqrt(n_students))
print(f"z = ({sample_rate} - {pop_rate}) / ({sd_pct} / sqrt({n_students})) = {sample_rate - pop_rate} / "
      f"{sd_pct / np.sqrt(n_students):.4f} = {z_stat:.2f}")

two_crit = stats.norm.ppf(1 - alpha / 2)
one_crit = stats.norm.ppf(1 - alpha)
print(f"\nTwo-tailed (H1: rate != 85%): critical values = +/-{two_crit:.2f}  (norm.ppf(0.975))")
print(f"One-tailed (H1: rate  > 85%): critical value  =  {one_crit:.3f}  (norm.ppf(0.95))")
for name, crit_z, p_val in [("two-tailed", two_crit, 2 * stats.norm.sf(abs(z_stat))),
                            ("one-tailed", one_crit, stats.norm.sf(z_stat))]:
    verdict = "REJECT H0" if p_val <= alpha else "FAIL TO REJECT H0"
    print(f"  {name}: z = {z_stat:.2f} vs {crit_z:.3f}, p = {p_val:.1e} -> {verdict}")
print("-> Either way z is far beyond the cut-off, so the new college's placement rate really differs")
print("   (it's higher). Use one-tailed only when you care about ONE direction BEFORE seeing data.")
