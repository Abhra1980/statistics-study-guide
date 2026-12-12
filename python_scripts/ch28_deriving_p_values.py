"""
Chapter 28: Deriving p-values by hand (and comparing them with alpha)
=====================================================================

What you'll learn:
  - The path from raw numbers to a p-value: standard error -> z-score -> tail area.
  - One-tailed p = area beyond z on ONE side; two-tailed p = double it.
  - Using scipy's norm.sf (right-tail area) instead of looking up a z-table.
  - Deciding with the correct rule: p <= alpha -> reject H0; p > alpha -> fail to reject H0.
  - Picturing the p-value as the shaded tail area under the bell curve.

Run:  python3 ch28_deriving_p_values.py   (add --show to open the plots)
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


def p_value_by_hand(mu, sigma, n, x_bar, unit):
    """Two-tailed z-test p-value, printing each step."""
    se = sigma / np.sqrt(n)
    z = (x_bar - mu) / se
    one_tail = stats.norm.sf(abs(z))      # area beyond |z| on one side
    two_tail = 2 * one_tail               # both sides
    print(f"Step 1: standard error = sigma / sqrt(n) = {sigma} / sqrt({n}) = {sigma} / {np.sqrt(n):.0f} = {se:.3f} {unit}")
    print(f"Step 2: z = (x-bar - mu) / SE = ({x_bar} - {mu}) / {se:.3f} = {z:.4f}")
    print(f"Step 3: area beyond z (one tail) = norm.sf({z:.4f}) = {one_tail:.4g}")
    print(f"        (z-table way: 1 - norm.cdf({z:.4f}) = 1 - {stats.norm.cdf(z):.6f} = {1 - stats.norm.cdf(z):.4g})")
    print(f"Step 4: two-tailed p-value = 2 * {one_tail:.4g} = {two_tail:.4g}")
    if two_tail <= alpha:
        print(f"Step 5: p = {two_tail:.4g} <= alpha = {alpha} -> REJECT H0.")
    else:
        print(f"Step 5: p = {two_tail:.4g} > alpha = {alpha} -> FAIL TO REJECT H0.")
    return z, two_tail


def plot_tails(z, p, title, filename):
    xs = np.linspace(-max(4.5, abs(z) + 0.5), max(4.5, abs(z) + 0.5), 500)
    ys = stats.norm.pdf(xs)
    crit = stats.norm.ppf(1 - alpha / 2)
    plt.figure(figsize=(8, 4))
    plt.plot(xs, ys, color="black")
    plt.fill_between(xs, ys, where=np.abs(xs) >= abs(z), color="crimson", alpha=0.6,
                     label=f"p-value = shaded area = {p:.4g}")
    for c in (-crit, crit):
        plt.axvline(c, color="gray", linestyle=":")
    plt.axvline(z, color="crimson", lw=2, label=f"our z = {z:.2f}")
    plt.text(crit, ys.max() * 0.9, " 1.96", color="gray")
    plt.xlabel("z")
    plt.title(title)
    plt.legend()
    save_plot(filename)


# --- Example 1: Are Bangalore men heavier than the national average? ---
heading("Example 1: Average weight of men in Bangalore")
print("Claimed population mean mu = 168 lb, sigma = 3.9 lb. A sample of 36 men averages 169.5 lb.")
print("H0: mu = 168     H1: mu != 168   (two-tailed), alpha = 0.05")
z1, p1 = p_value_by_hand(mu=168, sigma=3.9, n=36, x_bar=169.5, unit="lb")
print("-> If the true average really were 168 lb, a sample mean at least 1.5 lb away (either way)")
print(f"   would show up only about {p1:.1%} of the time. That's rare enough to reject H0.")
plot_tails(z1, p1, "Bangalore weights: two-tailed p-value", "ch28_p_value_weights.png")

# --- Example 2: Are students older than the claimed average age? ---
heading("Example 2: Average age of college students")
print("Claimed mean age mu = 24 years, sigma = 1.5. A sample of 36 students averages 25 years.")
print("H0: mu = 24     H1: mu != 24   (two-tailed), alpha = 0.05")
z2, p2 = p_value_by_hand(mu=24, sigma=1.5, n=36, x_bar=25, unit="years")
print(f"-> z = 4 is very far out in the tail: p = {p2:.1e} (about 6 in 100,000). Strong evidence")
print("   that the true average age is not 24.")
plot_tails(z2, p2, "College ages: two-tailed p-value", "ch28_p_value_ages.png")

# --- Example 3: The shortcut in one line ---
heading("Example 3: The whole calculation in one line")
print(f"2 * stats.norm.sf(abs((169.5 - 168) / (3.9 / 36 ** 0.5))) = "
      f"{2 * stats.norm.sf(abs((169.5 - 168) / (3.9 / 36 ** 0.5))):.4f}")
print(f"2 * stats.norm.sf(abs((25 - 24) / (1.5 / 36 ** 0.5)))     = "
      f"{2 * stats.norm.sf(abs((25 - 24) / (1.5 / 36 ** 0.5))):.2e}")
print("-> Remember: the p-value is the chance of a result at least this extreme IF H0 were true,")
print("   not the chance that H0 is true.")
