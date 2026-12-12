"""
Chapter 12: Percentiles and Quartiles
=====================================

What you'll learn:
  - Percentage vs percentile (a percentile is a VALUE below which a % of the data lies).
  - Percentile RANK of a value: (number of values below x) / n * 100.
  - The VALUE at a percentile: position = P / 100 * (n + 1), then read off the sorted data.
  - Quartiles: Q1 = 25th, Q2 = median = 50th, Q3 = 75th percentile.
  - Why numpy can give slightly different answers (different conventions via method=).

Run:  python3 ch12_percentiles_and_quartiles.py   (add --show to open the plots)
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


def value_at_percentile(sorted_values, p):
    """Lecture rule: position = p/100 * (n+1) (counting from 1); interpolate between neighbours."""
    n = len(sorted_values)
    pos = p / 100 * (n + 1)
    lower = int(np.floor(pos))           # whole part of the position
    frac = pos - lower                   # how far between the two neighbours
    lower = min(max(lower, 1), n)
    upper = min(lower + 1, n)
    left, right = sorted_values[lower - 1], sorted_values[upper - 1]  # -1: Python counts from 0
    return pos, left + frac * (right - left)


# --- Example 1: Percentage (warm-up) ---
heading("Example 1: Percentage")
nums = [1, 2, 3, 4, 5]
odd = [v for v in nums if v % 2 == 1]
print(f"Numbers {nums}; odd ones {odd}")
print(f"Percentage odd = {len(odd)} / {len(nums)} * 100 = {len(odd) / len(nums) * 100:.0f}%")

# --- Example 2: Percentile rank of a value ---
heading("Example 2: Percentile rank (what % of the data is below x?)")
data = np.array([2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 11, 11, 12])
n = len(data)
print("Sorted data:", data.tolist(), f"(n = {n})")
for x in [10, 11]:
    below = np.sum(data < x)
    rank = below / n * 100
    print(f"\nPercentile rank of {x} = (values below {x}) / n * 100 = {below} / {n} * 100 = {rank:.0f}")
    print(f"  scipy.stats.percentileofscore(data, {x}, kind='strict') = "
          f"{stats.percentileofscore(data, x, kind='strict'):.0f}")
    print(f"-> So {rank:.0f}% of the values are below {x}.")

# --- Example 3: The value at a given percentile ---
heading("Example 3: Which value sits at the 25th and 75th percentile?")
for p in [25, 75]:
    pos, val = value_at_percentile(data, p)
    print(f"{p}th percentile: position = {p}/100 * (n + 1) = {p / 100} * {n + 1} = {pos:.2f}"
          f" -> value = {val:g}")
print("-> The position is an INDEX (counting from 1), not the answer. 5.25 means 'a quarter of the way")
print("   from the 5th value to the 6th'; both are 5, so the 25th percentile is 5. Likewise 15.75 -> 9.")
print("-> Roughly a quarter of the data lies at or below 5, and roughly three quarters at or below 9.")

# --- Example 4: numpy and its conventions ---
heading("Example 4: numpy's percentile and its different conventions")
print(f"np.percentile(data, [25, 50, 75])                   = {np.percentile(data, [25, 50, 75]).tolist()}")
print(f"np.percentile(data, [25, 50, 75], method='weibull') = "
      f"{np.percentile(data, [25, 50, 75], method='weibull').tolist()}")
print("-> 'weibull' is exactly the (n + 1) rule from the lecture. The default ('linear') uses (n - 1).")
print("   Here they agree, but not always. The 10th percentile, for example:")
for method in ["weibull", "linear", "lower", "higher", "nearest", "midpoint"]:
    print(f"     method={method!r:<11} -> {np.percentile(data, 10, method=method):.2f}")
print("-> All are 'correct' - they're different conventions. Small data = bigger differences.")
q1, q2, q3 = np.percentile(data, [25, 50, 75], method="weibull")
print(f"\nQuartiles: Q1 = {q1:g}, Q2 (median) = {q2:g}, Q3 = {q3:g}")

# --- Picture: cumulative % plot with the quartiles marked ---
sorted_data = np.sort(data)
cum_pct = np.arange(1, n + 1) / n * 100
plt.figure(figsize=(8, 4.5))
plt.step(sorted_data, cum_pct, where="post", color="steelblue", label="% of data at or below value")
for q, label, colour in [(q1, "Q1 (25th)", "green"), (q2, "median (50th)", "orange"), (q3, "Q3 (75th)", "red")]:
    plt.axvline(q, linestyle="--", color=colour, label=f"{label} = {q:g}")
plt.xlabel("Value")
plt.ylabel("Cumulative %")
plt.title("Percentiles: how much of the data lies below each value")
plt.legend()
save_plot("ch12_percentiles_cumulative.png")
