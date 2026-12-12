"""
Chapter 10: Mean, Median, Mode (measures of central tendency)
=============================================================

What you'll learn:
  - Mean = the average; median = the middle value; mode = the most frequent value.
  - Why ONE outlier can drag the mean a long way, while the median barely moves.
  - How to fill missing values: mode for categories (flower type), mean for student ages.
  - Notation: population mean (mu, divide by N) vs sample mean (x-bar, divide by n).

Run:  python3 ch10_mean_median_mode.py   (add --show to open the plots)
"""
import statistics
import sys
from collections import Counter
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def median_by_hand(values):
    """Sort, then take the middle value (or the average of the two middle values)."""
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2


# --- Example 1: The mean ---
heading("Example 1: Mean (average)")
data = [1, 1, 2, 2, 3, 3, 4, 5, 5, 6]
print("Data:", data)
print(f"Mean by hand = sum / count = {sum(data)} / {len(data)} = {sum(data) / len(data)}")
print(f"np.mean      = {np.mean(data)}")
print("-> If everyone 'shared equally', each value would be 3.2.")

# --- Example 2: Outliers pull the mean, not the median ---
heading("Example 2: What one outlier does to the mean and the median")
with_100 = data + [100]
with_100_112 = data + [100, 112]
print(f"{'Data set':<28}{'mean':>8}{'median':>9}")
for label, values in [("original (10 values)", data), ("+ outlier 100", with_100),
                      ("+ outliers 100 and 112", with_100_112)]:
    print(f"{label:<28}{np.mean(values):>8.2f}{median_by_hand(values):>9.1f}")
print("-> Adding 100 jumps the mean from 3.2 to 12 (132 / 11), but the median only moves to 3.")
print("   With 100 and 112 the median is (3 + 4) / 2 = 3.5. The median 'works well with outliers'.")
print(f"   Check with numpy: np.median = {np.median(with_100)} and {np.median(with_100_112)}")

plt.figure(figsize=(8, 3.5))
plt.scatter(with_100, np.zeros(len(with_100)), s=60, color="gray", label="data (with outlier 100)")
plt.axvline(np.mean(with_100), color="red", linestyle="--", label=f"mean = {np.mean(with_100):.0f}")
plt.axvline(np.median(with_100), color="green", label=f"median = {np.median(with_100):.0f}")
plt.yticks([])
plt.title("One outlier drags the mean to the right; the median stays put")
plt.legend()
save_plot("ch10_mean_vs_median_outlier.png")

# --- Example 3: The mode ---
heading("Example 3: Mode (most frequent value)")
values = [1, 2, 3, 4, 5, 6, 6, 6, 7, 8]
counts = Counter(values)
print("Data:", values)
print("Counts:", dict(counts))
print(f"Mode by hand (highest count) = {counts.most_common(1)[0][0]}  (appears {counts[6]} times)")
print(f"statistics.mode = {statistics.mode(values)},  pandas .mode() = {pd.Series(values).mode().tolist()}")
print("-> 6 is the most common value. Mode is the only 'average' that also works for words/categories.")

# --- Example 4: Filling missing values ---
heading("Example 4: Filling missing values (mode for categories, mean for ages)")
flowers = pd.Series(["rose", "lily", None, "rose", "sunflower", None, "rose", "lily"])
most_common = flowers.mode()[0]
print("Flower types :", flowers.tolist())
print(f"Most frequent flower (mode) = {most_common}")
print("After fillna :", flowers.fillna(most_common).tolist())
print("-> For a CATEGORY we can't average, so we fill gaps with the most common one.")

ages = pd.Series([25, 26, np.nan, np.nan, np.nan, 32, 34, 38], name="student_age")
mean_age = ages.mean()  # pandas skips the missing values automatically
print(f"\nStudent ages : {ages.tolist()}")
print(f"Mean of the known ages = (25 + 26 + 32 + 34 + 38) / 5 = {mean_age}")
print("After fillna :", ages.fillna(mean_age).tolist())
print("-> Student ages sit in a narrow range with no wild outliers, so the mean is a safe fill.")
print("   (For skewed data with outliers - like incomes - the median would be the safer choice.)")

# --- Example 5: Population mean (mu) vs sample mean (x-bar) ---
heading("Example 5: Notation - population mean mu vs sample mean x-bar")
rng = np.random.default_rng(42)
population = rng.integers(18, 60, size=1000)          # capital N = 1000
sample = rng.choice(population, size=50, replace=False)  # small n = 50
print(f"mu    = (sum of all N = {len(population)} values) / N = {population.mean():.2f}")
print(f"x-bar = (sum of the n = {len(sample)} sampled values) / n = {sample.mean():.2f}")
print("-> Same formula, different symbol: mu describes everyone, x-bar describes just the sample.")
