"""
Chapter 13: Five-Number Summary and Box Plot (finding outliers with the IQR)
============================================================================

What you'll learn:
  - The five-number summary: minimum, Q1, median, Q3, maximum.
  - IQR (inter-quartile range) = Q3 - Q1 = the width of the middle 50% of the data.
  - Fences: lower = Q1 - 1.5 * IQR, upper = Q3 + 1.5 * IQR. Anything outside is an outlier.
  - How a box plot draws all of this in one picture (and shows outliers as dots).

Run:  python3 ch13_five_number_summary_boxplot.py   (add --show to open the plots)
"""
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np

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


def percentile_n_plus_1(values, p):
    """Lecture rule: position = p/100 * (n + 1), counted from 1, interpolating between neighbours."""
    s = np.sort(values)
    pos = p / 100 * (len(s) + 1)
    lower = int(np.floor(pos))
    frac = pos - lower
    return s[lower - 1] + frac * (s[lower] - s[lower - 1])


data = np.array([1, 2, 2, 3, 3, 4, 5, 5, 5, 6, 6, 6, 6, 7, 8, 8, 9, 27])

# --- Example 1: Quartiles and IQR by hand ---
heading("Example 1: Quartiles and IQR (the (n + 1) rule)")
n = len(data)
print("Data:", data.tolist(), f"(n = {n})")
q1 = percentile_n_plus_1(data, 25)
q3 = percentile_n_plus_1(data, 75)
print(f"Q1 position = 0.25 * (n + 1) = 0.25 * {n + 1} = {0.25 * (n + 1):.2f} -> Q1 = {q1:g}")
print(f"Q3 position = 0.75 * (n + 1) = 0.75 * {n + 1} = {0.75 * (n + 1):.2f} -> Q3 = {q3:g}"
      "  (a quarter of the way from 7 to 8)")
print(f"numpy check: np.percentile(data, [25, 75], method='weibull') = "
      f"{np.percentile(data, [25, 75], method='weibull').tolist()}")
iqr = q3 - q1
print(f"IQR = Q3 - Q1 = {q3:g} - {q1:g} = {iqr:g}")
print("-> The middle half of the data is spread over about 4 units.")

# --- Example 2: Fences and outliers ---
heading("Example 2: Lower and upper fences")
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
print(f"Lower fence = Q1 - 1.5 * IQR = {q1:g} - 1.5 * {iqr:g} = {lower_fence:.3f}")
print(f"Upper fence = Q3 + 1.5 * IQR = {q3:g} + 1.5 * {iqr:g} = {upper_fence:.3f}")
print("Lecture's rounded version: Q3 = 7, IQR = 4 -> fences 3 - 6 = -3 and 7 + 6 = 13.")
outliers = data[(data < lower_fence) | (data > upper_fence)]
print(f"Outliers (outside the fences): {outliers.tolist()}")
print("-> Either way, 27 is far above the upper fence (about 13), so 27 is an outlier.")

# --- Example 3: Five-number summary after removing the outlier ---
heading("Example 3: Five-number summary after removing 27")
clean = data[(data >= lower_fence) & (data <= upper_fence)]
print("Cleaned data:", clean.tolist(), f"(n = {len(clean)})")
summary = {
    "minimum": clean.min(),
    "Q1": percentile_n_plus_1(clean, 25),
    "median": np.median(clean),
    "Q3": percentile_n_plus_1(clean, 75),
    "maximum": clean.max(),
}
for name, value in summary.items():
    print(f"  {name:<8} = {value:g}")
print("-> The lecture keeps Q1 = 3 and Q3 = 7 from before and writes 1, 3, 5, 7, 9.")
print("   Recomputing the quartiles on the 17 cleaned values with the same (n + 1) rule gives Q3 = 6.5.")
print("   Both are fine 'about 7' answers - quartiles of small data sets are a little fuzzy.")

# --- Example 4: Box plots before and after ---
heading("Example 4: Box plots (before and after removing the outlier)")
print("How to read a box plot:")
print("  box bottom = Q1, line inside = median, box top = Q3")
print("  whiskers stretch to the furthest points still inside the fences; dots = outliers")
print("Note: matplotlib computes quartiles with numpy's default 'linear' method, so the box edges")
print("may sit slightly differently from the (n + 1) numbers above. The idea is the same.")

fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
axes[0].boxplot(data, widths=0.5)
axes[0].set_title("Before: 27 is a lonely dot (outlier)")
axes[0].set_xticks([])
axes[0].set_ylabel("Value")
axes[1].boxplot(clean, widths=0.5)
axes[1].set_title("After removing 27: min 1, Q1 3, median 5,\nQ3 6 to 7 (depends on the method), max 9")
axes[1].set_xticks([])
save_plot("ch13_boxplot_before_after.png")
print("-> Box plots are the quickest way to SEE outliers in a column of numbers.")
