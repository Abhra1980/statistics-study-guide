"""
Chapter 9: Variable Measurement Scales (+ frequency tables, bar charts, histograms)
===================================================================================

What you'll learn:
  - The 4 measurement scales: NOMINAL, ORDINAL, INTERVAL and RATIO - and what maths each allows.
  - Ranks (ordinal data) keep the ORDER but hide how BIG the gaps are.
  - Interval data (deg F) has no true zero, so "twice as hot" is meaningless; ratio data (kg) does.
  - How to build a frequency table and a cumulative frequency with value_counts().
  - Bar chart for categories, histogram for continuous numbers, and KDE = a smoothed histogram (PDF).

Run:  python3 ch09_variable_measurement_scales.py   (add --show to open the plots)
"""
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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


# --- Example 1: Nominal - names only, no order ---
heading("Example 1: NOMINAL scale (labels with no order)")
colours = pd.Series(["red", "blue", "green", "blue", "red", "blue"])
print("Favourite colours:", colours.tolist())
print(colours.value_counts().to_string())
print("-> We can only COUNT nominal data. 'Blue > red' or 'average colour' make no sense.")

# --- Example 2: Ordinal - order matters, size of gaps does not ---
heading("Example 2: ORDINAL scale (ranks)")
marks = pd.Series([100, 96, 57, 85, 44], index=["S1", "S2", "S3", "S4", "S5"])
ranks = marks.rank(ascending=False).astype(int)  # highest mark -> rank 1
table = pd.DataFrame({"marks": marks, "rank": ranks}).sort_values("rank")
table["gap to next rank"] = table["marks"].diff(-1)  # this mark minus the next one
print(table.to_string())
print("-> Rank 1 vs rank 2 differ by 4 marks, but rank 3 vs rank 4 differ by 28 marks.")
print("   The ranks are evenly spaced (1, 2, 3, ...) so they HIDE how big the real differences are.")

# --- Example 3: Interval - order and differences matter, but no true zero ---
heading("Example 3: INTERVAL scale (temperature in deg F)")
f_cool, f_warm = 40, 80
c_cool, c_warm = (f_cool - 32) * 5 / 9, (f_warm - 32) * 5 / 9
print(f"{f_warm} F / {f_cool} F = {f_warm / f_cool:.1f}   ... so is {f_warm} F 'twice as hot'?")
print(f"Same days in Celsius: {c_warm:.1f} C / {c_cool:.1f} C = {c_warm / c_cool:.1f}")
print("-> The ratio changes when we change units, so ratios are MEANINGLESS on an interval scale.")
print("   Why? 0 F is not 'no heat at all' - it's just a point on the scale (no true zero).")
print("   Differences DO work: 80 - 70 = 10 F is the same warming as 40 - 30 = 10 F.")

# --- Example 4: Ratio - has a true zero, so ratios make sense ---
heading("Example 4: RATIO scale (weight)")
w1, w2 = 10, 20
print(f"{w2} kg / {w1} kg = {w2 / w1:.1f}")
print(f"In pounds: {w2 * 2.2046:.2f} lb / {w1 * 2.2046:.2f} lb = {(w2 * 2.2046) / (w1 * 2.2046):.1f}")
print("-> Still 2 in any unit. 0 kg really means 'no weight', so '20 kg is twice 10 kg' is true.")

# --- Example 5: Frequency table and cumulative frequency (flowers) ---
heading("Example 5: Frequency distribution of flowers")
flowers = pd.Series(["rose", "lily", "sunflower", "rose", "lily", "lily",
                     "sunflower", "rose", "lily"], name="flower")
print("Raw data:", flowers.tolist())
freq = flowers.value_counts().reindex(["rose", "lily", "sunflower"])  # keep the lecture's order
freq_table = pd.DataFrame({"frequency": freq, "cumulative": freq.cumsum()})
print(freq_table.to_string())
print(f"-> Cumulative frequency adds up as we go: 3, 3+4 = 7, 7+2 = 9 = total flowers ({len(flowers)}).")

plt.figure(figsize=(6, 4))
plt.bar(freq.index, freq.values, color=["crimson", "royalblue", "gold"])
plt.ylabel("Frequency")
plt.title("Bar chart: flower counts (categorical data)")
save_plot("ch09_flowers_bar_chart.png")

# --- Example 6: Histogram (continuous data) + KDE curve ---
heading("Example 6: Histogram of ages with bins of 10, plus a KDE curve")
ages = np.array([10, 12, 14, 18, 24, 26, 30, 35, 36, 37, 40, 41, 42, 43, 50, 51])
bins = [10, 20, 30, 40, 50, 60]
counts, edges = np.histogram(ages, bins=bins)
for left, right, c in zip(edges[:-1], edges[1:], counts):
    print(f"  {int(left)}-{int(right) - 1}: {'#' * c} ({c})")
print("-> Each bar ('building') counts how many ages fall in that 10-year bin.")

plt.figure(figsize=(7, 4))
sns.histplot(ages, bins=bins, kde=True, color="steelblue", edgecolor="white")
plt.xlabel("Age")
plt.ylabel("Count")
plt.title("Histogram of ages + KDE (the smooth line = PDF = smoothed histogram)")
save_plot("ch09_ages_histogram_kde.png")
print("-> The smooth curve is a Kernel Density Estimate (KDE): a smoothed version of the histogram.")
print("   That smoothed shape is what people mean by the PDF (probability density function).")
print("   Bar chart = categories (discrete). Histogram = continuous numbers grouped into bins.")
