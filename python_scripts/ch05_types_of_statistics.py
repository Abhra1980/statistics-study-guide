"""
Chapter 5: Types of Statistics - Descriptive vs Inferential
===========================================================

What you'll learn:
  - Descriptive statistics = organising and summarising the data you have.
  - Inferential statistics = using measured (sample) data to form conclusions about more.
  - pandas' describe() is a one-line descriptive summary.
  - A one-sample t-test is an inferential tool: "is our class different from the college?"
  - How to read a p-value with the correct rule (p <= alpha -> reject H0).

Run:  python3 ch05_types_of_statistics.py   (add --show to open the plots)
"""
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


marks = pd.Series([84, 86, 78, 72, 75, 65, 80, 81, 92, 95, 96, 97], name="marks")

# --- Example 1: Descriptive statistics with describe() ---
heading("Example 1: DESCRIPTIVE - summarise our class's marks")
print("Marks:", marks.tolist())
print("\nmarks.describe() gives count, mean, std, min, quartiles and max in one go:")
print(marks.describe().round(2).to_string())
print(f"\n-> Our class averaged {marks.mean():.2f}%, lowest {marks.min()}, highest {marks.max()}.")
print("   Everything here only DESCRIBES these 12 students. No conclusion about anyone else.")

# --- Example 2: Inferential statistics with a one-sample t-test ---
heading("Example 2: INFERENTIAL - is our class different from the college average?")

# Question: the college says its average maths mark is 80. Our class got 83.42.
# Is that difference REAL, or could it easily happen by luck with only 12 students?
college_avg = 80
alpha = 0.05  # our tolerance for a false alarm (5%)
print("H0 (null hypothesis)       : our class's true average = 80 (no real difference)")
print("H1 (alternative hypothesis): our class's true average != 80")
print(f"Significance level alpha   = {alpha}")

# The t statistic BY HAND: (sample mean - claimed mean) / (sample SD / sqrt(n))
n = len(marks)
x_bar = marks.mean()
s = marks.std(ddof=1)               # sample standard deviation
standard_error = s / np.sqrt(n)     # how much a sample mean typically wobbles
t_by_hand = (x_bar - college_avg) / standard_error
p_by_hand = 2 * stats.t.sf(abs(t_by_hand), df=n - 1)  # two-sided: both tails
print(f"\nBy hand: x-bar = {x_bar:.2f}, s = {s:.2f}, n = {n}")
print(f"         standard error = s / sqrt(n) = {s:.2f} / {np.sqrt(n):.3f} = {standard_error:.3f}")
print(f"         t = ({x_bar:.2f} - {college_avg}) / {standard_error:.3f} = {t_by_hand:.3f}")
print(f"         p-value (two-sided, df = {n - 1}) = {p_by_hand:.4f}")

# The same thing with ONE line of scipy:
result = stats.ttest_1samp(marks, popmean=college_avg)
print(f"\nscipy.stats.ttest_1samp -> t = {result.statistic:.3f}, p = {result.pvalue:.4f}  (same answer)")

# The decision rule (memorise this!): p <= alpha -> reject H0; p > alpha -> fail to reject H0.
if result.pvalue <= alpha:
    print(f"\nDecision: p = {result.pvalue:.3f} <= {alpha} -> REJECT H0.")
    print("-> Our class's average really does seem different from 80.")
else:
    print(f"\nDecision: p = {result.pvalue:.3f} > {alpha} -> FAIL TO REJECT H0.")
    print(f"-> A {x_bar - college_avg:.1f}-mark gap is easy to get by luck with only {n} students, so we have no strong")
    print("   evidence that our class is different from the college average of 80.")
print("\nMeaning of p: IF the true average really were 80, a sample at least this far from 80")
print(f"would turn up about {result.pvalue * 100:.0f}% of the time. (It is NOT the chance that H0 is true.)")

plt.figure(figsize=(7, 3))
plt.scatter(marks, np.zeros(n), s=80, alpha=0.7, color="steelblue", label="each student's marks")
plt.axvline(x_bar, color="red", linestyle="--", label=f"our class mean = {x_bar:.2f}")
plt.axvline(college_avg, color="green", linestyle=":", label="college average = 80")
plt.yticks([])
plt.xlabel("Marks (%)")
plt.title("Descriptive (the dots) vs inferential (is red really different from green?)")
plt.legend(loc="upper left", fontsize=8)
save_plot("ch05_class_vs_college.png")

heading("Summary")
print("Descriptive : describe() -> 'our class averaged 83.42%'.")
print(f"Inferential : t-test -> 'with p = {result.pvalue:.2f}, we cannot claim our class differs from 80'.")
