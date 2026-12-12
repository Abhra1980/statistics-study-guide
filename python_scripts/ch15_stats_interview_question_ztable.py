"""
Chapter 15: Stats Interview Question - Using the Z-table (+ practical EDA in Python)
===================================================================================

What you'll learn:
  - How to answer "what % of values are above / below x?" with a z-score and a z-table.
  - scipy's norm.cdf (area to the LEFT), norm.sf (area to the RIGHT) and norm.ppf (reverse lookup).
  - Why norm.ppf(0.975) = 1.96 (the famous 95% number).
  - Quick exploratory analysis: mean / median / mode, box plot, histogram + KDE (tips data),
    and checking whether a column looks normal (iris sepal width).

Run:  python3 ch15_stats_interview_question_ztable.py   (add --show to open the plots)
"""
import socket
import statistics
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
socket.setdefaulttimeout(10)  # don't hang forever if there is no internet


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


def load_tips():
    """seaborn downloads 'tips' from the internet; fall back to a look-alike if offline."""
    try:
        df = sns.load_dataset("tips")
        print("(Loaded the real 'tips' dataset via seaborn.)")
        return df
    except Exception as err:
        print(f"(Could not download 'tips': {type(err).__name__}. Using a generated stand-in, "
              "so numbers will differ a little from the lecture.)")
        bills = np.round(rng.gamma(shape=2.5, scale=6.7, size=244) + 3, 2)  # right-skewed like real bills
        return pd.DataFrame({"total_bill": bills})


def load_iris():
    """Try seaborn (internet), then scikit-learn (bundled offline), then a generated stand-in."""
    try:
        df = sns.load_dataset("iris")
        print("(Loaded the real 'iris' dataset via seaborn.)")
        return df
    except Exception:
        pass
    try:
        from sklearn.datasets import load_iris as sk_load_iris
        raw = sk_load_iris(as_frame=True).frame
        print("(No internet: loaded the real 'iris' dataset from scikit-learn instead.)")
        return raw.rename(columns={"sepal length (cm)": "sepal_length", "sepal width (cm)": "sepal_width"})
    except Exception:
        print("(Could not load 'iris'. Using a generated stand-in, so the numbers will differ from "
              "the lecture's 5.1 and 6.4.)")
        return pd.DataFrame({"sepal_length": rng.normal(5.84, 0.83, 150).round(1),
                             "sepal_width": rng.normal(3.06, 0.44, 150).round(1)})


# --- Example 1: % of values ABOVE 4.25 when mean = 4, SD = 1 ---
heading("Example 1: What % of values are above 4.25? (mean 4, SD 1)")
z = (4.25 - 4) / 1
area_left = stats.norm.cdf(z)  # what a z-table gives you: area to the LEFT of z
print(f"Step 1: z = (4.25 - 4) / 1 = {z}")
print(f"Step 2: z-table at 0.25 -> area to the LEFT = {area_left:.4f}")
print(f"Step 3: area to the RIGHT = 1 - {area_left:.4f} = {1 - area_left:.4f}")
print(f"One-liner: stats.norm.sf(0.25) = {stats.norm.sf(z):.4f}   (sf = 'survival function' = right tail)")
print(f"-> About {(1 - area_left) * 100:.0f}% of the values are above 4.25.")

# --- Example 2: IQ below 85 (mean 100, SD 15) ---
heading("Example 2: What % of people have an IQ below 85? (mean 100, SD 15)")
z = (85 - 100) / 15
print(f"z = (85 - 100) / 15 = {z:.0f}")
print(f"stats.norm.cdf({z:.0f}) = {stats.norm.cdf(z):.4f}")
print(f"Shortcut without z: stats.norm.cdf(85, loc=100, scale=15) = {stats.norm.cdf(85, 100, 15):.4f}")
print(f"-> About {stats.norm.cdf(z) * 100:.1f}% of people score below 85.")

# --- Example 3: A tiny z-table, and reading it backwards with ppf ---
heading("Example 3: A mini z-table, and the reverse lookup")
print(f"{'z':>6}{'area to the left':>20}")
for zz in [-2, -1.96, -1, -0.25, 0, 0.25, 0.75, 1, 1.645, 1.96, 2, 3]:
    print(f"{zz:>6}{stats.norm.cdf(zz):>20.4f}")
print(f"\nReverse: which z has 97.5% to its left? stats.norm.ppf(0.975) = {stats.norm.ppf(0.975):.2f}")
print("-> 2.5% in each tail leaves 95% in the middle: that's where '1.96' in 95% intervals comes from.")

# --- Example 4: Practical EDA on the tips data ---
heading("Example 4: Exploring 'total_bill' from the tips dataset")
tips = load_tips()
bill = tips["total_bill"]
print(f"mean   = {bill.mean():.2f}")
print(f"median = {bill.median():.2f}")
most_common = statistics.mode(bill)
print(f"mode   = {most_common:.2f}   (statistics.mode: the most frequent bill, "
      f"appears {(bill == most_common).sum()} times)")
print("-> mean > median: a few big bills pull the average up (the data is right-skewed).")

# --- Example 5: Does iris sepal width look normal? Percentiles of sepal length ---
heading("Example 5: iris - sepal width looks normal; percentiles of sepal length")
iris = load_iris()
q25, q75 = np.percentile(iris["sepal_length"], [25, 75])
print(f"np.percentile(sepal_length, [25, 75]) = [{q25:.1f}, {q75:.1f}]")
print(f"-> A quarter of the flowers have sepals shorter than {q25:.1f} cm; a quarter longer than {q75:.1f} cm.")
sw = iris["sepal_width"]
print(f"sepal_width: mean {sw.mean():.2f}, median {sw.median():.2f}, skew {stats.skew(sw):.2f}")
print("-> Mean is close to median and skew is close to 0: a roughly symmetric, bell-shaped column.")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].boxplot(bill)
axes[0].set_xticks([])
axes[0].set_title("tips: total_bill box plot")
sns.histplot(bill, kde=True, ax=axes[1], color="steelblue")
axes[1].set_title("tips: total_bill (right-skewed)")
sns.histplot(sw, kde=True, ax=axes[2], color="seagreen")
axes[2].set_title("iris: sepal_width (looks normal)")
save_plot("ch15_tips_and_iris_eda.png")
