"""
Chapter 27: Covariance, Pearson Correlation and Spearman Rank Correlation
=========================================================================

What you'll learn:
  - Covariance tells the DIRECTION two variables move together (+ together, - opposite).
  - Covariance depends on units (cm vs m), so its size is hard to interpret.
  - Pearson r rescales covariance to -1..+1: strength of a STRAIGHT-LINE relationship.
  - Spearman rho = Pearson on the RANKS: catches any always-up (or always-down) relationship.
  - A correlation matrix for a whole table with df.corr().

Run:  python3 ch27_covariance_pearson_spearman.py   (add --show to open the plots)
"""
import socket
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


def covariance_by_hand(x, y):
    """Sample covariance: average of (x - x-bar) * (y - y-bar), dividing by n - 1."""
    return np.sum((x - x.mean()) * (y - y.mean())) / (len(x) - 1)


# --- Example 1: Positive and negative covariance ---
heading("Example 1: Covariance - do two things move together?")
weight = np.array([50, 60, 70, 80, 90])        # kg
height = np.array([160, 170, 180, 190, 200])   # cm
study = np.array([2, 3, 4])                    # hours studied
play = np.array([6, 4, 3])                     # hours played
cov_wh = covariance_by_hand(weight, height)
cov_sp = covariance_by_hand(study, play)
print(f"Weight {weight.tolist()} vs height {height.tolist()}")
print(f"  cov by hand = {cov_wh:.1f},  np.cov = {np.cov(weight, height)[0, 1]:.1f}  -> positive: both go up together")
print(f"Study hours {study.tolist()} vs play hours {play.tolist()}")
print(f"  cov by hand = {cov_sp:.2f},  np.cov = {np.cov(study, play)[0, 1]:.2f}  -> negative: one up, other down")

# --- Example 2: Covariance depends on units; correlation does not ---
heading("Example 2: Change cm to metres - covariance changes, correlation doesn't")
height_m = height / 100
print(f"cov(weight, height in cm) = {np.cov(weight, height)[0, 1]:.2f}")
print(f"cov(weight, height in m)  = {np.cov(weight, height_m)[0, 1]:.2f}   <- 100x smaller, same data!")
print(f"Pearson r (cm) = {np.corrcoef(weight, height)[0, 1]:.3f},  Pearson r (m) = {np.corrcoef(weight, height_m)[0, 1]:.3f}")
print("-> Covariance gives the direction but its size depends on units. Correlation fixes that.")

# --- Example 3: Pearson correlation ---
heading("Example 3: Pearson correlation r = cov(x, y) / (SD_x * SD_y)")
r_hand = cov_sp / (study.std(ddof=1) * play.std(ddof=1))
r_scipy, p_val = stats.pearsonr(study, play)
print(f"Study vs play: r by hand = {r_hand:.3f}, np.corrcoef = {np.corrcoef(study, play)[0, 1]:.3f}, "
      f"scipy.pearsonr = {r_scipy:.3f}")
print("-> r is always between -1 and +1. Close to -1: a strong 'one up, other down' straight line.")

# --- Example 4: Pearson vs Spearman on a curve ---
heading("Example 4: A curved (but always increasing) relationship")
x = np.arange(1, 13)
y = np.exp(0.45 * x)
pearson_r = stats.pearsonr(x, y)[0]
spearman_rho = stats.spearmanr(x, y)[0]
print("x = 1..12, y = exp(0.45 * x)   (y always goes up, but faster and faster)")
print(f"Pearson r    = {pearson_r:.3f}  (only measures how STRAIGHT the line is)")
print(f"Spearman rho = {spearman_rho:.3f}  (measures whether the ORDER always agrees)")
print("-> y never goes down when x goes up, so the ranks match perfectly: rho = 1.")

# --- Example 5: Spearman by hand with ranks ---
heading("Example 5: Spearman by hand - Pearson on the ranks")
heights = pd.Series([180, 170, 160, 150, 145])
weights = pd.Series([85, 75, 62, 60, 55])
ranks = pd.DataFrame({"height": heights, "rank_h": heights.rank(), "weight": weights, "rank_w": weights.rank()})
print(ranks.to_string(index=False))
rho_hand = np.corrcoef(ranks["rank_h"], ranks["rank_w"])[0, 1]
print(f"Pearson of the ranks = {rho_hand:.2f};  scipy.spearmanr = {stats.spearmanr(heights, weights)[0]:.2f}")
print("-> The tallest person is also the heaviest, and so on down: identical ranks, rho = 1.")

# --- Example 6: Correlation matrix of a real data set ---
heading("Example 6: Correlation matrix with df.corr() (iris)")
try:
    iris = sns.load_dataset("iris")
    print("(Loaded the real 'iris' dataset via seaborn.)")
except Exception as err:
    print(f"(Could not download 'iris': {type(err).__name__}. Using a generated stand-in.)")
    rng = np.random.default_rng(42)
    petal_length = rng.uniform(1, 7, 150)
    iris = pd.DataFrame({"sepal_length": 4.3 + 0.4 * petal_length + rng.normal(0, 0.35, 150),
                         "sepal_width": 3.4 - 0.1 * petal_length + rng.normal(0, 0.4, 150),
                         "petal_length": petal_length,
                         "petal_width": 0.4 * petal_length - 0.35 + rng.normal(0, 0.2, 150)})
numeric = iris.select_dtypes("number")  # correlation only makes sense for numeric columns
print("Pearson:")
print(numeric.corr().round(2).to_string())
print("\nSpearman:")
print(numeric.corr(method="spearman").round(2).to_string())
print("-> petal_length and petal_width move together very strongly (r close to +1).")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].scatter(weight, height, color="seagreen")
axes[0].set(title="Weight vs height: positive", xlabel="weight (kg)", ylabel="height (cm)")
axes[1].scatter(study, play, color="crimson")
axes[1].set(title="Study vs play: negative", xlabel="study hours", ylabel="play hours")
axes[2].scatter(x, y, color="steelblue")
axes[2].set(title=f"Curve: Pearson {pearson_r:.2f}, Spearman {spearman_rho:.1f}", xlabel="x", ylabel="exp(0.45x)")
save_plot("ch27_scatter_examples.png")

sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation matrix (Pearson)")
save_plot("ch27_correlation_heatmap.png")
