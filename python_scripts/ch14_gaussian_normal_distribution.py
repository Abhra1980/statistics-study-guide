"""
Chapter 14: Gaussian (Normal) Distribution, Z-scores, Standardization and Normalization
======================================================================================

What you'll learn:
  - The bell curve and the 68-95-99.7 (empirical) rule, checked with 100,000 simulated values.
  - Z-score = (x - mean) / SD = "how many SDs away from the mean is x?"
  - Standardization turns any normal distribution into the STANDARD normal (mean 0, SD 1).
  - Using z-scores to compare things on different scales (cricket scores from two years).
  - Standardization (z-score) vs normalization (min-max to 0..1), incl. image pixels / 255.

Run:  python3 ch14_gaussian_normal_distribution.py   (add --show to open the plots)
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


# --- Example 1: The empirical rule (68 - 95 - 99.7) ---
heading("Example 1: The 68-95-99.7 rule, checked by simulation")
mu, sigma = 170, 10  # e.g. heights in cm
heights = rng.normal(mu, sigma, size=100_000)
print(f"Simulated 100,000 heights: mean = {heights.mean():.2f}, SD = {heights.std():.2f}")
print(f"{'within':<10}{'range':<18}{'simulated':>11}{'exact':>9}")
for k in [1, 2, 3]:
    lo, hi = mu - k * sigma, mu + k * sigma
    simulated = np.mean((heights >= lo) & (heights <= hi)) * 100
    exact = (stats.norm.cdf(k) - stats.norm.cdf(-k)) * 100
    print(f"{k} SD{'':<6}{lo:.0f} to {hi:.0f} cm{'':<5}{simulated:>10.2f}%{exact:>8.2f}%")
print("-> About 68% of values lie within 1 SD of the mean, 95% within 2 SD, 99.7% within 3 SD.")

plt.figure(figsize=(8, 4.5))
plt.hist(heights, bins=100, density=True, color="lightgray")
xs = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 400)
plt.plot(xs, stats.norm.pdf(xs, mu, sigma), color="black")
for k, colour in [(3, "#fde0dd"), (2, "#fa9fb5"), (1, "#c51b8a")]:
    band = (xs >= mu - k * sigma) & (xs <= mu + k * sigma)
    plt.fill_between(xs[band], stats.norm.pdf(xs[band], mu, sigma), color=colour, alpha=0.8,
                     label=f"within {k} SD")
plt.xlabel("Height (cm)")
plt.ylabel("Density")
plt.title("Normal distribution: 68% / 95% / 99.7% within 1 / 2 / 3 SDs")
plt.legend()
save_plot("ch14_empirical_rule.png")

# --- Example 2: Z-scores ---
heading("Example 2: Z-scores (mean 4, SD 1)")
mean, sd = 4, 1
for x in [4.75, 3.75]:
    z = (x - mean) / sd
    side = "right (above)" if z > 0 else "left (below)"
    print(f"z({x}) = ({x} - {mean}) / {sd} = {z:+.2f}  -> {abs(z)} SD to the {side} of the mean")

# --- Example 3: Standardization -> standard normal distribution ---
heading("Example 3: Standardizing turns the bell curve into mean 0, SD 1")
ticks = np.arange(1, 8)
print("Think of 1..7 as the tick marks on a bell curve whose mean is 4 and SD is 1:")
print("  x :", ticks.tolist())
print("  z :", ((ticks - mean) / sd).astype(int).tolist())
print("-> 1 becomes -3, 4 becomes 0, 7 becomes +3. (These are POSITIONS on the curve, not a data")
print("   set - the list 1..7 by itself has an SD of 2, not 1.)")
sample = rng.normal(4, 1, size=10_000)
z_sample = (sample - sample.mean()) / sample.std()
print(f"\nReal data: 10,000 values with mean {sample.mean():.2f}, SD {sample.std():.2f}")
print(f"After z-scoring:        mean {z_sample.mean():.2f}, SD {z_sample.std():.2f}")
print(f"scipy.stats.zscore gives the same first values: {np.round(stats.zscore(sample)[:3], 3).tolist()}"
      f" vs {np.round(z_sample[:3], 3).tolist()}")
print("-> That is the STANDARD normal distribution: mean 0, SD 1.")

# --- Example 4: Comparing cricket seasons with z-scores ---
heading("Example 4: Which season was better? (cricket team scores)")
seasons = {"2021": (250, 10, 240), "2020": (260, 12, 245)}  # (average, SD, our score)
for year, (avg, s, score) in seasons.items():
    z = (score - avg) / s
    print(f"{year}: average {avg}, SD {s}, our score {score} -> z = ({score} - {avg}) / {s} = {z:+.2f}")
print("-> 245 is the bigger raw number, but in 2020 we were 1.25 SDs below average, versus only")
print("   1 SD below in 2021. Relative to the competition, the 2021 performance was better.")

# --- Example 5: Standardization vs normalization ---
heading("Example 5: Standardization (z-score) vs normalization (min-max)")
df = pd.DataFrame({"age_yrs": [24, 25, 26, 27], "salary": [40_000, 50_000, 60_000, 70_000],
                   "weight_kg": [45, 60, 70, 80]})
print("Original (very different scales):")
print(df.to_string(index=False))
standardized = (df - df.mean()) / df.std(ddof=0)     # each column -> mean 0, SD 1
normalized = (df - df.min()) / (df.max() - df.min())  # each column -> between 0 and 1
print("\nStandardized: (x - mean) / SD  ->  mean 0, SD 1")
print(standardized.round(3).to_string(index=False))
print("\nNormalized (min-max): (x - min) / (max - min)  ->  between 0 and 1")
print(normalized.round(3).to_string(index=False))
print("-> Now age, salary and weight are on comparable scales, which many ML models need.")

try:
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    same_z = np.allclose(StandardScaler().fit_transform(df), standardized)
    same_mm = np.allclose(MinMaxScaler().fit_transform(df), normalized)
    print(f"sklearn check: StandardScaler matches = {same_z}, MinMaxScaler matches = {same_mm}")
except ImportError:
    print("(scikit-learn is not installed, so we skip the optional StandardScaler/MinMaxScaler check.)")

# --- Example 6: Normalizing image pixels ---
heading("Example 6: Image pixels 0-255 -> 0-1")
pixels = np.array([0, 64, 128, 191, 255])
print("pixels       :", pixels.tolist())
print("pixels / 255 :", np.round(pixels / 255, 3).tolist())
print("-> Pixels already have a known min (0) and max (255), so min-max is just dividing by 255.")
