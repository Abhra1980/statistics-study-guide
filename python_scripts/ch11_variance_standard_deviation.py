"""
Chapter 11: Measures of Dispersion - Variance and Standard Deviation
====================================================================

What you'll learn:
  - Two data sets can share the same mean but have very different SPREAD.
  - Variance = the average squared distance from the mean; SD = its square root.
  - Population variance divides by N (numpy ddof=0); sample variance divides by n - 1 (ddof=1).
  - Why we divide by n - 1 (Bessel's correction), in plain words and with a simulation.
  - Using the SD as a ruler: "5 is about 1.6 standard deviations above the mean".

Run:  python3 ch11_variance_standard_deviation.py   (add --show to open the plots)
"""
import sys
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


# --- Example 1: Same mean, different spread ---
heading("Example 1: Same mean, different spread")
a = np.array([1, 1, 2, 2, 4])
b = np.array([2, 2, 2, 2, 2])
for name, d in [("A", a), ("B", b)]:
    print(f"Data {name} = {d.tolist()}: mean = {d.mean():.1f}, variance = {d.var(ddof=0):.1f}")
print("-> Both average 2, but A's values are spread out (variance 1.2) while B's are identical (0).")
print("   The mean alone can't tell them apart - that's why we need a measure of spread.")

# --- Example 2: Variance step by step ---
heading("Example 2: Variance step by step for [1, 2, 2, 3, 4, 5]")
x = np.array([1, 2, 2, 3, 4, 5])
mean = x.mean()
table = pd.DataFrame({"x": x, "x - mean": x - mean, "(x - mean)^2": (x - mean) ** 2})
print(f"Step 1: mean = {x.sum()} / {len(x)} = {mean:.2f}")
print("Step 2 & 3: distance from the mean, then square it (so negatives don't cancel positives):")
print(table.round(2).to_string(index=False))
ss = table["(x - mean)^2"].sum()
print(f"Step 4: add up the squares = {ss:.2f}")

pop_var = ss / len(x)
sample_var = ss / (len(x) - 1)
print(f"\nPopulation variance (sigma^2) = {ss:.2f} / N     = {ss:.2f} / {len(x)} = {pop_var:.2f}")
print(f"Sample variance     (s^2)     = {ss:.2f} / (n-1) = {ss:.2f} / {len(x) - 1} = {sample_var:.2f}")
print(f"numpy check: np.var(ddof=0) = {np.var(x, ddof=0):.2f},  np.var(ddof=1) = {np.var(x, ddof=1):.2f}")

pop_sd = np.sqrt(pop_var)
print(f"\nStandard deviation = sqrt(variance) = sqrt({pop_var:.4f}) = {pop_sd:.3f}"
      f"   (np.std(ddof=0) = {np.std(x, ddof=0):.3f})")
print("   (The lecture rounds the variance to 1.81 first and gets 1.345; unrounded it is 1.344.)")
print(f"-> On average a value sits about {pop_sd:.2f} away from the mean of {mean:.2f}.")

# --- Example 3: Using the SD as a ruler ---
heading("Example 3: The SD as a ruler")
low, high = mean - pop_sd, mean + pop_sd
print(f"1 SD band: {mean:.2f} - {pop_sd:.2f} = {low:.2f}   to   {mean:.2f} + {pop_sd:.2f} = {high:.2f}")
print("   (The lecture writes 4.17 because it adds the already-rounded 2.83 + 1.34.)")
print(f"2 SD band: {mean - 2 * pop_sd:.2f} to {mean + 2 * pop_sd:.2f}")
inside = x[(x >= low) & (x <= high)]
print(f"Values within 1 SD of the mean: {inside.tolist()} ({len(inside)} of {len(x)})")
how_far = (5 - mean) / pop_sd
print(f"The value 5 is (5 - {mean:.2f}) / {pop_sd:.3f} = {how_far:.2f} SDs above the mean.")
print(f"-> So we can say '5 lies about {how_far:.1f} standard deviations to the right of the mean'.")

# --- Example 4: Why divide by n - 1? (Bessel's correction) ---
heading("Example 4: Why the sample variance divides by n - 1")
print("Plain-words reason: a sample's values huddle closer to THEIR OWN mean than to the true")
print("population mean, so squared distances from x-bar come out a little too small.")
print("Dividing by n - 1 instead of n nudges the answer up just enough to fix that bias.")
rng = np.random.default_rng(42)
true_var = 100.0  # population: normal with SD 10 -> variance 100
samples = rng.normal(50, 10, size=(20_000, 5))  # 20,000 small samples of n = 5
avg_div_n = samples.var(axis=1, ddof=0).mean()
avg_div_n1 = samples.var(axis=1, ddof=1).mean()
print(f"\nTrue population variance           = {true_var:.1f}")
print(f"Average of 20,000 sample variances, divide by n     = {avg_div_n:.1f}  (too small)")
print(f"Average of 20,000 sample variances, divide by n - 1 = {avg_div_n1:.1f}  (about right)")
print("-> With n = 5, dividing by n underestimates by about 20% (4/5). n - 1 removes that bias.")

# --- Picture: small spread vs large spread ---
fig, ax = plt.subplots(figsize=(8, 4))
for sd, colour in [(10, "steelblue"), (50, "darkorange")]:
    xs = np.linspace(-200, 200, 400)
    ax.plot(xs, np.exp(-xs ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi)), color=colour,
            label=f"SD = {sd} (variance = {sd ** 2})")
ax.set_title("Same mean (0), different spread: bigger SD -> flatter, wider curve")
ax.set_xlabel("Value")
ax.set_ylabel("Density")
ax.legend()
save_plot("ch11_small_vs_large_spread.png")
