"""
Chapter 22: Confidence Intervals
================================

What you'll learn:
  - A POINT estimate is one best guess (the sample mean); an INTERVAL gives a range of plausible values.
  - CI = point estimate +/- margin of error, where margin = critical value * standard error.
  - When the population SD (sigma) is known, use z (1.96 for 95%).
  - When sigma is unknown, use the sample SD (s) and a t critical value (wider for small samples).
  - What "95% confident" really means: about 95 out of 100 such intervals catch the true mean.

Run:  python3 ch22_confidence_interval.py   (add --show to open the plots)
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


# --- Example 1: Point estimate ---
heading("Example 1: Point estimate")
print("On the CAT quant section, a sample of 25 students averaged 520.")
print("Point estimate of the population mean = sample mean = 520.")
print("-> A single number is almost surely a bit off. A confidence interval says HOW far off it might be.")

# --- Example 2: CI when sigma is known (z interval) ---
heading("Example 2: 95% CI with known sigma (z)")
sigma, n, x_bar, conf = 100, 25, 520, 0.95
z_crit = stats.norm.ppf(1 - (1 - conf) / 2)   # 1.96 for 95%
se = sigma / np.sqrt(n)                       # standard error = 100 / 5 = 20
margin = z_crit * se
print(f"sigma = {sigma}, n = {n}, x-bar = {x_bar}, confidence = {conf:.0%}")
print(f"z critical = norm.ppf(0.975) = {z_crit:.2f}")
print(f"Standard error = sigma / sqrt(n) = {sigma} / {np.sqrt(n):.0f} = {se:.0f}")
print(f"Margin of error = {z_crit:.2f} * {se:.0f} = {margin:.1f}")
print(f"CI = {x_bar} +/- {margin:.1f} = ({x_bar - margin:.1f}, {x_bar + margin:.1f})")
lo, hi = stats.norm.interval(conf, loc=x_bar, scale=se)
print(f"scipy one-liner: stats.norm.interval(0.95, loc=520, scale=20) = ({lo:.1f}, {hi:.1f})")
print("-> We're 95% confident the true average CAT quant score is between 480.8 and 559.2.")

# --- Example 3: CI when sigma is unknown (t interval) ---
heading("Example 3: 95% CI with sigma UNKNOWN (use s and the t distribution)")
s = 80
df = n - 1
t_crit = stats.t.ppf(1 - (1 - conf) / 2, df)
se_t = s / np.sqrt(n)
margin_t = t_crit * se_t
print(f"Sample SD s = {s}, degrees of freedom = n - 1 = {df}")
print(f"t critical = t.ppf(0.975, df={df}) = {t_crit:.3f}   (bigger than 1.96: extra caution)")
print(f"Standard error = s / sqrt(n) = {s} / {np.sqrt(n):.0f} = {se_t:.0f}")
print(f"Margin of error = {t_crit:.3f} * {se_t:.0f} = {margin_t:.2f}")
print(f"CI = {x_bar} +/- {margin_t:.2f} = ({x_bar - margin_t:.2f}, {x_bar + margin_t:.2f})")
lo_t, hi_t = stats.t.interval(conf, df, loc=x_bar, scale=se_t)
print(f"scipy one-liner: stats.t.interval(0.95, 24, loc=520, scale=16) = ({lo_t:.2f}, {hi_t:.2f})")
print("-> Because we had to ESTIMATE the spread, we use t, which gives a slightly wider safety margin.")

# --- Example 4: What does "95% confident" mean? Simulation ---
heading("Example 4: 1,000 samples -> how many intervals catch the true mean?")
true_mu, true_sigma, n_sim, n_samples = 500, 100, 25, 1000
caught = 0
intervals = []
for _ in range(n_samples):
    sample = rng.normal(true_mu, true_sigma, size=n_sim)
    m = sample.mean()
    half = stats.t.ppf(0.975, n_sim - 1) * sample.std(ddof=1) / np.sqrt(n_sim)
    intervals.append((m - half, m + half))
    caught += (m - half) <= true_mu <= (m + half)
print(f"True population mean = {true_mu}. Drew {n_samples:,} samples of n = {n_sim}, built a 95% CI from each.")
print(f"Intervals that contain the true mean: {caught} of {n_samples} = {caught / n_samples:.1%}")
print("-> '95% confidence' is about the METHOD: about 95% of intervals built this way catch the truth.")
print("   Any single interval either contains it or not - we just don't know which.")

plt.figure(figsize=(9, 5))
for i, (a, b) in enumerate(intervals[:50]):
    hit = a <= true_mu <= b
    plt.plot([a, b], [i, i], color="steelblue" if hit else "crimson", lw=2)
plt.axvline(true_mu, color="black", linestyle="--", label=f"true mean = {true_mu}")
plt.xlabel("CAT-style score")
plt.ylabel("Sample number")
plt.title("First 50 of 1,000 95% intervals (red = missed the true mean)")
plt.legend()
save_plot("ch22_confidence_intervals_simulation.png")
