"""
Chapter 6: Population and Sample
================================

What you'll learn:
  - POPULATION = everyone you care about (size N). SAMPLE = the few you actually ask (size n).
  - A PARAMETER describes the population (mu, sigma); a STATISTIC describes a sample (x-bar, s).
  - How an exit poll estimates a whole state's vote from a small random sample.
  - Bigger samples give estimates that are closer to the truth (and wobble less).

Run:  python3 ch06_population_and_sample.py   (add --show to open the plots)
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
rng = np.random.default_rng(42)  # fixed seed -> same "random" numbers every run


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


# --- Example 1: Build the POPULATION (all voters of Goa) ---
heading("Example 1: The population - every voter in Goa")

N = 100_000                    # capital N = population size
votes_for_A = int(0.52 * N)    # exactly 52% voted for party A (in real life nobody knows this!)
# 1 = voted for party A, 0 = voted for someone else. Shuffle so they are mixed up.
population = np.array([1] * votes_for_A + [0] * (N - votes_for_A))
rng.shuffle(population)
true_share = population.mean()
print(f"Population size N = {N:,}")
print(f"TRUE share voting for party A = {true_share:.2%}  <- a PARAMETER (fixed, usually unknown)")

# --- Example 2: An exit poll = one random SAMPLE ---
heading("Example 2: The exit poll - a random sample of n = 1,000")

n = 1_000                      # small n = sample size
sample = rng.choice(population, size=n, replace=False)
estimate = sample.mean()
print(f"Reporters ask n = {n:,} random voters. {sample.sum()} say 'party A'.")
print(f"Estimated share = {sample.sum()} / {n} = {estimate:.2%}  <- a STATISTIC (changes with each sample)")
print(f"Error = {estimate - true_share:+.2%}")
print(f"-> By asking only {n / N:.0%} of voters, the poll lands within about "
      f"{abs(estimate - true_share) * 100:.1f} percentage points of the truth.")

# --- Example 3: Parameter (mu, sigma) vs statistic (x-bar, s) using voter ages ---
heading("Example 3: Parameter vs statistic (voter ages)")

ages = np.clip(rng.normal(42, 14, size=N), 18, 95).round()
mu = ages.mean()                 # population mean
sigma = ages.std(ddof=0)         # population SD: divide by N
age_sample = rng.choice(ages, size=n, replace=False)
x_bar = age_sample.mean()        # sample mean
s = age_sample.std(ddof=1)       # sample SD: divide by n - 1 (chapter 11 explains why)
print(f"{'':22}{'Population (parameter)':>24}{'Sample (statistic)':>22}")
print(f"{'Size':22}{'N = ' + format(N, ','):>24}{'n = ' + format(n, ','):>22}")
print(f"{'Mean':22}{'mu = ' + format(mu, '.2f'):>24}{'x-bar = ' + format(x_bar, '.2f'):>22}")
print(f"{'Standard deviation':22}{'sigma = ' + format(sigma, '.2f'):>24}{'s = ' + format(s, '.2f'):>22}")
print("-> Greek letters (mu, sigma) = population. Latin letters (x-bar, s) = sample.")
print("   The sample values are close to, but not exactly, the population values.")

# --- Example 4: Bigger samples -> better estimates ---
heading("Example 4: How the estimate improves as n grows")

sample_sizes = [50, 200, 1000, 5000]
repeats = 500  # run each poll 500 times to see how much it wobbles
all_estimates = []
print(f"{'n':>6}{'one poll':>12}{'typical error (500 polls)':>30}")
for size in sample_sizes:
    estimates = np.array([rng.choice(population, size=size, replace=False).mean()
                          for _ in range(repeats)])
    all_estimates.append(estimates)
    typical_error = np.mean(np.abs(estimates - true_share))
    print(f"{size:>6}{estimates[0]:>12.2%}{typical_error * 100:>26.2f} pts")
print("-> With n = 50 a poll can easily miss by 5+ points; with n = 5,000 it is usually within 1 point.")
print("   Quadrupling n roughly halves the typical error (error shrinks like 1 / sqrt(n)).")

plt.figure(figsize=(8, 4.5))
plt.boxplot([e * 100 for e in all_estimates])
plt.xticks(range(1, len(sample_sizes) + 1), [str(s) for s in sample_sizes])
plt.axhline(true_share * 100, color="red", linestyle="--", label="true share = 52%")
plt.xlabel("Sample size n")
plt.ylabel("Estimated % voting for party A")
plt.title("500 exit polls at each sample size: bigger n -> tighter estimates")
plt.legend()
save_plot("ch06_sample_size_vs_accuracy.png")
