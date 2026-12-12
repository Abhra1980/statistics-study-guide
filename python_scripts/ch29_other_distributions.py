"""
Chapter 29: Other Distributions (+ Box-Cox, Q-Q plots, the Central Limit Theorem, ANOVA)
=======================================================================================

What you'll learn:
  - Log-normal: skewed data whose LOG is normal (incomes, prices).
  - Bernoulli (one yes/no trial), binomial (count of yeses in n trials), Poisson (count of events).
  - Pareto / power law and the 80/20 rule.
  - Box-Cox transform and Q-Q plots: making skewed data normal, and checking normality.
  - Central Limit Theorem: averages of samples look normal even when the data doesn't.
  - ANOVA (F-test) compares the means of 3+ groups in one test.

Run:  python3 ch29_other_distributions.py   (add --show to open the plots)
"""
import math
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
alpha = 0.05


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


# --- Example 1: Log-normal ---
heading("Example 1: Log-normal distribution (take the log -> normal)")
incomes = rng.lognormal(mean=10, sigma=0.8, size=10_000)  # e.g. monthly incomes
log_incomes = np.log(incomes)
print(f"incomes     : mean {incomes.mean():,.0f}, median {np.median(incomes):,.0f}, skew {stats.skew(incomes):.2f}")
print(f"log(incomes): mean {log_incomes.mean():.2f}, median {np.median(log_incomes):.2f}, skew {stats.skew(log_incomes):.2f}")
print("-> Raw incomes have a long right tail (skew well above 0). After log, skew is ~0: a bell curve.")

# --- Example 2: Bernoulli ---
heading("Example 2: Bernoulli distribution (one trial: success or failure)")
p, q = 0.3, 0.7
print(f"P(success) = p = {p}, P(failure) = q = 1 - p = {q}")
print(f"stats.bernoulli.pmf([0, 1], 0.3) = {np.round(stats.bernoulli.pmf([0, 1], p), 2).tolist()}")
print(f"mean = p = {p}, variance = p * q = {p * q:.2f}")
print("-> e.g. 'will this customer click the ad?' with a 30% click chance.")

# --- Example 3: Binomial ---
heading("Example 3: Binomial distribution (n = 10 coin tosses, p = 0.5)")
n, pb = 10, 0.5
k = np.arange(0, n + 1)
binom_pmf = stats.binom.pmf(k, n, pb)
print(f"By hand: P(5 heads) = C(10, 5) * 0.5^5 * 0.5^5 = {math.comb(10, 5)} / 1024 = {math.comb(10, 5) / 1024:.4f}")
print("stats.binom.pmf:", " ".join(f"{kk}:{pp:.3f}" for kk, pp in zip(k, binom_pmf)))
print("-> 5 heads is the most likely count (about 25%); 0 or 10 heads happen only 0.1% of the time.")

# --- Example 4: Poisson ---
heading("Example 4: Poisson distribution (lambda = 3 events per interval)")
lam = 3
ks = np.arange(0, 11)
pois_pmf = stats.poisson.pmf(ks, lam)
print(f"By hand: P(0 events) = e^-3 * 3^0 / 0! = {math.exp(-lam):.4f};  P(3) = e^-3 * 3^3 / 3! = "
      f"{math.exp(-lam) * lam ** 3 / math.factorial(3):.4f}")
print("stats.poisson.pmf:", " ".join(f"{kk}:{pp:.3f}" for kk, pp in zip(ks, pois_pmf)))
print("-> e.g. a shop gets 3 customers per 10 minutes on average; 2 or 3 is most likely, 8+ is rare.")

# --- Example 5: Pareto / power law and the 80/20 rule ---
heading("Example 5: Pareto (power law) and the 80/20 rule")
shape = 1.16  # this shape gives the classic 80/20 split
wealth = (rng.pareto(shape, size=100_000) + 1) * 1000  # minimum wealth 1000
sorted_w = np.sort(wealth)[::-1]
top20_share = sorted_w[: len(sorted_w) // 5].sum() / sorted_w.sum()
print(f"Share of all wealth held by the richest 20%: {top20_share:.1%} (in this sample)")
print(f"Theory for shape {shape}: 0.2 ** (1 - 1/shape) = {0.2 ** (1 - 1 / shape):.1%}")
print("-> A few huge values dominate the total. One random sample can stray from 80% because the")
print("   tail is so heavy, but the 'vital few vs trivial many' pattern is clear.")

# --- Example 6: Box-Cox transform ---
heading("Example 6: Box-Cox transform (make skewed data more normal)")
transformed, best_lambda = stats.boxcox(incomes)
print(f"Box-Cox picked lambda = {best_lambda:.3f} (lambda near 0 means 'basically take the log')")
print(f"skew before = {stats.skew(incomes):.2f}, skew after = {stats.skew(transformed):.2f}")
print("-> Box-Cox searches for the power transform that makes the data most bell-shaped.")

# --- Example 7: Q-Q plots ---
heading("Example 7: Q-Q plot - is it normal?")
normal_data = rng.normal(50, 10, size=500)
skewed_data = rng.exponential(10, size=500)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, d, name in [(axes[0], normal_data, "normal data"), (axes[1], skewed_data, "skewed (exponential) data")]:
    (_, _), (_, _, r) = stats.probplot(d, dist="norm", plot=ax)
    ax.set_title(f"Q-Q plot: {name} (fit r = {r:.3f})")
    print(f"{name:<28}: points-on-the-line r = {r:.3f}")
save_plot("ch29_qq_plots.png")
print("-> Points hugging the straight line = normal. A curved banana shape = skewed, not normal.")

# --- Example 8: Central Limit Theorem ---
heading("Example 8: Central Limit Theorem")
population = rng.exponential(scale=10, size=1_000_000)  # very skewed population, mean 10, SD 10
means = rng.choice(population, size=(2000, 30)).mean(axis=1)  # 2,000 samples of n = 30
print(f"Population: mean {population.mean():.2f}, SD {population.std():.2f}, skew {stats.skew(population):.2f}")
print(f"2,000 sample means (n = 30): mean {means.mean():.2f}, SD {means.std():.3f}, skew {stats.skew(means):.2f}")
print(f"Theory: SD of the means = sigma / sqrt(n) = {population.std():.2f} / sqrt(30) = {population.std() / np.sqrt(30):.3f}")
print("-> The averages pile up in a bell shape around the true mean, even though the data is skewed.")

# --- Example 9: ANOVA (F-test) for 3+ groups ---
heading("Example 9: ANOVA - do three teaching methods give the same average score?")
method_a, method_b, method_c = [72, 75, 78, 70, 74], [80, 85, 83, 79, 82], [71, 73, 76, 72, 75]
f_stat, p_anova = stats.f_oneway(method_a, method_b, method_c)
print(f"Means: A {np.mean(method_a):.1f}, B {np.mean(method_b):.1f}, C {np.mean(method_c):.1f}")
print(f"stats.f_oneway -> F = {f_stat:.2f}, p = {p_anova:.5f}")
verdict = "REJECT H0" if p_anova <= alpha else "FAIL TO REJECT H0"
print(f"H0: all three means are equal. p {'<=' if p_anova <= alpha else '>'} {alpha} -> {verdict}.")
print("-> At least one method's average differs (here, B). ANOVA says THAT they differ, not which one.")

# --- Overview picture ---
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
axes[0, 0].hist(incomes, bins=80, color="orange")
axes[0, 0].set_title("Log-normal incomes (right-skewed)")
axes[0, 1].hist(log_incomes, bins=80, color="seagreen")
axes[0, 1].set_title("log(incomes) -> normal")
axes[0, 2].bar(k, binom_pmf, color="steelblue")
axes[0, 2].set_title("Binomial n=10, p=0.5")
axes[1, 0].bar(ks, pois_pmf, color="purple")
axes[1, 0].set_title("Poisson lambda=3")
axes[1, 1].hist(wealth[wealth < 20_000], bins=80, color="crimson")
axes[1, 1].set_title("Pareto wealth (zoomed: < 20,000)")
axes[1, 2].hist(means, bins=40, color="teal")
axes[1, 2].set_title("CLT: 2,000 means of n=30 (exponential)")
save_plot("ch29_distributions_overview.png")
