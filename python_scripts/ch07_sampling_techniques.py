"""
Chapter 7: Sampling Techniques
==============================

What you'll learn:
  - Simple random sampling: everyone has an equal chance of being picked.
  - Stratified sampling: split the population into non-overlapping groups (strata), then
    sample from EACH group in proportion to its size.
  - Systematic sampling: pick every k-th person (like every 8th shopper at a mall).
  - Convenience sampling: ask whoever is easy to reach - quick, but often BIASED.
  - How to check a sample by comparing its average with the population's.

Run:  python3 ch07_sampling_techniques.py   (add --show to open the plots)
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


# --- Build a made-up town of 10,000 people (our POPULATION) ---
heading("The population: a made-up town of 10,000 people")
N = 10_000
age = rng.integers(0, 100, size=N)
gender = rng.choice(["Male", "Female"], size=N)
jobs = ["Engineer", "Doctor", "Teacher", "Data Scientist", "Shop owner"]
profession = np.where(age < 18, "Student",
                      np.where(age >= 60, "Retired", rng.choice(jobs, size=N)))
base_income = {"Student": 0, "Retired": 20_000, "Engineer": 60_000, "Doctor": 90_000,
                "Teacher": 40_000, "Data Scientist": 85_000, "Shop owner": 45_000}
income = np.array([base_income[p] for p in profession]) * rng.uniform(0.8, 1.2, size=N)
# Who "knows data science"? Mostly data scientists and some engineers.
chance_knows_ds = np.select([profession == "Data Scientist", profession == "Engineer",
                             profession == "Student"], [1.0, 0.4, 0.02], default=0.05)
knows_ds = rng.random(N) < chance_knows_ds

df = pd.DataFrame({"gender": gender, "age": age, "profession": profession,
                   "income": income.round(), "knows_data_science": knows_ds})
df["age_band"] = pd.cut(df["age"], bins=[0, 10, 20, 40, 100], right=False,
                        labels=["0-10", "10-20", "20-40", "40-100"])
print(df.head().to_string())
pop_mean = df["income"].mean()
print(f"\nPopulation mean income (the truth we want to estimate) = {pop_mean:,.0f}")

results = {}  # method name -> sample DataFrame

# --- Example 1: Simple random sampling ---
heading("Example 1: Simple random sampling (everyone equally likely)")
simple = df.sample(n=500, random_state=42)
results["Simple random"] = simple
print(f"Picked {len(simple)} people completely at random with df.sample(n=500).")
print(f"Mean income = {simple['income'].mean():,.0f} -> in the right neighbourhood of the truth ({pop_mean:,.0f}).")
print("   (Incomes vary a lot - children earn 0 - so a sample of 500 can still be off by several %.)")

# --- Example 2: Stratified sampling (by gender AND age band) ---
heading("Example 2: Stratified sampling (gender x age band, proportional)")
# groupby splits the town into 2 genders x 4 age bands = 8 non-overlapping strata.
# .sample(frac=0.05) then takes 5% of EVERY stratum -> each group keeps its fair share.
stratified = df.groupby(["gender", "age_band"], observed=True).sample(frac=0.05, random_state=42)
results["Stratified"] = stratified
shares = pd.DataFrame({
    "population %": df.groupby(["gender", "age_band"], observed=True).size() / len(df) * 100,
    "sample %": stratified.groupby(["gender", "age_band"], observed=True).size() / len(stratified) * 100,
}).round(1)
print(shares.to_string())
print(f"Mean income = {stratified['income'].mean():,.0f}")
print("-> Every stratum has almost exactly the same share in the sample as in the town.")

# --- Example 3: Systematic sampling (every 8th person) ---
heading("Example 3: Systematic sampling (every 8th person at the mall door)")
start = int(rng.integers(0, 8))   # random starting point between 0 and 7
systematic = df.iloc[start::8]    # then every 8th row after that
results["Systematic"] = systematic
print(f"Start at person #{start}, then take every 8th person -> {len(systematic)} people.")
print(f"Mean income = {systematic['income'].mean():,.0f}")
print("-> Works well as long as the order of people has no hidden pattern.")

# --- Example 4: Convenience sampling (only people who know data science) ---
heading("Example 4: Convenience sampling (only data-science people answer)")
convenience = df[df["knows_data_science"]].head(500)
results["Convenience"] = convenience
print(f"Took the first {len(convenience)} people who 'know data science'.")
print(f"Mean income = {convenience['income'].mean():,.0f}  vs population {pop_mean:,.0f}")
print("-> Much too high! These people are mostly data scientists and engineers, who earn more")
print("   than average. Convenience samples are easy but BIASED: they don't represent everyone.")

# --- Compare all methods side by side ---
heading("Comparison: which samples tell the truth about the town?")
print(f"{'Method':<15}{'n':>7}{'mean income':>14}{'off by':>10}")
off_by = {}
for name, smp in results.items():
    off_by[name] = (smp["income"].mean() - pop_mean) / pop_mean * 100
    print(f"{name:<15}{len(smp):>7}{smp['income'].mean():>14,.0f}{off_by[name]:>+9.1f}%")
worst_fair = max(abs(off_by[k]) for k in ["Simple random", "Stratified", "Systematic"])
print(f"-> The three fair methods are all within {worst_fair:.0f}% of the truth (stratified usually")
print("   beats plain random because every group is fairly represented). The convenience sample is")
print(f"   off by {off_by['Convenience']:+.0f}% because of WHO it chose, not how many it chose.")

plt.figure(figsize=(8, 4.5))
names = list(results)
plt.bar(names, [results[k]["income"].mean() for k in names],
        color=["steelblue", "seagreen", "orange", "crimson"])
plt.axhline(pop_mean, color="black", linestyle="--", label=f"population mean = {pop_mean:,.0f}")
plt.ylabel("Mean income")
plt.title("Mean income from each sampling technique")
plt.legend()
save_plot("ch07_sampling_methods_income.png")
