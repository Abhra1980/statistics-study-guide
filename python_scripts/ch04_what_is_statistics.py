"""
Chapter 4: What is Statistics?
==============================

What you'll learn:
  - Statistics = the science of COLLECTING, ORGANISING and ANALYSING data.
  - Data = facts or pieces of information that can be MEASURED (IQ scores, ages, ...).
  - How to store data in Python with a pandas Series and a DataFrame.
  - How a quick summary (count, mean, min, max) turns raw numbers into information.
  - Why we bother: statistics helps us make BETTER DECISIONS.

Run:  python3 ch04_what_is_statistics.py   (add --show to open the plots)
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


# --- Example 1: Data = measurable facts (IQ scores of a class) ---
heading("Example 1: IQ scores of students (data that can be measured)")

# Step 1 - COLLECT: we measured the IQ of three students.
iq = pd.Series([55, 75, 65], index=["Asha", "Ravi", "Meera"], name="IQ")
print("Raw data (a pandas Series = one labelled column of numbers):")
print(iq.to_string())

# Step 3 - ANALYSE: compute the average by hand, then let pandas do it.
avg_by_hand = (55 + 75 + 65) / 3
print(f"\nAverage IQ by hand   = (55 + 75 + 65) / 3 = {avg_by_hand:.1f}")
print(f"Average IQ by pandas = {iq.mean():.1f}")
print(f"-> The typical IQ in this tiny group is {iq.mean():.0f}; {iq.idxmax()} scored the highest ({iq.max()}).")

# --- Example 2: Ages of students, organised into a DataFrame ---
heading("Example 2: Ages of students (organise, then summarise)")

# Step 1 - COLLECT
ages = [30, 25, 24, 23, 27, 28]
names = ["Amit", "Bela", "Chetan", "Divya", "Esha", "Farhan"]

# Step 2 - ORGANISE: a DataFrame is a table (rows = students, columns = facts about them).
df = pd.DataFrame({"name": names, "age": ages})
df = df.sort_values("age").reset_index(drop=True)
print("Organised table (sorted by age):")
print(df.to_string(index=False))

# Step 3 - ANALYSE: describe() gives a one-shot summary of a numeric column.
print("\nQuick summary from df['age'].describe():")
print(df["age"].describe().round(2).to_string())
print(f"\n-> {len(df)} students, aged {df['age'].min()} to {df['age'].max()}, "
      f"average age {df['age'].mean():.1f} years.")

plt.figure(figsize=(7, 4))
plt.bar(df["name"], df["age"], color="teal")
plt.axhline(df["age"].mean(), color="red", linestyle="--", label=f"average = {df['age'].mean():.1f}")
plt.ylabel("Age (years)")
plt.title("Ages of students (organised data)")
plt.legend()
save_plot("ch04_student_ages.png")

# --- Example 3: Why statistics? Better decision making ---
heading("Example 3: Statistics helps us make better decisions")

# A coaching centre has two batches. Which one needs extra classes?
# Just looking at 10 numbers per batch is hard; a summary makes the answer obvious.
rng = np.random.default_rng(42)
batch_a = rng.normal(72, 6, size=10).round()
batch_b = rng.normal(58, 12, size=10).round()
scores = pd.DataFrame({"Batch A": batch_a, "Batch B": batch_b})
print("Raw test scores:")
print(scores.to_string(index=False))

summary = scores.agg(["mean", "min", "max"]).round(1)
print("\nSummary:")
print(summary.to_string())
below_50 = (scores < 50).sum()
print(f"\nStudents scoring below 50 -> Batch A: {below_50['Batch A']}, Batch B: {below_50['Batch B']}")

weaker = summary.loc["mean"].idxmin()
print(f"-> Decision: {weaker} has the lower average and more low scores, so it should get extra classes.")
print("   That is the whole point of statistics: collect -> organise -> analyse -> DECIDE.")
