"""
Chapter 8: What are Variables?
==============================

What you'll learn:
  - A variable is a property that can take different values (height, weight, gender, ...).
  - QUANTITATIVE variables are numbers you can do maths with:
      * discrete   = whole-number counts (bank accounts, children)
      * continuous = any value on a scale (height 172.5 cm, weight 99.75 kg, rainfall 1.25 in)
  - QUALITATIVE (categorical) variables are labels/groups (gender, blood group, T-shirt size).
  - How to turn numbers into categories with pd.cut (IQ -> low / medium / good).
  - Why a pin code is categorical even though it is written with digits.

Run:  python3 ch08_variables.py   (add --show to open the plots)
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


# --- Example 1: A small table with every kind of variable ---
heading("Example 1: One table, many kinds of variables")
people = pd.DataFrame({
    "bank_accounts": [2, 3, 1, 4],                  # quantitative, DISCRETE (you can't have 2.5 accounts)
    "children": [0, 2, 3, 1],                       # quantitative, DISCRETE
    "height_cm": [172.5, 162.0, 163.5, 185.0],      # quantitative, CONTINUOUS
    "weight_kg": [99.75, 60.0, 58.5, 82.25],        # quantitative, CONTINUOUS
    "rainfall_in": [1.25, 1.1, 1.35, 1.2],          # quantitative, CONTINUOUS (rain where they live)
    "gender": ["Male", "Female", "Female", "Male"],  # qualitative / categorical
    "blood_group": ["A+", "O-", "B+", "A+"],        # qualitative / categorical
    "tshirt_size": ["XL", "S", "M", "L"],           # qualitative / categorical (has an order)
})
print(people.to_string(index=False))
print("\nHow pandas stores each column (int = whole numbers, float = decimals, object = text):")
print(people.dtypes.to_string())

# --- Example 2: Maths works on quantitative variables, counting works on categorical ones ---
heading("Example 2: What you can DO with each type")
print(f"Average number of children : {people['children'].mean():.2f}  (fine: it's a number)")
print(f"Average height             : {people['height_cm'].mean():.2f} cm")
print("Average gender             : makes no sense! For categories we COUNT instead:")
print(people["gender"].value_counts().to_string())
print("-> Quantitative = add, subtract, average. Categorical = count, group, compare.")

# T-shirt sizes have a natural order, so we can tell pandas about it.
people["tshirt_size"] = pd.Categorical(people["tshirt_size"], categories=["S", "M", "L", "XL"], ordered=True)
print(f"\nSmallest T-shirt size in the group: {people['tshirt_size'].min()}  (order S < M < L < XL)")

# --- Example 3: Turning numbers into categories with pd.cut (IQ bands) ---
heading("Example 3: Making a categorical variable from numbers (IQ bands)")
iq = pd.Series([5, 8, 25, 45, 55, 65, 75, 95])
# Bins: 0-10 -> low, 10-50 -> medium, 50 and above -> good (the lecture's made-up bands)
iq_band = pd.cut(iq, bins=[0, 10, 50, np.inf], labels=["low", "medium", "good"], right=False)
print(pd.DataFrame({"IQ": iq, "band": iq_band}).to_string(index=False))
print("\nCount per band:")
print(iq_band.value_counts().sort_index().to_string())
print("-> The numeric IQ (quantitative) has become a label (categorical) - useful for grouping.")

# --- Example 4: Quiz - what kind of variable is it? ---
heading("Example 4: Quiz - classify each variable")
quiz = [
    ("Gender", "Qualitative / categorical", "labels: male, female, ..."),
    ("Marital status", "Qualitative / categorical", "labels: single, married, ..."),
    ("River length", "Quantitative - continuous", "can be 2,525.4 km"),
    ("Population of a state", "Quantitative - discrete", "you count whole people"),
    ("Song length", "Quantitative - continuous", "3 min 41.7 s is possible"),
    ("Blood pressure", "Quantitative - continuous", "measured on a scale, e.g. 121.5"),
    ("Pin code", "Qualitative / categorical", "a number used as a LABEL"),
]
print(f"{'Variable':<24}{'Type':<30}Why")
for name, kind, why in quiz:
    print(f"{name:<24}{kind:<30}{why}")

pin_codes = pd.Series([560001, 400001, 110001])
print(f"\nAverage of pin codes 560001, 400001, 110001 = {pin_codes.mean():,.0f}  <- meaningless!")
print("-> That 'average' is not a real place. Store pin codes as text/category, not as numbers:")
print(pin_codes.astype(str).astype("category").dtype)

# --- Picture: bar chart for categorical vs histogram for continuous ---
rng = np.random.default_rng(42)
heights = rng.normal(168, 9, size=300)
sizes = pd.Series(rng.choice(["S", "M", "L", "XL"], size=300, p=[0.2, 0.35, 0.3, 0.15]))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sizes.value_counts().reindex(["S", "M", "L", "XL"]).plot.bar(ax=axes[0], color="orange", rot=0)
axes[0].set_title("Categorical: T-shirt size -> bar chart")
axes[0].set_ylabel("Number of people")
axes[1].hist(heights, bins=20, color="steelblue", edgecolor="white")
axes[1].set_title("Continuous: height (cm) -> histogram")
axes[1].set_xlabel("Height (cm)")
save_plot("ch08_categorical_vs_continuous.png")
