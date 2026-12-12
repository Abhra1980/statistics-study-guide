"""
Chapter 18: Permutation and Combination
=======================================

What you'll learn:
  - PERMUTATION = number of ordered arrangements (order matters): nPr = n! / (n - r)!
  - COMBINATION = number of groups (order does NOT matter):        nCr = n! / (r! (n - r)!)
  - Python's math.perm, math.comb and itertools do the counting for you.
  - Why every group of 3 can be ordered in 3! = 6 ways, so 120 / 6 = 20.

Run:  python3 ch18_permutation_and_combination.py   (add --show to open the plots)
"""
import itertools
import math
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt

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


chocolates = ["Dairy Milk", "Five Star", "Milky Bar", "Eclairs", "Gems", "Silk"]
n, r = len(chocolates), 3

# --- Example 1: Permutations (order matters) ---
heading("Example 1: Permutation - write down the first 3 chocolates you see, IN ORDER")
print(f"Chocolate factory makes {n} kinds: {', '.join(chocolates)}")
print(f"Slots: 1st seen -> {n} choices, 2nd -> {n - 1} choices, 3rd -> {n - 2} choices")
by_hand = n * (n - 1) * (n - 2)
formula = math.factorial(n) // math.factorial(n - r)
print(f"By hand : {n} * {n - 1} * {n - 2} = {by_hand}")
print(f"Formula : n! / (n - r)! = {n}! / {n - r}! = {math.factorial(n)} / {math.factorial(n - r)} = {formula}")
print(f"Library : math.perm({n}, {r}) = {math.perm(n, r)}")
ordered_lists = list(itertools.permutations(chocolates, r))
print(f"itertools.permutations really produces {len(ordered_lists)} lists. The first five:")
for item in ordered_lists[:5]:
    print("   ", " -> ".join(item))
print(f"-> There are {by_hand} different ordered lists a child could write down.")

# --- Example 2: Combinations (order does not matter) ---
heading("Example 2: Combination - which 3 kinds did you see (order ignored)?")
formula_c = math.factorial(n) // (math.factorial(r) * math.factorial(n - r))
print(f"Formula : n! / (r! (n - r)!) = {math.factorial(n)} / ({math.factorial(r)} * "
      f"{math.factorial(n - r)}) = {formula_c}")
print(f"Library : math.comb({n}, {r}) = {math.comb(n, r)}")
groups = list(itertools.combinations(chocolates, r))
print(f"itertools.combinations produces {len(groups)} groups. The first five:")
for item in groups[:5]:
    print("   ", " + ".join(item))
print(f"-> Only {formula_c} different GROUPS, because {{Dairy Milk, Gems, Silk}} is the same group")
print("   no matter which one you saw first.")

# --- Example 3: Why 120 / 6 = 20 ---
heading("Example 3: Connecting the two - every group has 3! = 6 orders")
one_group = groups[0]
orders = list(itertools.permutations(one_group))
print(f"Take one group: {', '.join(one_group)}")
for k, order in enumerate(orders, start=1):
    print(f"   order {k}: {' -> '.join(order)}")
print(f"That's {len(orders)} = 3! orders for ONE group.")
print(f"So permutations = combinations * 3!  ->  {math.comb(n, r)} * {math.factorial(r)} = "
      f"{math.comb(n, r) * math.factorial(r)}")
print(f"and combinations = permutations / 3!  ->  {math.perm(n, r)} / {math.factorial(r)} = "
      f"{math.perm(n, r) // math.factorial(r)}")
print("-> Rule of thumb: if swapping the order gives a NEW answer, use permutation; else combination.")

# --- Picture: nPr vs nCr for different r ---
rs = list(range(0, n + 1))
plt.figure(figsize=(7, 4))
plt.bar([x - 0.2 for x in rs], [math.perm(n, k) for k in rs], width=0.4, label="permutations (order matters)")
plt.bar([x + 0.2 for x in rs], [math.comb(n, k) for k in rs], width=0.4, label="combinations (order ignored)")
plt.yscale("log")
plt.xlabel("r = how many chocolates we pick (out of 6)")
plt.ylabel("Count (log scale)")
plt.title("Picking r of 6 chocolates: permutations grow much faster")
plt.legend()
save_plot("ch18_perm_vs_comb.png")
