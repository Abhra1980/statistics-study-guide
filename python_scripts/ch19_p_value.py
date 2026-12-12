"""
Chapter 19: The p-value (touchpad analogy -> real meaning)
==========================================================

What you'll learn:
  - The lecture's touchpad picture: most finger touches land near the centre, very few in a corner.
  - "Probability of landing in a zone" = share of touches that land there (out of many tries).
  - The REAL meaning of a p-value: IF the null hypothesis (H0) were true, how likely is a result
    AT LEAST AS EXTREME as the one we actually saw?
  - A p-value is NOT "the probability that H0 is true".
  - Decision rule: p <= alpha -> reject H0;  p > alpha -> fail to reject H0.

Run:  python3 ch19_p_value.py   (add --show to open the plots)
"""
import math
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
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


# --- Example 1: The touchpad analogy ---
heading("Example 1: Where do your fingers land on a laptop touchpad?")
# The pad is 10 cm wide (x from -5 to 5) and 6 cm tall (y from -3 to 3).
# People touch mostly near the middle, so we simulate a 2-D bell shape around (0, 0).
n_touches = 10_000
x = rng.normal(0, 2.0, 12_000)
y = rng.normal(0, 1.2, 12_000)
on_pad = (np.abs(x) <= 5) & (np.abs(y) <= 3)        # a few simulated touches miss the pad...
x, y = x[on_pad][:n_touches], y[on_pad][:n_touches]  # ...so keep the first 10,000 that land on it

in_centre = (np.abs(x) < 3) & (np.abs(y) < 2)   # central 6 cm x 4 cm zone
in_corner = (x > 3) & (y > 1.5)                 # top-right corner zone (2 cm x 1.5 cm)
print(f"Simulated {n_touches:,} touches.")
print(f"Touches in the CENTRAL zone : {in_centre.sum():>5} -> {in_centre.mean():.3f}")
print(f"Touches in the CORNER zone  : {in_corner.sum():>5} -> {in_corner.mean():.4f}")
print(f"-> Out of every 100 touches, about {in_centre.mean() * 100:.0f} land in the centre "
      f"and only about {in_corner.mean() * 100:.1f} land in the corner.")
print("   (The lecture calls these shares 'p-values' of 0.8 and 0.01. They are probabilities of")
print("   landing in a zone; a real p-value is a special probability of this kind - see Example 2.)")
print("   A touch in the corner is SURPRISING under 'normal use'. Keep that feeling in mind.")

plt.figure(figsize=(8, 5))
plt.scatter(x, y, s=2, alpha=0.3, color="gray")
plt.gca().add_patch(Rectangle((-3, -2), 6, 4, fill=False, edgecolor="green", lw=2,
                              label=f"centre zone ({in_centre.mean():.0%} of touches)"))
plt.gca().add_patch(Rectangle((3, 1.5), 2, 1.5, fill=False, edgecolor="red", lw=2,
                              label=f"corner zone ({in_corner.mean():.1%} of touches)"))
plt.xlim(-5, 5)
plt.ylim(-3, 3)
plt.gca().set_aspect("equal")
plt.title("10,000 simulated touches on a touchpad")
plt.legend(loc="lower left")
save_plot("ch19_touchpad_touches.png")

# --- Example 2: The real p-value with a coin ---
heading("Example 2: The real meaning of a p-value (is this coin fair?)")
n_tosses, heads = 10, 9
alpha = 0.05
print(f"We toss a coin {n_tosses} times and get {heads} heads.")
print("H0: the coin is fair (P(head) = 0.5).   H1: the coin is not fair.")
print("p-value = IF the coin were fair, how likely is a result AT LEAST this lopsided?")
print("'At least this lopsided' = 9 or 10 heads, OR (the mirror image) 0 or 1 heads.")

# By hand with the binomial formula: P(k heads) = C(n, k) * 0.5^n
extreme_ks = [0, 1, 9, 10]
probs = {k: math.comb(n_tosses, k) * 0.5 ** n_tosses for k in extreme_ks}
for k in extreme_ks:
    print(f"   P({k:>2} heads) = C(10, {k}) / 1024 = {math.comb(n_tosses, k)}/1024 = {probs[k]:.4f}")
p_by_hand = sum(probs.values())
print(f"p-value by hand = {p_by_hand:.4f}")
print(f"scipy.stats.binomtest(9, 10, 0.5).pvalue = {stats.binomtest(heads, n_tosses, 0.5).pvalue:.4f}")

# The same idea by simulation: toss a FAIR coin 10 times, 100,000 times over.
fair_heads = rng.binomial(n_tosses, 0.5, size=100_000)
sim_p = np.mean(np.abs(fair_heads - 5) >= abs(heads - 5))
print(f"Simulation: a fair coin was at least this lopsided in {sim_p:.2%} of 100,000 tries")

if p_by_hand <= alpha:
    print(f"\nDecision: p = {p_by_hand:.4f} <= alpha = {alpha} -> REJECT H0. The coin looks unfair.")
else:
    print(f"\nDecision: p = {p_by_hand:.4f} > alpha = {alpha} -> FAIL TO REJECT H0.")
print("-> 9 heads out of 10 is like a touch in the far corner: possible under H0, but rare (about 2%).")
print("   Careful: p = 0.02 does NOT mean 'a 2% chance the coin is fair'. It means a FAIR coin")
print("   would give a result this extreme only about 2% of the time.")

ks = np.arange(0, n_tosses + 1)
pmf = stats.binom.pmf(ks, n_tosses, 0.5)
colours = ["crimson" if k in extreme_ks else "steelblue" for k in ks]
plt.figure(figsize=(8, 4))
plt.bar(ks, pmf, color=colours)
plt.xticks(ks)
plt.xlabel("Number of heads in 10 tosses of a FAIR coin")
plt.ylabel("Probability")
plt.title(f"p-value = total height of the red bars = {p_by_hand:.4f}")
save_plot("ch19_coin_p_value.png")
