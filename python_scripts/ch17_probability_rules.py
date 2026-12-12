"""
Chapter 17: Probability - Addition Rule and Multiplication Rule
===============================================================

What you'll learn:
  - Probability = (ways the event can happen) / (all possible outcomes).
  - Addition rule ("A OR B"):
      * mutually exclusive events (can't both happen): P(A or B) = P(A) + P(B)
      * overlapping events: P(A or B) = P(A) + P(B) - P(A and B)
  - Multiplication rule ("A AND THEN B"):
      * independent events: P(A and B) = P(A) * P(B)
      * dependent events:   P(A and B) = P(A) * P(B given A)
  - Checking every answer two ways: exact fractions and a Monte Carlo simulation.

Run:  python3 ch17_probability_rules.py
"""
from fractions import Fraction

import numpy as np

rng = np.random.default_rng(42)
TRIALS = 200_000  # how many times we "play" each game in the simulations


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def report(label, exact, simulated):
    print(f"{label}: exact = {exact} = {float(exact):.4f} | simulated ({TRIALS:,} tries) = {simulated:.4f}")


# A full deck of 52 cards: 13 ranks x 4 suits
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["hearts", "diamonds", "clubs", "spades"]
DECK = [(rank, suit) for suit in SUITS for rank in RANKS]

# --- Example 1: Basic probability ---
heading("Example 1: Basic probability")
die = rng.integers(1, 7, size=TRIALS)  # roll a fair die many times (1..6)
report("P(rolling a 6)", Fraction(1, 6), np.mean(die == 6))
coin = rng.integers(0, 2, size=TRIALS)  # 1 = head, 0 = tail
report("P(head)       ", Fraction(1, 2), np.mean(coin == 1))
print("-> 1 favourable outcome out of 6 for the die; 1 out of 2 for the coin.")

# --- Example 2: Addition rule, mutually exclusive events ---
heading("Example 2: Addition rule - mutually exclusive (can't happen together)")
report("P(head or tail)", Fraction(1, 2) + Fraction(1, 2), np.mean((coin == 1) | (coin == 0)))
p_1_3_6 = Fraction(1, 6) + Fraction(1, 6) + Fraction(1, 6)
report("P(die shows 1 or 3 or 6)", p_1_3_6, np.mean(np.isin(die, [1, 3, 6])))
print("-> A die can't show 1 AND 3 at once, so we simply add: 1/6 + 1/6 + 1/6 = 1/2.")

# --- Example 3: Addition rule, NOT mutually exclusive ---
heading("Example 3: Addition rule - overlapping events (queen OR heart)")
p_queen = Fraction(4, 52)
p_heart = Fraction(13, 52)
p_queen_and_heart = Fraction(1, 52)  # the queen of hearts is counted in both groups
p_queen_or_heart = p_queen + p_heart - p_queen_and_heart
print("P(queen) = 4/52, P(heart) = 13/52, P(queen AND heart) = 1/52")
print(f"P(queen or heart) = 4/52 + 13/52 - 1/52 = 16/52 = {p_queen_or_heart} = {float(p_queen_or_heart):.3f}")

# Check by counting the real deck, card by card.
count = sum(1 for rank, suit in DECK if rank == "Q" or suit == "hearts")
print(f"Counting the deck: {count} of {len(DECK)} cards are a queen or a heart -> {count}/52")
draws = rng.integers(0, 52, size=TRIALS)
is_hit = np.array([r == "Q" or s == "hearts" for r, s in DECK])  # True/False for each card
report("P(queen or heart)", p_queen_or_heart, np.mean(is_hit[draws]))
print("-> We subtract 1/52 because the queen of hearts would otherwise be counted twice.")

# --- Example 4: Multiplication rule, independent events ---
heading("Example 4: Multiplication rule - independent events")
first = rng.integers(1, 7, size=TRIALS)
second = rng.integers(1, 7, size=TRIALS)
report("P(5 then 4 on two rolls)", Fraction(1, 6) * Fraction(1, 6), np.mean((first == 5) & (second == 4)))
print("-> The first roll doesn't affect the second, so multiply: 1/6 * 1/6 = 1/36.")

# --- Example 5: Multiplication rule, dependent events (no replacement) ---
heading("Example 5: Multiplication rule - dependent events")
# Bag with 3 red and 2 green marbles. Draw one, DON'T put it back, draw another.
p_red_then_green = Fraction(3, 5) * Fraction(2, 4)
bag = np.array(["R", "R", "R", "G", "G"])
hits = 0
for _ in range(TRIALS // 10):  # a smaller loop, because loops in Python are slow
    picks = rng.choice(bag, size=2, replace=False)
    hits += (picks[0] == "R") and (picks[1] == "G")
print("P(red then green) = 3/5 * 2/4  (after a red is gone, 2 of the 4 left are green)")
print(f"  exact = {p_red_then_green} = {float(p_red_then_green):.4f} | "
      f"simulated ({TRIALS // 10:,} tries) = {hits / (TRIALS // 10):.4f}")

p_queen_then_ace = Fraction(4, 52) * Fraction(4, 51)
print("\nP(queen then ace, no replacement) = 4/52 * 4/51  (51 cards are left after the first draw)")
is_queen = np.array([r == "Q" for r, _ in DECK])
is_ace = np.array([r == "A" for r, _ in DECK])
# Fast "no replacement" trick: card 1 is any of 52 positions; card 2 is any of the OTHER 51,
# so pick 0..50 and skip over card 1's position.
card1 = rng.integers(0, 52, size=TRIALS)
card2 = rng.integers(0, 51, size=TRIALS)
card2[card2 >= card1] += 1
sim = np.mean(is_queen[card1] & is_ace[card2])
print(f"  exact = {p_queen_then_ace} = {float(p_queen_then_ace):.5f} | simulated = {sim:.5f}")
print("-> The lecture wrote 4/50 for the second draw; it should be 4/51 (only one card is gone).")
print("   'Dependent' means the first draw changes what's left for the second.")
