"""
Chapters 1-3: Course introduction - Descriptive vs Inferential statistics
=========================================================================

What you'll learn:
  - Statistics in data science splits into two families: descriptive and inferential.
  - Descriptive stats SUMMARISE data you already have (average, middle value, spread, %).
  - Inferential stats use a small SAMPLE to say something about a bigger POPULATION.
  - A sample's average is usually close to the population's average, but not identical.

Run:  python3 ch01_03_intro_descriptive_vs_inferential.py   (add --show to open the plots)
"""
import sys
from pathlib import Path

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")  # "Agg" draws plots straight into image files (no window needed)
import matplotlib.pyplot as plt
import numpy as np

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


# --- Example 1: Descriptive statistics - summarise ONE class's marks ---
heading("Example 1: Descriptive statistics (summarising a maths class)")

# First-semester marks (in %) of the 12 students in our maths class.
marks = np.array([84, 86, 78, 72, 75, 65, 80, 81, 92, 95, 96, 97])
print("Marks:", marks.tolist())

# Mean (average) by hand: add everything up, divide by how many there are.
mean_by_hand = sum(marks) / len(marks)
print(f"\nMean by hand      = {sum(marks)} / {len(marks)} = {mean_by_hand:.2f}")
print(f"Mean with numpy   = {np.mean(marks):.2f}")
print(f"-> The 'typical' student scored about {mean_by_hand:.1f}%.")

# Median = the middle value after sorting (12 values -> average of the 6th and 7th).
sorted_marks = np.sort(marks)
median_by_hand = (sorted_marks[5] + sorted_marks[6]) / 2
print(f"\nSorted marks      = {sorted_marks.tolist()}")
print(f"Median by hand    = ({sorted_marks[5]} + {sorted_marks[6]}) / 2 = {median_by_hand}")
print(f"Median with numpy = {np.median(marks)}")
print("-> Half the class scored below 82.5 and half scored above it.")

# Standard deviation = how far, on average, marks sit from the mean (chapter 11 explains it).
sd = np.std(marks, ddof=1)
print(f"\nStandard deviation = {sd:.2f}")
print(f"-> Most marks lie within about {sd:.0f} points of the average.")

# Percentage of students with 80 or more.
count_80_plus = np.sum(marks >= 80)
pct_80_plus = count_80_plus / len(marks) * 100
print(f"\nStudents scoring >= 80: {count_80_plus} of {len(marks)} = {pct_80_plus:.1f}%")
print(f"-> Two out of every three students ({pct_80_plus:.0f}%) scored 80 or more.")
print("\nAll of these just DESCRIBE the data we have. Nothing is guessed. That is descriptive statistics.")

plt.figure(figsize=(7, 4))
plt.bar(range(1, len(marks) + 1), marks, color="steelblue")
plt.axhline(mean_by_hand, color="red", linestyle="--", label=f"mean = {mean_by_hand:.1f}")
plt.axhline(80, color="green", linestyle=":", label="80 mark line")
plt.xlabel("Student number")
plt.ylabel("Marks (%)")
plt.title("Descriptive stats: one class's marks")
plt.legend()
save_plot("ch01_03_class_marks.png")

# --- Example 2: Inferential statistics - from one classroom to the whole college ---
heading("Example 2: Inferential statistics (one classroom -> whole college)")

# Imagine the college has 5 maths classrooms of 40 students each = 200 students.
# All 200 students together are the POPULATION. We simulate their marks with a fixed seed
# so you get the same numbers every time you run this file.
rng = np.random.default_rng(42)
classroom_names = ["A", "B", "C", "D", "E"]
classrooms = {}
for name in classroom_names:
    class_avg = rng.normal(75, 4)  # each classroom has a slightly different "level"
    classrooms[name] = np.clip(rng.normal(class_avg, 10, size=40), 0, 100).round()

population = np.concatenate(list(classrooms.values()))
population_mean = population.mean()
print(f"Population = all {len(population)} maths students in the college")
print(f"Population mean (mu) = {population_mean:.2f}   <- normally we would NOT know this!")

# In real life we usually only have ONE classroom's data: that is our SAMPLE.
sample = classrooms["A"]
sample_mean = sample.mean()
print(f"\nSample = classroom A only ({len(sample)} students)")
print(f"Sample mean (x-bar)  = {sample_mean:.2f}")
print(f"Difference           = {sample_mean - population_mean:+.2f} marks")
print("-> Inferential stats asks: 'Is classroom A's average a good guess for the whole college?'")

print("\nEvery classroom's average:")
for name, scores in classrooms.items():
    print(f"  Classroom {name}: {scores.mean():6.2f}  (off by {scores.mean() - population_mean:+.2f})")
print("-> Classroom A happened to be a good guess, but another classroom could mislead us by several marks.")

# Is a RANDOM sample of 40 students (from all classrooms) a safer bet? Try it 1,000 times.
class_errors = [abs(s.mean() - population_mean) for s in classrooms.values()]
random_errors = [abs(rng.choice(population, size=40, replace=False).mean() - population_mean)
                 for _ in range(1000)]
print(f"\nTypical miss when we use one whole classroom    : {np.mean(class_errors):.2f} marks")
print(f"Typical miss with a random sample of 40 students: {np.mean(random_errors):.2f} marks")
print("-> Random samples mix students from every classroom, so on average they land closer to the truth.")

plt.figure(figsize=(7, 4))
averages = [classrooms[n].mean() for n in classroom_names]
plt.bar(classroom_names, averages, color=["orange"] + ["lightgray"] * 4)
plt.axhline(population_mean, color="red", linestyle="--", label=f"population mean = {population_mean:.1f}")
plt.ylim(60, 90)
plt.xlabel("Classroom (A = our sample)")
plt.ylabel("Average marks")
plt.title("Inferential stats: one sample vs the whole population")
plt.legend()
save_plot("ch01_03_classrooms_vs_population.png")

heading("Summary")
print("Descriptive = summarise the data you HAVE (mean 83.42, median 82.5, 66.7% scored >= 80).")
print("Inferential = use a sample to draw conclusions about a bigger group you did NOT fully measure.")
