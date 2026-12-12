"""
Chapter 16: Finding Outliers in Python (Z-score method and IQR method)
======================================================================

What you'll learn:
  - Method 1 (z-score): flag any value more than 3 SDs away from the mean (|z| > 3).
  - Method 2 (IQR): flag any value below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
  - Both methods agree on this data set: 102, 107 and 108 are outliers.
  - How removing outliers changes the mean, SD and the box plot.

Run:  python3 ch16_finding_outliers_in_python.py   (add --show to open the plots)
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


dataset = [11, 10, 12, 14, 12, 15, 14, 13, 15, 102, 12, 14, 17, 19, 107, 10,
           13, 12, 14, 12, 108, 12, 11, 14, 13, 15, 10, 15, 12, 10, 14, 13, 15, 10]
data = np.array(dataset)
print(f"Dataset ({len(data)} values):", dataset)

# --- Example 1: Z-score method ---
heading("Example 1: Z-score method (|z| > 3 means outlier)")
mean = data.mean()
sd = data.std()  # population SD (ddof=0), same as scipy.stats.zscore uses
print(f"mean = {mean:.2f}, SD = {sd:.2f}")
print("Look how the outliers themselves inflate the mean and SD!")

threshold = 3
outliers_z = []
for value in dataset:  # plain loop over the Python list, exactly like the lecture
    z = (value - mean) / sd
    if abs(z) > threshold:
        outliers_z.append(value)
        print(f"  {value}: z = ({value} - {mean:.2f}) / {sd:.2f} = {z:.2f}  -> OUTLIER")
print(f"Outliers by z-score: {outliers_z}")

z_scores = stats.zscore(data)  # the one-line library version
print(f"scipy.stats.zscore agrees: {data[np.abs(z_scores) > threshold].tolist()}")
print("-> 102, 107 and 108 are more than 3 SDs above the mean, so they are outliers.")

# --- Example 2: IQR method ---
heading("Example 2: IQR method (fences at Q1 - 1.5*IQR and Q3 + 1.5*IQR)")
sorted_data = sorted(dataset)
print("Sorted:", sorted_data)
q1, q3 = np.percentile(data, [25, 75])
iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
print(f"Q1 = {q1:g}, Q3 = {q3:g}, IQR = {q3:g} - {q1:g} = {iqr:g}")
print(f"Lower fence = {q1:g} - 1.5 * {iqr:g} = {lower_fence}")
print(f"Upper fence = {q3:g} + 1.5 * {iqr:g} = {upper_fence}")
outliers_iqr = [v for v in sorted_data if v < lower_fence or v > upper_fence]
print(f"Outliers by IQR: {outliers_iqr}")
print(f"-> Anything below {lower_fence} or above {upper_fence} is unusual. Same three outliers.")
print("   (19 sits just inside the upper fence of 19.5, so it stays.)")

# --- Example 3: Remove the outliers and compare ---
heading("Example 3: Before vs after removing the outliers")
clean = data[(data >= lower_fence) & (data <= upper_fence)]
print(f"{'':<8}{'n':>4}{'mean':>9}{'median':>9}{'SD':>8}")
for label, d in [("before", data), ("after", clean)]:
    print(f"{label:<8}{len(d):>4}{d.mean():>9.2f}{np.median(d):>9.1f}{d.std():>8.2f}")
print(f"-> Just three wild values pushed the mean from {clean.mean():.0f} up to {data.mean():.0f} and made the SD")
print(f"   about {data.std() / clean.std():.0f} times bigger. The median stayed at {np.median(data):g} - the median resists outliers.")

fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
axes[0].boxplot(data, widths=0.5)
axes[0].set_title("Before: 3 outliers far above the box")
axes[0].set_xticks([])
axes[0].set_ylabel("Value")
axes[1].boxplot(clean, widths=0.5)
axes[1].set_title("After removing 102, 107, 108")
axes[1].set_xticks([])
save_plot("ch16_outliers_boxplot_before_after.png")
