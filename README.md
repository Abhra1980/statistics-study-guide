# Statistics in Plain Language

A study guide to a 29-chapter introductory statistics course. Every idea is explained in everyday words, worked through with the course's own examples, and drawn as a picture. A runnable Python script goes with each chapter.

![The 68-95-99.7 rule on a normal curve](python_scripts/figures/ch14_empirical_rule.png)

## What's in this repo

| File | What it is |
|---|---|
| [`Statistics in Plain Language - Study Guide.pdf`](Statistics%20in%20Plain%20Language%20-%20Study%20Guide.pdf) | The full guide as a 55-page PDF. GitHub shows it right in the browser. |
| [`statistics-study-guide.html`](statistics-study-guide.html) | The same guide as a single web page, diagrams included. GitHub shows HTML as source code, so download the file and open it in any browser. |
| [`python_scripts/`](python_scripts/) | One Python script per chapter, plus `run_all.py`. Each script prints its steps in plain English and saves its plots to `figures/`. |

## What the guide covers

1. **The big picture**: what statistics is for, descriptive vs inferential, populations and samples, sampling methods, kinds of variables and measurement scales
2. **Describing data**: mean, median and mode; variance and standard deviation; percentiles and quartiles; the five-number summary and box plots
3. **The bell curve**: the normal distribution, the 68-95-99.7 rule, z-scores, finding outliers
4. **Probability**: addition and multiplication rules, permutations and combinations
5. **Testing ideas with data**: p-values, hypothesis tests, Type I and II errors, confidence intervals, z-tests, t-tests and chi-square
6. **Relationships between variables**: covariance, Pearson and Spearman correlation
7. **More distributions**: log-normal, Bernoulli, binomial, Poisson, Pareto, Q-Q plots and the central limit theorem

It closes with a "which test?" guide, a formula cheat sheet and a self-test.

## Run the Python scripts

You need Python 3.9 or newer.

```bash
git clone https://github.com/Abhra1980/statistics-study-guide.git
cd statistics-study-guide/python_scripts
pip install -r requirements.txt

python3 ch10_mean_median_mode.py   # run one chapter
python3 run_all.py                 # run every chapter and get a PASS/FAIL report
```

The [scripts README](python_scripts/README.md) has a table of what each chapter's script covers, plus options such as `--show` to open plots in a window.

## A note on accuracy

The guide was written from a transcript of the spoken lecture, which isn't included here. Spoken lectures have slips, so the guide and scripts correct a few of them. For example, the lecture sometimes states the p-value rule backwards. The correct rule: if p ≤ α, reject H₀; if p > α, fail to reject it. The guide's "Notes on the source" section lists every correction.
