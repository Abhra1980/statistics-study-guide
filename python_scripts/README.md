# Statistics for Data Science: one Python script per chapter

These scripts follow the 29-chapter lecture. Each script is self-contained and runs from top to bottom.
It prints every step in plain English and saves its plots as PNG files in `figures/`.

## Install

You need Python 3.9 or newer. From this folder:

```bash
pip install -r requirements.txt
```

(If you prefer a virtual environment: `python3 -m venv .venv && source .venv/bin/activate` first.)

`scikit-learn` is optional. If it's installed, chapter 14 also checks its results against
`StandardScaler`/`MinMaxScaler`, and chapter 15 can load `iris` offline.

## Run

Run one chapter:

```bash
python3 ch10_mean_median_mode.py
```

Add `--show` to also open each plot in a window (by default plots are only saved to files):

```bash
python3 ch10_mean_median_mode.py --show
```

Run every chapter in order and get a PASS/FAIL report:

```bash
python3 run_all.py        # add -v to see each script's full output
```

Scripts find their own folder, so you can run them from any directory.

## Where the figures go

Every plot is saved as `figures/chNN_<name>.png` next to the scripts. The folder is created
automatically if it's missing. Running a script again overwrites its figures.

## What each script covers

| Script | What it covers |
|---|---|
| `ch01_03_intro_descriptive_vs_inferential.py` | Course intro: describing one class's marks vs drawing conclusions about the whole college from a sample |
| `ch04_what_is_statistics.py` | Data = measurable facts (IQ, ages) in pandas; collect, organise, analyse, then decide |
| `ch05_types_of_statistics.py` | Descriptive (`describe()`) vs inferential (one-sample t-test against a college average of 80) |
| `ch06_population_and_sample.py` | Exit-poll simulation: N vs n, parameter vs statistic, estimates improve as n grows |
| `ch07_sampling_techniques.py` | Simple random, stratified (gender x age band), systematic (every 8th) and convenience sampling compared |
| `ch08_variables.py` | Quantitative (discrete/continuous) vs categorical variables, `pd.cut` IQ bands, classification quiz |
| `ch09_variable_measurement_scales.py` | Nominal, ordinal, interval, ratio; frequency and cumulative tables; bar chart; histogram + KDE |
| `ch10_mean_median_mode.py` | Mean, median and mode; outliers vs mean and median; filling missing values with mode and mean |
| `ch11_variance_standard_deviation.py` | Variance and SD step by step, ddof=0 vs ddof=1, Bessel's correction shown by simulation |
| `ch12_percentiles_and_quartiles.py` | Percentile rank, value at a percentile with the (n+1) rule, numpy's `method=` conventions |
| `ch13_five_number_summary_boxplot.py` | Five-number summary, IQR, fences, outlier removal, box plots before and after |
| `ch14_gaussian_normal_distribution.py` | 68-95-99.7 rule, z-scores, standard normal, cricket comparison, standardization vs normalization |
| `ch15_stats_interview_question_ztable.py` | Z-table questions with `norm.cdf`/`sf`/`ppf`; quick look at tips and iris |
| `ch16_finding_outliers_in_python.py` | Outliers by z-score (\|z\| > 3) and IQR fences; box plots before and after |
| `ch17_probability_rules.py` | Addition and multiplication rules with exact fractions and Monte Carlo checks |
| `ch18_permutation_and_combination.py` | Chocolate example: `math.perm(6, 3)` = 120 vs `math.comb(6, 3)` = 20, with itertools |
| `ch19_p_value.py` | Touchpad analogy, then what a p-value really means (coin example) |
| `ch20_hypothesis_testing_confidence_significance.py` | Is a coin fair? binomtest and z approximation; alpha vs confidence level |
| `ch21_type1_type2_error_and_tails.py` | Type I and II errors by simulation, power, court analogy, one- vs two-tailed tests |
| `ch22_confidence_interval.py` | z and t confidence intervals (CAT example); simulation of 95% coverage |
| `ch23_one_sample_z_test.py` | IQ medication z-test step by step; statsmodels `ztest` |
| `ch24_one_sample_t_test.py` | t-test step by step, t critical values vs 1.96, one-tailed ATM example |
| `ch25_chi_square_test.py` | Chi-square goodness of fit (census age groups) by hand and with scipy |
| `ch26_inferential_stats_with_python.py` | z-test and t-test in Python; a `decide(p, alpha)` helper; reading p-values correctly |
| `ch27_covariance_pearson_spearman.py` | Covariance, Pearson r, Spearman rho, unit effects, correlation matrix and heatmap |
| `ch28_deriving_p_values.py` | p-values by hand (weights, ages) with shaded tail plots |
| `ch29_other_distributions.py` | Log-normal, Bernoulli, binomial, Poisson, Pareto 80/20, Box-Cox, Q-Q plots, CLT, ANOVA |

## Good to know

- **The hypothesis-test rule used everywhere:** if p <= alpha, reject H0. If p > alpha, fail to reject H0.
  The p-value is how likely a result at least this extreme would be *if H0 were true*. It is not the
  probability that H0 is true.
- **Internet:** chapters 15 and 27 try to download the `tips` and `iris` datasets through seaborn.
  If you're offline, they print a note and use a small stand-in dataset, so their numbers change slightly.
- **Same numbers every run:** all random data uses a fixed seed (`np.random.default_rng(42)`).
- **Where the scripts correct the lecture:**
  - Queen then ace without replacement is 4/52 x 4/51, not 4/50.
  - p = 0.11 with alpha = 0.05 means *fail to reject*.
  - The age-histogram counts are 4, 2, 4, 4, 2.
  - Chapter 13 shows both the lecture's rounded quartiles and the exact ones.
