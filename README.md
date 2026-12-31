# VW auto loans: interest rates, defaults and borrower groups in PySpark

Course project for CS 5644 (Machine Learning with Big Data), Virginia Tech, Fall 2026.
Everything runs on Virginia Tech's ARC cluster with PySpark and native MLlib, on the full
dataset. No pandas or scikit-learn is used for modeling.

The full write-up is in `report/CS5644_Final_Report_Davis_Ukoli.pdf`.

## Data

Monthly loan-level filings (Form ABS-EE, Schedule AL) for Volkswagen Auto Lease/Loan
Underwritten Funding, LLC, CIK 1182534, taken from a public copy on Hugging Face
(`DenyTranDFW/VOLKSWAGEN_AUTO_LEASE_LOAN_UNDERWRITTEN_FUNDING_LLC_1182534`), which mirrors SEC EDGAR.

- 302 loan files with an interest rate column (the lease files are left out)
- 17,183,471 rows and 68 columns before cleaning
- 16,814,758 rows after removing 368,713 duplicate loan-months
- 508,100 distinct loans

The data is not in this repo. Download it and put it at
`/scratch/YOUR_USER/vw_auto_loans/`, one folder per filing. `phase1_clean.py` picks up the
files with `ex102` in the name.

## What it does

| Phase | Question | Scripts |
|---|---|---|
| 1. Cleaning and EDA | Clean the tapes, build the default label, check collinearity and outliers | `phase1_clean`, `phase1_features`, `phase1_label`, `phase1_matrix`, `phase1_diag`, `phase1_outliers` |
| 2. Regression | Predict a loan's interest rate | `phase2_fit`, `phase2_lasso`, `phase2_final`, `phase2_equation` |
| 3. Classification | Will a current loan go 60+ days late or be repossessed in the next 6 months? | `phase3_table`, `phase3_logreg`, `phase3_tree`, `phase3_rf`, `phase3_gbt`, `phase3_mlp`, `phase3_compare`, `phase3_eval` |
| 4. Clustering | Are there natural groups of borrowers? | `phase4_kmeans`, `phase4_gmm2`, `phase4_gmm3`, `phase4_groups`, `phase4_assign` |

## Results

Numbers are from the report.

- **Interest rate.** Linear regression with a very small lasso penalty. Test R² 0.438 against
  0.437 on training, so no overfitting. Credit score has the strongest effect. The model misses
  the fixed promotional rates (0%, 1.9%, 2.9%), which is most of the unexplained variation.
- **Default.** 0.25% of loan-months are defaults. Logistic regression, decision tree, random
  forest, gradient-boosted trees and a neural network were tuned with `CrossValidator`, using
  class weights (except the neural network, which MLlib cannot weight). AUC-PR ranges from
  0.0131 to 0.0152 against 0.0025 for a random guess. Flagging the riskiest 5% of loan-months,
  the neural network catches 34.8% of defaults and gradient-boosted trees 34.5%. The gaps are
  small. Credit score matters most in every model.
- **Borrower groups.** k-means and a Gaussian mixture, both with four groups. The silhouette
  is about 0.33, so the groups overlap. Both methods find a small group with a heavy payment
  burden, and it has the highest default rate.

## Figures

More figures, including the ROC curves, are in the report.

Pearson correlation of the numeric columns and the interest rate, computed in Spark on all
508,100 loans (`phase1_outliers.py`):

![Pearson correlation heatmap](figures/heatmap_correlation.png)

Covariance of the same columns in raw units. It is dominated by the columns with the biggest
numbers, which is why the correlation matrix is the one to read:

![Covariance heatmap](figures/heatmap_covariance.png)

How sure the Gaussian mixture is about each of 465,910 loans (`phase4_assign.py`). Only about a
third are placed with a probability of 0.9 or more, so the borrowers form a spread more than
separate types:

![Gaussian mixture soft assignments](figures/gmm_soft_assignments.png)

## Design choices worth knowing

- The default label looks at the next 6 calendar months of the same loan, only from months
  where the loan is current. The last 6 months of data are dropped.
- Train and test are split by loan, stratified with `sampleBy`, so no loan appears on both sides.
- Cross-validation folds come from a hash of the loan ID and are passed in with `foldCol`.
  MLlib cannot stratify folds. The fold default rates are checked in `phase3_eval.py`.
- Class weights are used instead of SMOTE, which does not distribute.
- Only small results (a 6 by 6 matrix, 200 ROC points, a 2,000-row plotting sample) are
  collected to the driver.

## Running it

The scripts use Spark 4.0.1 on ARC:

```
module reset
module load Spark/4.0.1-foss-2024a-Java-21
```

Before running anything, replace two placeholders:

- `YOUR_USER` in the paths (`/scratch/YOUR_USER/...`)
- `YOUR_ACCOUNT` in the `#SBATCH --account` line of each launcher

Copy the files in `code/` and `slurm/` into one folder under `/scratch/YOUR_USER`. The launchers
call the scripts by bare name, and `run_all.sh` does `cd /scratch/YOUR_USER`. Then:

```
bash run_all.sh
```

That submits every job with `--dependency=afterok` so each one waits for the output it reads. The
job IDs go to `run_all_jobs.txt`. To run one step by itself, use `sbatch submit_<name>.sh`.
Each launcher asks for 32 CPUs and 64 GB, with limits from 1 to 5 hours.

Compute nodes have no internet, so download the data on the login node.

## Layout

```
code/     the 23 PySpark scripts
slurm/    one launcher per script, plus run_all.sh
report/   final report (PDF)
figures/  a few plots from the scripts
```

The report was written with the ARC username and account name still in it, so paths there read
`/scratch/davisu`.

## Changes after submission

- ARC username and Slurm account replaced with placeholders, and extra blank lines removed
  from the scripts. The code itself is unchanged.
- `run_all.sh`: `diag`, `outliers` and `reg1` now wait for `matrix`. See the commit message.
