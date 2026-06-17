# Fit Y by X JMP-like Implementation Plan

Source documentation: `JMP documentation/basic-analysis.pdf`, Chapters 4–5.

## Goal

Make Orange **Fit Y by X** behave like JMP’s **Bivariate platform** for continuous X/Y while preserving Orange Scatter Plot functionality.

## Phase 1 — JMP-style UI structure

- Keep the widget based on Orange Scatter Plot.
- Add a main red menu: **Bivariate Fit ▼**.
- Support multiple fits on one plot.
- Add fit-specific report sections beneath the plot/report.
- Each fit should support:
  - show/hide line/curve/contour
  - line color/style/width where applicable
  - show/hide report
  - remove fit
  - save predicted/residual output where applicable

## Phase 2 — Bivariate Fit menu

Implement menu options:

- Show Points
- Points Jittered
- Histogram Borders — optional/later if expensive
- Summary Statistics
- Fit Mean
- Fit Line
- Fit Polynomial
- Fit Special
- Flexible:
  - Fit Spline
  - Kernel Smoother / LOWESS
  - Fit Each Value
- Fit Orthogonal:
  - Equal Variances / Deming
  - Fit X to Y
  - Specified Variance Ratio
- Fit Passing-Bablok
- Robust:
  - Fit Robust / Huber
  - Fit Cauchy
- Density Ellipse
- Nonpar Density
- Group By

## Phase 3 — JMP-like reports

For Line / Polynomial / Special fits, create report panels:

- Equation
- Summary of Fit:
  - RSquare
  - RSquare Adj
  - RMSE
  - Mean of Response
  - Observations
- ANOVA:
  - Model / Error / Corrected Total
  - DF, SS, MS, F Ratio, Prob > F
- Parameter Estimates:
  - Term
  - Estimate
  - Std Error
  - t Ratio
  - Prob>|t|
  - optional 95% CI
- Lack of Fit when duplicate X values exist

## Phase 4 — Fit implementations

Implementation choices:

- **Fit Mean:** horizontal mean line + summary table.
- **Fit Line:** least squares + confidence bands.
- **Polynomial:** least-squares polynomial design matrix.
- **Fit Special:** transformations:
  - log
  - sqrt
  - square
  - reciprocal
  - exponential
  - constrain intercept
  - constrain slope
  - polynomial degree
- **Spline:** `scipy.interpolate.UnivariateSpline`.
- **Kernel Smoother:** LOWESS-like local weighted regression.
- **Fit Each Value:** group by unique X and connect mean Y.
- **Orthogonal/Deming:** closed-form Deming / orthogonal regression.
- **Passing-Bablok:** median pairwise slopes.
- **Robust:** robust regression via available scipy/sklearn/statsmodels methods or local IRLS fallback.
- **Density Ellipse:** covariance ellipse using chi-square levels.
- **Nonpar Density:** scipy KDE contours.

## Phase 5 — Save outputs

Add Orange outputs/new columns for:

- Predicted values
- Residuals
- Studentized residuals
- Mean confidence limits
- Individual prediction limits
- Density quantile
- Fit coefficients table

## Phase 6 — Testing and verification

Use datasets:

- `sample-data/jmp_big_class_sample.csv`
- Iris
- synthetic linear / polynomial / outlier data
- duplicate-X data for Lack of Fit
- grouped data for Group By

Verification gates:

- widget discovery finds **Fit Y by X**
- `python -m compileall` passes
- offscreen widget smoke test passes
- fit math tests for key functions pass
- visual overlays do not break Scatter Plot features

## Recommended implementation order

1. Fit model architecture + multiple fit registry.
2. Linear Fit fully JMP-like.
3. Polynomial + Fit Mean.
4. Save predicted/residuals.
5. Fit Special.
6. Spline / LOWESS.
7. Orthogonal / Passing-Bablok / Robust.
8. Density ellipse / Nonpar density.
