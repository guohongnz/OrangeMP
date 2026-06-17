<h1 align="center">OrangeMP</h1>

<p align="center">
    <strong>JMP-inspired exploratory analysis in an Orange workflow environment.</strong>
</p>
<p align="center">
    <a href="https://github.com/guohongnz/OrangeMP/tree/jmp-fit-y-by-x-development" alt="Development branch">
        <img src="https://img.shields.io/badge/branch-jmp--fit--y--by--x--development-blue" />
    </a>
    <a href="https://github.com/guohongnz/OrangeMP" alt="GitHub repository">
        <img src="https://img.shields.io/badge/GitHub-OrangeMP-black?logo=github" />
    </a>
    <a href="https://github.com/biolab/orange3" alt="Forked from Orange">
        <img src="https://img.shields.io/badge/forked%20from-Orange-orange" />
    </a>
</p>

# OrangeMP

OrangeMP is a development fork of [Orange] that adds JMP-inspired exploratory analysis tools to Orange's visual programming environment. It keeps Orange's approachable workflow model while expanding the statistical analysis experience for users who want richer bivariate fitting, group comparison, fit reports, diagnostics, and reusable output tables.

OrangeMP currently builds on upstream Orange rather than replacing it. The original Orange project remains the foundation for the canvas, data tables, widget system, visualization framework, and much of the machine-learning toolbox.

## OrangeMP development direction

OrangeMP focuses on adding JMP-inspired exploratory analysis workflows while preserving the visual programming style, widget conventions, and data-table interoperability of Orange. The current work concentrates on richer bivariate and oneway analysis tools for users who want to move quickly from visual exploration to statistical summaries, model diagnostics, and reusable output tables.

This fork currently adds two Visualize-category widgets:

- **Fit Y by X** for continuous Y by continuous X bivariate analysis.
- **Fit Y by X - Oneway** for continuous Y by categorical X group comparison.

These widgets are designed as practical statistical companions to the existing Orange plotting widgets. They keep the standard `Data` input workflow, show analysis directly in the widget, and emit Orange data tables where downstream widgets can continue the workflow.

### Fit Y by X

The **Fit Y by X** widget provides JMP-style bivariate analysis for numeric X and Y variables. It extends the scatter plot experience with managed fit overlays, grouped fits, analysis reports, and optional output columns.

Key capabilities include:

- Linear, polynomial, centered polynomial, spline, LOWESS, mean, each-value, orthogonal/Deming, X-to-Y, Passing-Bablok, robust Huber, and Cauchy-style robust fits.
- Density ellipse overlays with common levels, including 0.50, 0.90, 0.95, and 0.99.
- Nonparametric density contours based on KDE.
- Special fit forms such as transformed X/Y fits, no-intercept fit, fixed-intercept fit, fixed-slope fit, constrained line, and Y=X reference line.
- Residual diagnostics and Bland-Altman analysis.
- Group-by analysis for categorical/string grouping variables, with group-specific fit overlays and report sections.
- Per-fit management controls for visibility, report visibility, color, line style, line width, and removal.
- Copyable organized text reports for each fit.
- Output data with predicted values, residuals, confidence limits, prediction limits, and fit coefficients when those outputs are meaningful for the selected method.

Several statistical methods are practical approximations rather than formula-for-formula JMP reproductions. Reports explicitly label approximate methods such as local LOWESS, Passing-Bablok confidence/CUSUM summaries, Cauchy robust fit, and KDE contours.

### Fit Y by X - Oneway

The **Fit Y by X - Oneway** widget supports continuous response analysis across categorical groups. It is intended for quick group comparison, distribution review, and follow-up output tables.

Key capabilities include:

- Group summaries, quantiles, means, standard deviations, and standard errors.
- Means/ANOVA reports with standardized labels and alpha handling.
- Unequal-variance analysis, including Welch, Levene/Brown-Forsythe, and Bartlett-style variance tests.
- Nonparametric group comparisons, including Kruskal-Wallis and Mann-Whitney paths where appropriate.
- Pairwise comparisons, including Tukey-style comparisons, Games-Howell, and Dunnett-with-control approximations.
- Robust group estimates, including Huber and Cauchy-style estimates.
- Group normal quantile plot report data.
- Optional output tables for summary statistics, ANOVA, oneway tests, robust estimates, and pairwise comparisons.

The widget follows Orange conventions for settings, reports, and outputs while using `numpy` and `scipy` for practical statistical parity.

<p align="center">
    <a href="https://orange.biolab.si/download">
    <img src="https://raw.githubusercontent.com/irgolic/orange3/README-shields/distribute/orange-example-tall.png" alt="Example Workflow">
    </a>
</p>

[Orange]: https://orange.biolab.si/


## Installing OrangeMP

OrangeMP is currently distributed as a source-based development fork. The official Orange installers, conda package, pip package, and Windows `winget` package install upstream Orange; they do not include the OrangeMP Fit Y by X widgets from this branch.

### Clone this fork

```Shell
git clone https://github.com/guohongnz/OrangeMP.git
cd OrangeMP
git switch jmp-fit-y-by-x-development
```

### Create an environment

Python 3.12 is recommended because it matches current upstream Orange development.

With conda:

```Shell
conda create python=3.12 --yes --name orangemp
conda activate orangemp
```

Or with `venv`:

```Shell
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Install GUI dependencies

OrangeMP needs Qt bindings to run the canvas. PyQt6 is recommended:

```Shell
pip install -r requirements-pyqt.txt
```

If you need to install Qt bindings manually, use:

```Shell
pip install PyQt6 PyQt6-WebEngine
```

### Install OrangeMP in editable mode

```Shell
pip install -e .
```

Editable mode keeps the checkout connected to Python, so local code changes are picked up without reinstalling the package.

## Running

Ensure you have activated the OrangeMP environment.

If following the conda instructions:

```Shell
conda activate orangemp
``` 

If following the `venv` instructions:

```Shell
source .venv/bin/activate
```

Start OrangeMP with:

```Shell
orange-canvas
```

You can also run the canvas module directly:

```Shell
python3 -m Orange.canvas
```

For a quieter development startup:

```Shell
python3 -m Orange.canvas -l 2 --no-splash --no-welcome
```

Add `--clear-widget-settings` to clear the widget settings before start.

The included helper script is mainly for this local checkout when a `.venv` environment exists:

```Shell
./run-orange-source.sh
```

The OrangeMP widgets appear in the **Visualize** category as **Fit Y by X** and **Fit Y by X - Oneway**. Starting up for the first time may take a while.

## Developing OrangeMP

OrangeMP development currently happens on the `jmp-fit-y-by-x-development` branch. Keep changes on a feature or development branch and push to the `guohongnz/OrangeMP` fork.

### Recommended workflow

```Shell
git switch jmp-fit-y-by-x-development
git pull
```

Make and test your changes, then commit and push:

```Shell
git status
git add <changed-files>
git commit -m "Describe your change"
git push
```

### Key OrangeMP files

- `Orange/widgets/visualize/owfitybyx.py`: continuous Y by continuous X bivariate analysis.
- `Orange/widgets/visualize/owfitybyxoneway.py`: continuous Y by categorical X oneway analysis.
- `Orange/widgets/visualize/tests/test_owfitybyx.py`: focused tests for the bivariate widget.
- `Orange/widgets/visualize/tests/test_owfitybyxoneway.py`: focused tests for the oneway widget.
- `run-orange-source.sh`: local convenience launcher for a `.venv` checkout.

### Running focused checks

Compile the OrangeMP widget files:

```Shell
python3 -m py_compile \
    Orange/widgets/visualize/owfitybyx.py \
    Orange/widgets/visualize/owfitybyxoneway.py
```

Run the focused widget tests:

```Shell
QT_QPA_PLATFORM=offscreen python3 -m unittest -v \
    Orange.widgets.visualize.tests.test_owfitybyx \
    Orange.widgets.visualize.tests.test_owfitybyxoneway
```

For broader upstream Orange checks, use the existing Orange test commands from the upstream project, but expect the full suite to take longer and require more optional dependencies.

### Upstream relationship

OrangeMP is built on top of upstream Orange. The main upstream components are:

- [biolab/orange3](https://www.github.com/biolab/orange3): the base data mining toolbox.
- [biolab/orange-canvas-core](https://www.github.com/biolab/orange-canvas-core): the canvas framework.
- [biolab/orange-widget-base](https://www.github.com/biolab/orange-widget-base): the widget GUI library.

Changes specific to OrangeMP should stay in this fork unless they are intentionally prepared for contribution back to upstream Orange.
