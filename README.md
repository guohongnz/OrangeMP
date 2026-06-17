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

Ensure you have activated the OrangeMP environment. If following the conda instructions:

```Shell
conda activate orangemp
``` 

Run:

```Shell
orange-canvas
```

or:

```Shell
python3 -m Orange.canvas
```

If you are using this repository checkout with the included launcher, you can also run:

```Shell
./run-orange-source.sh
```

The OrangeMP widgets appear in the **Visualize** category as **Fit Y by X** and **Fit Y by X - Oneway**.

Starting up for the first time may take a while.


## Developing

[![GitHub Actions](https://img.shields.io/endpoint.svg?url=https%3A%2F%2Factions-badge.atrox.dev%2Fbiolab%2Forange3%2Fbadge&label=build)](https://actions-badge.atrox.dev/biolab/orange3/goto) [![codecov](https://img.shields.io/codecov/c/github/biolab/orange3)](https://codecov.io/gh/biolab/orange3) [![Contributor count](https://img.shields.io/github/contributors-anon/biolab/orange3)](https://github.com/biolab/orange3/graphs/contributors) [![Latest GitHub commit](https://img.shields.io/github/last-commit/biolab/orange3)](https://github.com/biolab/orange3/commits/master)

Want to write a widget? [Use the Orange3 example add-on template.](https://github.com/biolab/orange3-example-addon)

Want to get involved? Join us on [Discord](https://discord.gg/FWrfeXV), introduce yourself in #general! 

Take a look at our [contributing guide](https://github.com/irgolic/orange3/blob/README-shields/CONTRIBUTING.md) and [style guidelines](https://github.com/biolab/orange-widget-base/wiki/Widget-UI).

Check out our widget development [docs](https://orange-widget-base.readthedocs.io/en/latest/?badge=latest) for a comprehensive guide on writing Orange widgets.

### The Orange ecosystem

The development of core Orange is primarily split into three repositories:

[biolab/orange-canvas-core](https://www.github.com/biolab/orange-canvas-core) implements the canvas,  
[biolab/orange-widget-base](https://www.github.com/biolab/orange-widget-base) is a handy widget GUI library,  
[biolab/orange3](https://www.github.com/biolab/orange3) brings it all together and implements the base data mining toolbox.	

Additionally, add-ons implement additional widgets for more specific use cases. [Anyone can write an add-on.](https://github.com/biolab/orange3-example-addon) Some of our first-party add-ons:

- [biolab/orange3-text](https://www.github.com/biolab/orange3-text)
- [biolab/orange3-bioinformatics](https://www.github.com/biolab/orange3-bioinformatics)
- [biolab/orange3-timeseries](https://www.github.com/biolab/orange3-timeseries)    
- [biolab/orange3-single-cell](https://www.github.com/biolab/orange3-single-cell)    
- [biolab/orange3-imageanalytics](https://www.github.com/biolab/orange3-imageanalytics)    
- [biolab/orange3-educational](https://www.github.com/biolab/orange3-educational)    
- [biolab/orange3-geo](https://www.github.com/biolab/orange3-geo)    
- [biolab/orange3-associate](https://www.github.com/biolab/orange3-associate)    
- [biolab/orange3-network](https://www.github.com/biolab/orange3-network)
- [biolab/orange3-explain](https://www.github.com/biolab/orange3-explain)

### Setting up for core Orange development

First, fork the repository by pressing the fork button in the top-right corner of this page.

Set your GitHub username,

```Shell
export MY_GITHUB_USERNAME=replaceme
```

create a conda environment, clone your fork, and install it:

```Shell
conda create python=3.12 --yes --name orange3
conda activate orange3

git clone ssh://git@github.com/$MY_GITHUB_USERNAME/orange3

# Install PyQt. This will install PyQt6; you can also use PyQt5
pip install -r orange3/requirements-pyqt.txt
pip install -e orange3
```

Now you're ready to work with git. See GitHub's guides on [pull requests](https://docs.github.com/en/free-pro-team@latest/github/collaborating-with-issues-and-pull-requests/proposing-changes-to-your-work-with-pull-requests), [forks](https://docs.github.com/en/free-pro-team@latest/github/collaborating-with-issues-and-pull-requests/working-with-forks) if you're unfamiliar. If you're having trouble, get in touch on [Discord](https://discord.gg/FWrfeXV).

#### Running

Run Orange with `python -m Orange.canvas` (after activating the conda environment).

`python -m Orange.canvas -l 2 --no-splash --no-welcome` will skip the splash screen and welcome window, and output more debug info. Use `-l 4` for more.

Add `--clear-widget-settings` to clear the widget settings before start.

To explore the dark side of the Orange, try `--style=fusion:breeze-dark`

Argument `--help` lists all available options.

To run tests, use `unittest Orange.tests Orange.widgets.tests`


### Setting up for development of all components

Should you wish to contribute Orange's base components (the widget base and the canvas), you must also clone these two repositories from Github instead of installing them as dependencies of Orange3.

First, fork all the repositories to which you want to contribute. 

Set your GitHub username,

```Shell
export MY_GITHUB_USERNAME=replaceme
```

create a conda environment, clone your forks, and install them:

```Shell
conda create python=3.12 --yes --name orange3
conda activate orange3

# Install PyQT and PyQtWebEngine. You can also use PyQt6
pip install -r requirements-pyqt.txt

git clone ssh://git@github.com/$MY_GITHUB_USERNAME/orange-widget-base
pip install -e orange-widget-base

git clone ssh://git@github.com/$MY_GITHUB_USERNAME/orange-canvas-core
pip install -e orange-canvas-core

git clone ssh://git@github.com/$MY_GITHUB_USERNAME/orange3
pip install -e orange3

# Repeat for any add-on repositories
```

It's crucial to install `orange-base-widget` and `orange-canvas-core` before `orange3` to ensure that `orange3` will use your local versions.
