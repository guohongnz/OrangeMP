"""JMP-style Fit Y by X widget built on Orange's Scatter Plot."""

from dataclasses import dataclass, field
import itertools
import math

import numpy as np
import pyqtgraph as pg
from scipy import interpolate, stats

from AnyQt.QtCore import Qt
from AnyQt.QtGui import QColor, QKeySequence, QTransform
from AnyQt.QtWidgets import (
    QAction, QActionGroup, QColorDialog, QComboBox, QInputDialog, QMenu,
    QPlainTextEdit, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
    QToolButton
)

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.widgets import gui, report
from Orange.widgets.settings import Setting, SettingProvider
from Orange.widgets.utils import saveplot
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owscatterplotgraph import AxisItem as ScatterAxisItem
from Orange.widgets.visualize.owscatterplot import (
    OWScatterPlot as _OWScatterPlot,
    OWScatterPlotGraph as _OWScatterPlotGraph,
)
from Orange.widgets.widget import Msg, Output


_COLORS = (
    "#c44e52", "#4c72b0", "#55a868", "#8172b3", "#ccb974", "#64b5cd",
    "#dd8452", "#937860", "#da8bc3", "#2f4b7c", "#7a5195", "#ef5675",
)

_STYLE_ITEMS = (
    ("Solid", Qt.SolidLine),
    ("Dash", Qt.DashLine),
    ("Dot", Qt.DotLine),
    ("Dash Dot", Qt.DashDotLine),
)


def _style_name(style):
    return next((name for name, value in _STYLE_ITEMS if value == style), "Solid")


def _group_color(index, var=None, value=None):
    if isinstance(var, DiscreteVariable) and value is not None:
        try:
            color = var.palette[int(value)]
            if isinstance(color, QColor):
                return color.name()
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
        try:
            return QColor(*map(int, var.colors[int(value)])).name()
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
    return _COLORS[index % len(_COLORS)]


def _parse_levels(text, default=(0.75, 0.9, 0.97)):
    try:
        levels = [float(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError:
        return list(default)
    return [level for level in levels if 0 < level < 1] or list(default)


@dataclass
class FitResult:
    kind: str
    label: str
    visible: bool = True
    show_report: bool = True
    color: str = "#c44e52"
    width: int = 2
    style: object = Qt.SolidLine
    report: str = ""
    coefficients: list = field(default_factory=list)
    predicted: np.ndarray | None = None
    residuals: np.ndarray | None = None
    mean_lower: np.ndarray | None = None
    mean_upper: np.ndarray | None = None
    indiv_lower: np.ndarray | None = None
    indiv_upper: np.ndarray | None = None
    used_rows: np.ndarray | None = None
    items: list = field(default_factory=list)
    curves: list = field(default_factory=list)
    ellipses: list = field(default_factory=list)
    contours: list = field(default_factory=list)


class DraggableFitAxisItem(ScatterAxisItem):
    """Axis that pans/zooms the linked view range when dragged or wheeled."""

    def mouseDragEvent(self, ev):
        view = self.linkedView()
        if view is None or ev.button() != Qt.LeftButton:
            ev.ignore()
            return
        ev.accept()
        if ev.isStart():
            return
        old = ev.lastPos()
        new = ev.pos()
        xr, yr = view.viewRange()
        if self.orientation in ("bottom", "top"):
            width = max(self.geometry().width(), 1)
            delta = -(new.x() - old.x()) / width * (xr[1] - xr[0])
            view.setXRange(xr[0] + delta, xr[1] + delta, padding=0)
        else:
            height = max(self.geometry().height(), 1)
            delta = (new.y() - old.y()) / height * (yr[1] - yr[0])
            view.setYRange(yr[0] + delta, yr[1] + delta, padding=0)

    def wheelEvent(self, ev):
        view = self.linkedView()
        if view is None:
            ev.ignore()
            return
        ev.accept()
        delta = ev.delta() if hasattr(ev, "delta") else ev.angleDelta().y()
        factor = 0.85 if delta > 0 else 1.15
        xr, yr = view.viewRange()
        if self.orientation in ("bottom", "top"):
            center = (xr[0] + xr[1]) / 2
            half = (xr[1] - xr[0]) * factor / 2
            view.setXRange(center - half, center + half, padding=0)
        else:
            center = (yr[0] + yr[1]) / 2
            half = (yr[1] - yr[0]) * factor / 2
            view.setYRange(center - half, center + half, padding=0)


class OWFitYByXGraph(_OWScatterPlotGraph):
    """Scatter graph with a separate layer for JMP-style fit overlays."""

    def __init__(self, scatter_widget, parent):
        object.__setattr__(self, "fit_items", [])
        super().__init__(scatter_widget, parent)
        self.plot_widget.plotItem.setAxisItems({
            name: DraggableFitAxisItem(name)
            for name in ("left", "bottom", "right", "top")
        })
        self._apply_jmp_frame()

    def clear(self):
        self.clear_fit_items()
        super().clear()

    def clear_fit_items(self):
        if not hasattr(self, "fit_items"):
            return
        for item in self.fit_items:
            self.plot_widget.removeItem(item)
        self.fit_items.clear()

    def add_fit_curve(self, x, y, color, width=2, style=Qt.SolidLine):
        pen = pg.mkPen(QColor(color), width=width, style=style)
        item = pg.PlotCurveItem(np.asarray(x), np.asarray(y), pen=pen)
        item.setZValue(10)
        self.plot_widget.addItem(item)
        self.fit_items.append(item)
        return item

    def add_fit_ellipse(self, x, y, color, width=2, style=Qt.SolidLine):
        return self.add_fit_curve(x, y, color, width, style)

    def add_fit_contour(self, grid, bounds, level, color, width=1):
        xmin, xmax, ymin, ymax = bounds
        item = pg.IsocurveItem(data=grid.T, level=level,
                               pen=pg.mkPen(QColor(color), width=width))
        if grid.shape[0] > 1 and grid.shape[1] > 1:
            item.setTransform(QTransform.fromScale(
                (xmax - xmin) / (grid.shape[0] - 1),
                (ymax - ymin) / (grid.shape[1] - 1)))
        item.setPos(xmin, ymin)
        item.setZValue(9)
        self.plot_widget.addItem(item)
        self.fit_items.append(item)
        return item

    def update_regression_line(self):
        if getattr(self.master, "_fit_controls_ready", False):
            self.master._sync_scatter_regression()
        super().update_regression_line()
        update = getattr(self.master, "update_fit_results", None)
        if update is not None:
            update(redraw=False)

    def update_colors(self):
        super().update_colors()
        update = getattr(self.master, "redraw_fit_overlays", None)
        if update is not None:
            update()
        self._apply_jmp_frame()

    def update_axes(self):
        super().update_axes()
        self._apply_jmp_frame()

    def _apply_jmp_frame(self):
        """Show a JMP-like boxed plotting frame without changing axis labels."""
        plot_item = self.plot_widget.plotItem
        frame_pen = pg.mkPen("#8a8a8a", width=1)
        for axis_name in ("top", "right"):
            plot_item.showAxis(axis_name, True)
            axis = plot_item.getAxis(axis_name)
            axis.setPen(frame_pen)
            axis.setTextPen(frame_pen)
            axis.setStyle(showValues=False)
            axis.setLabel("")
        for axis_name in ("left", "bottom"):
            axis = plot_item.getAxis(axis_name)
            axis.setPen(frame_pen)
            axis.setTextPen(frame_pen)


def _finite_xy(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask].astype(float), y[mask].astype(float), np.flatnonzero(mask)


def _fmt(value, digits=6):
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}g}"


def _poly_design(x, degree, intercept=True):
    powers = range(0 if intercept else 1, degree + 1)
    return np.column_stack([x ** power for power in powers]), list(powers)


def _ols(x, y, degree=1, intercept=True):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X, powers = _poly_design(x, degree, intercept)
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    residuals = y - fitted
    n, p = len(y), X.shape[1]
    df_error = max(n - p, 0)
    sse = float(np.sum(residuals ** 2))
    ybar = float(np.mean(y)) if n else np.nan
    sst = float(np.sum((y - ybar) ** 2))
    ssr = max(sst - sse, 0.0)
    mse = sse / df_error if df_error else np.nan
    rmse = math.sqrt(mse) if np.isfinite(mse) else np.nan
    r2 = 1 - sse / sst if sst > 0 else np.nan
    adj = 1 - (1 - r2) * (n - 1) / df_error if df_error and np.isfinite(r2) else np.nan
    cov = None
    stderr = np.full(p, np.nan)
    tvals = np.full(p, np.nan)
    pvals = np.full(p, np.nan)
    if df_error and rank == p:
        cov = mse * np.linalg.pinv(X.T @ X)
        stderr = np.sqrt(np.diag(cov))
        with np.errstate(divide="ignore", invalid="ignore"):
            tvals = beta / stderr
        pvals = 2 * stats.t.sf(np.abs(tvals), df_error)
    df_model = max(p - int(intercept), 0)
    ms_model = ssr / df_model if df_model else np.nan
    f_value = ms_model / mse if df_model and df_error and mse else np.nan
    f_p = stats.f.sf(f_value, df_model, df_error) if np.isfinite(f_value) else np.nan
    return {
        "beta": beta, "powers": powers, "fitted": fitted, "residuals": residuals,
        "n": n, "p": p, "df_error": df_error, "df_model": df_model,
        "sse": sse, "sst": sst, "ssr": ssr, "mse": mse, "rmse": rmse,
        "r2": r2, "adj_r2": adj, "ybar": ybar, "stderr": stderr,
        "tvals": tvals, "pvals": pvals, "f_value": f_value, "f_p": f_p,
        "cov": cov, "intercept": intercept,
    }


def _poly_predict(model, x):
    X = np.column_stack([np.asarray(x, dtype=float) ** p for p in model["powers"]])
    return X @ model["beta"]


def _poly_prediction_limits(model, x, alpha=0.05):
    """Return fitted mean, mean CI and individual PI for x values."""
    x = np.asarray(x, dtype=float)
    yhat = _poly_predict(model, x)
    cov = model.get("cov")
    df = model.get("df_error", 0)
    mse = model.get("mse", np.nan)
    if cov is None or not df or not np.isfinite(mse):
        nan = np.full(len(x), np.nan)
        return yhat, nan, nan, nan, nan
    X = np.column_stack([x ** p for p in model["powers"]])
    leverage = np.einsum("ij,jk,ik->i", X, cov / mse, X)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    mean_se = np.sqrt(np.maximum(mse * leverage, 0))
    indiv_se = np.sqrt(np.maximum(mse * (1 + leverage), 0))
    return (yhat, yhat - tcrit * mean_se, yhat + tcrit * mean_se,
            yhat - tcrit * indiv_se, yhat + tcrit * indiv_se)


def _residual_diagnostics_report(label, x, y, predicted, residuals):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(predicted) & np.isfinite(residuals)
    x, y, predicted, residuals = x[mask], y[mask], predicted[mask], residuals[mask]
    if len(residuals) < 2:
        return f"Residual Diagnostics: {label}\nNot enough finite residuals."
    abs_order = np.argsort(np.abs(residuals))[::-1][:min(5, len(residuals))]
    rp = stats.pearsonr(predicted, residuals).statistic if np.std(predicted) else np.nan
    ap = stats.pearsonr(predicted, y).statistic if np.std(predicted) and np.std(y) else np.nan
    rx = stats.pearsonr(x, residuals).statistic if np.std(x) else np.nan
    osm, osr = stats.probplot(residuals, dist="norm", fit=False)
    qq_corr = stats.pearsonr(osm, osr).statistic if len(osr) > 1 else np.nan
    lines = [
        f"Residual Diagnostics: {label}",
        "-" * (22 + len(label)),
        f"Observations: {len(residuals)}",
        f"Residual mean: {_fmt(np.mean(residuals))}",
        f"Residual std dev: {_fmt(np.std(residuals, ddof=1))}",
        f"Residual RMSE: {_fmt(math.sqrt(np.mean(residuals ** 2)))}",
        "",
        "Residual by Predicted",
        f"Correlation residual vs predicted: {_fmt(rp)}",
        f"Predicted range: {_fmt(np.min(predicted))} to {_fmt(np.max(predicted))}",
        "",
        "Actual by Predicted",
        f"Correlation actual vs predicted: {_fmt(ap)}",
        "",
        "Residual by X",
        f"Correlation residual vs X: {_fmt(rx)}",
        "",
        "Normal Quantile Summary",
        f"Normal quantile correlation: {_fmt(qq_corr)}",
        f"Shapiro-Wilk p-value: {_fmt(stats.shapiro(residuals).pvalue if len(residuals) <= 5000 else np.nan)}",
        "",
        "Largest absolute residuals",
        "Index\tX\tActual\tPredicted\tResidual",
    ]
    original_idx = np.flatnonzero(mask)
    for i in abs_order:
        lines.append(f"{original_idx[i]}\t{_fmt(x[i])}\t{_fmt(y[i])}\t{_fmt(predicted[i])}\t{_fmt(residuals[i])}")
    return "\n".join(lines)


def _linear_report(title, x_name, y_name, model, degree=1, extra=""):
    parts = [title, "-" * len(title)]
    terms = []
    for beta, power in zip(model["beta"], model["powers"]):
        if power == 0:
            terms.append(_fmt(beta))
        elif power == 1:
            terms.append(f"{_fmt(beta)}*{x_name}")
        else:
            terms.append(f"{_fmt(beta)}*{x_name}^{power}")
    parts += [
        f"{y_name} = " + " + ".join(terms),
        "",
        "Summary of Fit",
        f"RSquare: {_fmt(model['r2'])}",
        f"RSquare Adj: {_fmt(model['adj_r2'])}",
        f"RMSE: {_fmt(model['rmse'])}",
        f"Mean of Response: {_fmt(model['ybar'])}",
        f"Observations: {model['n']}",
        "",
        "ANOVA",
        "Source\tDF\tSS\tMS\tF Ratio\tProb > F",
        f"Model\t{model['df_model']}\t{_fmt(model['ssr'])}\t"
        f"{_fmt(model['ssr'] / model['df_model'] if model['df_model'] else np.nan)}\t"
        f"{_fmt(model['f_value'])}\t{_fmt(model['f_p'])}",
        f"Error\t{model['df_error']}\t{_fmt(model['sse'])}\t{_fmt(model['mse'])}\t\t",
        f"C. Total\t{max(model['n'] - 1, 0)}\t{_fmt(model['sst'])}\t\t\t",
        "",
        "Parameter Estimates",
        "Term\tEstimate\tStd Error\tt Ratio\tProb>|t|",
    ]
    for beta, power, se, tval, pval in zip(
            model["beta"], model["powers"], model["stderr"],
            model["tvals"], model["pvals"]):
        term = "Intercept" if power == 0 else x_name if power == 1 else f"{x_name}^{power}"
        parts.append(f"{term}\t{_fmt(beta)}\t{_fmt(se)}\t{_fmt(tval)}\t{_fmt(pval)}")
    if degree >= 1:
        parts += ["", _lack_of_fit_note(model, extra)]
    return "\n".join(part for part in parts if part != "")


def _lack_of_fit_note(model, extra=""):
    return extra or "Lack of Fit: duplicate-X pure error check not requested for this fit."


def _lack_of_fit_for_xy(x, y, model):
    """Return a JMP-style lack-of-fit line when duplicate X values exist."""
    unique = np.unique(x)
    if len(unique) == len(x):
        return "Lack of Fit: no duplicate X values; pure error cannot be separated."
    ss_pure = 0.0
    df_pure = 0
    for value in unique:
        yy = y[x == value]
        if len(yy) > 1:
            ss_pure += float(np.sum((yy - np.mean(yy)) ** 2))
            df_pure += len(yy) - 1
    df_lof = model["df_error"] - df_pure
    ss_lof = max(model["sse"] - ss_pure, 0.0)
    if df_pure <= 0 or df_lof <= 0:
        return "Lack of Fit: duplicate X values are insufficient for a test."
    ms_lof = ss_lof / df_lof
    ms_pure = ss_pure / df_pure
    f_value = ms_lof / ms_pure if ms_pure else np.nan
    p_value = stats.f.sf(f_value, df_lof, df_pure) if np.isfinite(f_value) else np.nan
    return ("Lack of Fit\n"
            "Source\tDF\tSS\tMS\tF Ratio\tProb > F\n"
            f"Lack Of Fit\t{df_lof}\t{_fmt(ss_lof)}\t{_fmt(ms_lof)}\t{_fmt(f_value)}\t{_fmt(p_value)}\n"
            f"Pure Error\t{df_pure}\t{_fmt(ss_pure)}\t{_fmt(ms_pure)}\t\t")


def _robust_irls(x, y, loss="huber", iterations=60, c=1.345):
    X, _ = _poly_design(x, 1, True)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iterations):
        r = y - X @ beta
        scale = 1.4826 * np.median(np.abs(r - np.median(r))) or np.std(r) or 1.0
        u = r / (scale * c)
        if loss == "cauchy":
            w = 1.0 / (1.0 + u ** 2)
        else:
            w = np.ones_like(u)
            mask = np.abs(u) > 1
            w[mask] = 1 / np.abs(u[mask])
        WX = X * np.sqrt(w)[:, None]
        wy = y * np.sqrt(w)
        new_beta = np.linalg.lstsq(WX, wy, rcond=None)[0]
        if np.allclose(beta, new_beta, rtol=1e-7, atol=1e-9):
            beta = new_beta
            break
        beta = new_beta
    return beta


def _deming(x, y, ratio=1.0):
    xm, ym = np.mean(x), np.mean(y)
    sxx, sxy, _, syy = np.cov(x, y, ddof=1).flatten()
    if abs(sxy) < 1e-14:
        slope = 0.0 if syy <= ratio * sxx else np.inf
    else:
        slope = (syy - ratio * sxx + math.sqrt((syy - ratio * sxx) ** 2 + 4 * ratio * sxy ** 2)) / (2 * sxy)
    intercept = ym - slope * xm if np.isfinite(slope) else np.nan
    return slope, intercept


def _passing_bablok(x, y):
    details = _passing_bablok_details(x, y)
    return details["slope"], details["intercept"]


def _passing_bablok_details(x, y):
    order = np.argsort(x)
    x, y = np.asarray(x, dtype=float)[order], np.asarray(y, dtype=float)[order]
    n = len(x)
    slopes = []
    pairs = itertools.combinations(range(n), 2)
    for i, j in itertools.islice(pairs, 200000):
        dx = x[j] - x[i]
        if dx:
            slopes.append((y[j] - y[i]) / dx)
    slopes = np.asarray(slopes, dtype=float)
    slope = float(np.median(slopes)) if len(slopes) else np.nan
    intercepts = y - slope * x if np.isfinite(slope) else np.full(len(y), np.nan)
    intercept = float(np.median(intercepts)) if np.isfinite(slope) else np.nan
    if len(slopes):
        slope_l, slope_u = np.percentile(slopes, [2.5, 97.5])
        intercept_l, intercept_u = np.percentile(intercepts[np.isfinite(intercepts)], [2.5, 97.5])
    else:
        slope_l = slope_u = intercept_l = intercept_u = np.nan
    pred = intercept + slope * x
    residuals = y - pred
    signs = np.sign(residuals)
    signs = signs[signs != 0]
    csum = np.cumsum(signs) if len(signs) else np.array([0.0])
    max_cusum = float(np.max(np.abs(csum))) if len(csum) else np.nan
    h = max_cusum / math.sqrt(len(signs) + 1) if len(signs) else np.nan
    # Lightweight KS-style approximation: useful diagnostic, not an exact JMP clone.
    p_h = stats.kstwobign.sf(h) if np.isfinite(h) else np.nan
    tau = stats.kendalltau(x, y)
    return {
        "slope": slope, "intercept": intercept,
        "slope_l": float(slope_l), "slope_u": float(slope_u),
        "intercept_l": float(intercept_l), "intercept_u": float(intercept_u),
        "kendall_tau": tau.statistic, "kendall_p": tau.pvalue,
        "max_cusum": max_cusum, "h": h, "h_p": p_h,
    }


class OWFitYByX(_OWScatterPlot, openclass=True):
    name = "Fit Y by X"
    description = "JMP-style bivariate fit platform based on Scatter Plot."
    icon = "icons/ScatterPlot.svg"
    priority = 110
    keywords = "fit y by x, regression, bivariate, scatter, jmp"

    class Outputs(_OWScatterPlot.Outputs):
        augmented_data = Output("Data with Fit Columns", Table, default=True)
        coefficients = Output("Fit Coefficients", Table)

    settings_version = _OWScatterPlot.settings_version
    GRAPH_CLASS = OWFitYByXGraph
    graph = SettingProvider(OWFitYByXGraph)

    points_visible = Setting(True)
    points_jittered = Setting(False)
    group_var = Setting(None)
    fit_polynomial_degree = Setting(2)
    spline_smoothing = Setting(0.08)
    lowess_alpha = Setting(0.25)
    orthogonal_ratio = Setting(1.0)
    kde_levels = Setting("0.75, 0.90, 0.97")
    fit_alpha = Setting(0.05)

    class Error(_OWScatterPlot.Error):
        not_enough = Msg("At least two complete continuous X/Y rows are required.")
        fit_failed = Msg("Fit failed: {}")

    def __init__(self):
        self.results = None
        self._fit_controls_ready = False
        self._fits = []
        self._next_fit_id = 1
        self._menu = None
        self._group_menu = None
        self._undo_fit_action = None
        self._remove_last_fit_action = None
        self._clear_fits_action = None
        self._undo_fit_button = None
        self._clear_fits_button = None
        self._fit_table = None
        self._report_tabs = None
        self._updating_fit_table = False
        self._last_xy_attrs = None
        super().__init__()
        self._fit_controls_ready = True
        self._sync_scatter_regression()
        self.update_fit_results()

    def _add_graph(self):
        super()._add_graph()
        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setMinimumHeight(190)
        self.results.setMaximumHeight(290)
        self.mainArea.layout().addWidget(self.results)
        self._report_tabs = QTabWidget()
        self._report_tabs.setMinimumHeight(170)
        self.mainArea.layout().addWidget(self._report_tabs)

    def _add_controls(self):
        self._add_fit_menu()
        super()._add_controls()

    def _add_fit_menu(self):
        box = gui.vBox(self.controlArea, "Bivariate", spacing=4)
        button = QToolButton(box)
        button.setText("▼ Bivariate Fit")
        button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        button.setPopupMode(QToolButton.InstantPopup)
        button.setStyleSheet("QToolButton { color: #c00000; font-weight: bold; }")
        menu = QMenu(button)
        self._menu = menu
        self._show_points_action = QAction("Show Points", self, checkable=True, checked=True)
        self._show_points_action.triggered.connect(self.toggle_points)
        menu.addAction(self._show_points_action)
        self._jitter_action = QAction("Points Jittered", self, checkable=True)
        self._jitter_action.triggered.connect(self.toggle_jitter)
        menu.addAction(self._jitter_action)
        menu.addAction("Histogram Borders", self.add_histogram_borders)
        menu.addAction("Summary Statistics", self.add_summary_statistics)
        menu.addSeparator()
        menu.addAction("Fit Mean", self.add_fit_mean)
        menu.addAction("Fit Line", self.add_fit_line)
        poly_menu = menu.addMenu("Fit Polynomial")
        poly_menu.addAction("Configured Degree", lambda: self.add_fit_polynomial(self.fit_polynomial_degree))
        for degree in (2, 3, 4):
            poly_menu.addAction(f"Degree {degree}", lambda checked=False, d=degree: self.add_fit_polynomial(d))
        poly_menu.addAction("Other Degree...", self.add_fit_polynomial_dialog)
        poly_menu.addAction("Centered Polynomial...", self.add_fit_centered_polynomial_dialog)
        special_menu = menu.addMenu("Fit Special")
        for label, key in (
                ("Log Y", "log_y"), ("Sqrt Y", "sqrt_y"), ("Square Y", "square_y"),
                ("Reciprocal Y", "reciprocal_y"), ("Exp Y", "exp_y"),
                ("Log X", "log_x"), ("Sqrt X", "sqrt_x"), ("Square X", "square_x"),
                ("Reciprocal X", "reciprocal_x"), ("Exp X", "exp_x"),
                ("No Intercept Line", "no_intercept")):
            special_menu.addAction(label, lambda checked=False, k=key: self.add_fit_special(k))
        special_menu.addAction("Constrain Intercept...", self.add_fit_fixed_intercept_dialog)
        special_menu.addAction("Constrain Slope...", self.add_fit_fixed_slope_dialog)
        special_menu.addAction("Constrained Line...", self.add_fit_constrained_line_dialog)
        special_menu.addAction("Y = X Reference Line", self.add_y_equals_x)
        flex = menu.addMenu("Flexible")
        flex.addAction("Fit Spline", self.add_fit_spline)
        flex.addAction("Kernel Smoother / LOWESS", self.add_fit_lowess)
        flex.addAction("Fit Each Value", self.add_fit_each_value)
        ortho = menu.addMenu("Fit Orthogonal")
        ortho.addAction("Equal Variances / Deming", lambda: self.add_fit_orthogonal("deming", 1.0))
        ortho.addAction("Fit X to Y", self.add_fit_x_to_y)
        ortho.addAction("Specified Variance Ratio", self.add_fit_orthogonal_dialog)
        menu.addAction("Fit Passing-Bablok", self.add_fit_passing_bablok)
        robust = menu.addMenu("Robust")
        robust.addAction("Fit Robust / Huber", lambda: self.add_fit_robust("huber"))
        robust.addAction("Fit Cauchy", lambda: self.add_fit_robust("cauchy"))
        ellipse = menu.addMenu("Density Ellipse")
        for level in (0.50, 0.90, 0.95, 0.99):
            ellipse.addAction(f"{level:.2f}", lambda checked=False, l=level: self.add_density_ellipse(l))
        menu.addAction("Nonpar Density", self.add_nonpar_density)
        menu.addAction("Residual Diagnostics", self.add_residual_diagnostics)
        menu.addAction("Bland-Altman Analysis", self.add_bland_altman)
        self._group_menu = menu.addMenu("Group By")
        menu.addSeparator()
        menu.addAction("Hide/Show Last Fit", self.toggle_last_fit)
        self._undo_fit_action = QAction("Undo Last Fit", self)
        self._undo_fit_action.setShortcut(QKeySequence.Undo)
        self._undo_fit_action.triggered.connect(self.undo_last_fit)
        self.addAction(self._undo_fit_action)
        menu.addAction(self._undo_fit_action)
        self._remove_last_fit_action = QAction("Remove Last Fit", self)
        self._remove_last_fit_action.triggered.connect(self.remove_last_fit)
        menu.addAction(self._remove_last_fit_action)
        self._clear_fits_action = QAction("Clear All Fits", self)
        self._clear_fits_action.triggered.connect(self.clear_fits)
        menu.addAction(self._clear_fits_action)
        menu.addAction("Save Predicted/Residuals", lambda checked=False: self.commit.deferred())
        button.setMenu(menu)
        box.layout().addWidget(button)
        params = gui.vBox(self.controlArea, "Fit Parameters")
        gui.spin(params, self, "fit_polynomial_degree", 2, 12,
                 label="Polynomial degree:")
        gui.doubleSpin(params, self, "spline_smoothing", 0.0, 10.0, 0.01,
                       label="Spline smooth:", decimals=3)
        gui.doubleSpin(params, self, "lowess_alpha", 0.02, 1.0, 0.01,
                       label="LOWESS alpha:", decimals=2)
        gui.doubleSpin(params, self, "orthogonal_ratio", 0.0001, 1e6, 0.1,
                       label="Orthogonal ratio:", decimals=4)
        gui.lineEdit(params, self, "kde_levels", label="KDE levels:")
        gui.doubleSpin(params, self, "fit_alpha", 0.001, 0.5, 0.005,
                       label="Alpha:", decimals=3)
        self._undo_fit_button = gui.button(
            box, self, "Undo Last Fit", callback=self.undo_last_fit,
            autoDefault=False)
        self._undo_fit_button.setToolTip("Remove the most recently added fit (Ctrl+Z).")
        gui.button(box, self, "Residual Diagnostics",
                   callback=self.add_residual_diagnostics, autoDefault=False)
        gui.button(box, self, "Bland-Altman",
                   callback=self.add_bland_altman, autoDefault=False)
        gui.button(box, self, "Save Plot...", callback=self.save_plot,
                   autoDefault=False)
        self._clear_fits_button = gui.button(
            box, self, "Clear All Fits", callback=self.clear_fits,
            autoDefault=False)
        self._clear_fits_button.setToolTip("Remove all fit overlays and fit output columns.")
        manage = gui.vBox(self.controlArea, "Fits")
        self._fit_table = QTableWidget(0, 7)
        self._fit_table.setHorizontalHeaderLabels(
            ["Show", "Report", "Fit", "Color", "Width", "Style", "Remove"])
        self._fit_table.verticalHeader().hide()
        self._fit_table.setMinimumHeight(130)
        self._fit_table.itemChanged.connect(self._fit_table_item_changed)
        self._fit_table.cellDoubleClicked.connect(self._choose_fit_color)
        manage.layout().addWidget(self._fit_table)
        self._update_fit_action_states()

    def save_plot(self):
        saveplot.save_plot(self.graph.plot_widget, self.graph_writers,
                           filename="fit-y-by-x")

    def init_attr_values(self):
        super().init_attr_values()
        if self.data is not None and len(self.xy_model) >= 2:
            continuous = [var for var in self.xy_model if var.is_continuous]
            if len(continuous) >= 2:
                self.attr_x, self.attr_y = continuous[:2]

    def handleNewSignals(self):
        super().handleNewSignals()
        self._refresh_group_menu()
        self.redraw_fit_overlays()
        self.update_fit_results(redraw=False)

    def attr_changed(self):
        old_pair = self._last_xy_attrs
        super().attr_changed()
        new_pair = (
            self.attr_x.name if self.attr_x is not None else None,
            self.attr_y.name if self.attr_y is not None else None,
        )
        if old_pair is not None and old_pair != new_pair:
            self._fits.clear()
            self._update_fit_action_states()
            self._refresh_fit_table()
        self._last_xy_attrs = new_pair
        self._refresh_group_menu()
        self.redraw_fit_overlays()
        self.update_fit_results(redraw=False)

    def setup_plot(self):
        super().setup_plot()
        self.redraw_fit_overlays()
        self.update_fit_results(redraw=False)

    def _sync_scatter_regression(self):
        if hasattr(self, "cb_reg_line"):
            self.cb_reg_line.setChecked(False)
        self.graph.show_reg_line = False

    def can_draw_regression_line(self):
        return super().can_draw_regression_line()

    def _refresh_group_menu(self):
        if self._group_menu is None:
            return
        self._group_menu.clear()
        group = QActionGroup(self)
        none = QAction("None", self, checkable=True, checked=self.group_var is None)
        none.triggered.connect(lambda: self.set_group_var(None))
        group.addAction(none)
        self._group_menu.addAction(none)
        if self.data is None:
            return
        for var in self.data.domain.variables + self.data.domain.metas:
            if var in (self.attr_x, self.attr_y):
                continue
            action = QAction(var.name, self, checkable=True,
                             checked=self.group_var is not None and var.name == self.group_var)
            action.triggered.connect(lambda checked=False, v=var: self.set_group_var(v))
            group.addAction(action)
            self._group_menu.addAction(action)

    def set_group_var(self, var):
        self.group_var = var.name if var is not None else None
        self.update_fit_results()

    def toggle_points(self, checked):
        self.points_visible = checked
        for item_name in ("scatterplot_item", "scatterplot_item_sel"):
            item = getattr(self.graph, item_name, None)
            if item is not None:
                item.setVisible(checked)

    def toggle_jitter(self, checked):
        self.points_jittered = checked
        self.graph.jitter_continuous = checked
        if checked and self.graph.jitter_size == 0:
            self.graph.jitter_size = 5
        elif not checked:
            self.graph.jitter_size = 0
        self.graph.update_jittering()

    def _xy(self):
        if self.data is None or self.attr_x is None or self.attr_y is None:
            return None
        if not (self.attr_x.is_continuous and self.attr_y.is_continuous):
            return None
        x = np.asarray(self.get_column(self.attr_x, filter_valid=False), dtype=float)
        y = np.asarray(self.get_column(self.attr_y, filter_valid=False), dtype=float)
        x, y, used = _finite_xy(x, y)
        if len(x) < 2:
            self.Error.not_enough()
            return None
        self.Error.not_enough.clear()
        self._last_xy_attrs = (self.attr_x.name, self.attr_y.name)
        return x, y, used

    def _groups(self, used_rows):
        if self.group_var is None or self.data is None:
            return [(None, np.ones(len(used_rows), dtype=bool), None, None)]
        var = next((v for v in self.data.domain.variables + self.data.domain.metas
                    if v.name == self.group_var), None)
        if var is None:
            return [(None, np.ones(len(used_rows), dtype=bool), None, None)]
        col = np.asarray(self.get_column(var, filter_valid=False), dtype=object)[used_rows]
        groups = []
        values = []
        for val in col:
            if val is None:
                continue
            if isinstance(val, (float, np.floating)) and np.isnan(val):
                continue
            values.append(val)
        for val in sorted(set(values), key=lambda v: str(v)):
            mask = col == val
            if np.sum(mask) >= 2:
                if isinstance(var, DiscreteVariable):
                    idx = int(val)
                    label = var.values[idx] if 0 <= idx < len(var.values) else str(idx)
                else:
                    label = var.str_val(val) if hasattr(var, "str_val") else str(val)
                groups.append((label, mask, var, val))
        return groups or [(None, np.ones(len(used_rows), dtype=bool), None, None)]

    def _new_fit(self, kind, label, **kwargs):
        color = _COLORS[(self._next_fit_id - 1) % len(_COLORS)]
        fit = FitResult(kind=kind, label=f"{label} {self._next_fit_id}", color=color, **kwargs)
        self._next_fit_id += 1
        self._fits.append(fit)
        self._update_fit_action_states()
        self._refresh_fit_table()
        self.redraw_fit_overlays()
        self.update_fit_results(redraw=False)
        self.commit.deferred()
        return fit

    def _add_or_report_error(self, func):
        try:
            self.Error.fit_failed.clear()
            return func()
        except Exception as exc:  # keep menu actions non-crashing
            self.Error.fit_failed(str(exc))
            self.update_fit_results(redraw=False)
            return None

    def add_histogram_borders(self):
        """Draw compact JMP-like marginal histogram/rug borders inside the plot."""
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            xmin, xmax = float(np.min(x)), float(np.max(x))
            ymin, ymax = float(np.min(y)), float(np.max(y))
            xrange = xmax - xmin or 1.0
            yrange = ymax - ymin or 1.0
            x_counts, x_edges = np.histogram(x, bins="auto")
            y_counts, y_edges = np.histogram(y, bins="auto")
            curves = []
            x_scale = 0.08 * yrange / max(np.max(x_counts), 1)
            for count, left, right in zip(x_counts, x_edges[:-1], x_edges[1:]):
                top = ymin + count * x_scale
                curves += [
                    (np.array([left, left]), np.array([ymin, top])),
                    (np.array([left, right]), np.array([top, top])),
                    (np.array([right, right]), np.array([top, ymin])),
                ]
            y_scale = 0.08 * xrange / max(np.max(y_counts), 1)
            for count, low, high in zip(y_counts, y_edges[:-1], y_edges[1:]):
                right = xmin + count * y_scale
                curves += [
                    (np.array([xmin, right]), np.array([low, low])),
                    (np.array([right, right]), np.array([low, high])),
                    (np.array([right, xmin]), np.array([high, high])),
                ]
            rep = "\n".join([
                "Histogram Borders", "-----------------",
                "Marginal histogram borders are drawn along the lower and left plot edges.",
                f"X bins: {len(x_counts)}", f"Y bins: {len(y_counts)}",
                f"Observations: {len(x)}",
            ])
            return self._new_fit("histogram_borders", "Histogram Borders",
                                 report=rep, used_rows=used, curves=curves)
        return self._add_or_report_error(run)

    def add_summary_statistics(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            corr = stats.pearsonr(x, y).statistic if len(x) > 1 else np.nan
            report_text = "\n".join([
                "Summary Statistics", "------------------",
                f"X: {self.attr_x.name}", f"Y: {self.attr_y.name}",
                f"Rows used: {len(x)}",
                f"Mean X: {_fmt(np.mean(x))}", f"Std X: {_fmt(np.std(x, ddof=1))}",
                f"Mean Y: {_fmt(np.mean(y))}", f"Std Y: {_fmt(np.std(y, ddof=1))}",
                f"Pearson Correlation: {_fmt(corr)}",
                f"Covariance: {_fmt(np.cov(x, y, ddof=1)[0, 1])}",
            ])
            return self._new_fit("summary", "Summary", report=report_text, used_rows=used)
        return self._add_or_report_error(run)

    def add_fit_mean(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            mean = float(np.mean(y))
            pred = np.full(len(y), mean)
            sse = float(np.sum((y - mean) ** 2))
            rmse = math.sqrt(sse / max(len(y) - 1, 1))
            text = "\n".join([
                "Fit Mean", "--------",
                f"Mean: {_fmt(mean)}",
                f"Std Dev [RMSE]: {_fmt(rmse)}",
                f"Std Error: {_fmt(rmse / math.sqrt(len(y)))}",
                f"SSE: {_fmt(sse)}",
                f"Observations: {len(y)}",
            ])
            return self._new_fit("mean", "Mean", report=text, predicted=pred,
                                 residuals=y - pred, used_rows=used,
                                 coefficients=[("Intercept", mean, np.nan, np.nan, np.nan)],
                                 curves=[(np.array([np.min(x), np.max(x)]), np.array([mean, mean]))])
        return self._add_or_report_error(run)

    def add_fit_line(self):
        return self._add_poly_fit(1, "Line")

    def add_fit_polynomial_dialog(self):
        degree, ok = QInputDialog.getInt(self, "Fit Polynomial", "Degree:", 2, 2, 12)
        if ok:
            self.add_fit_polynomial(degree)

    def add_fit_polynomial(self, degree=2):
        return self._add_poly_fit(degree, f"Polynomial {degree}")

    def add_fit_centered_polynomial_dialog(self):
        degree, ok = QInputDialog.getInt(self, "Centered Polynomial", "Degree:", 2, 2, 12)
        if ok:
            return self.add_fit_centered_polynomial(degree)
        return None

    def add_fit_centered_polynomial(self, degree=2):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            center = float(np.mean(x))
            old_name = self.attr_x.name
            shifted = x - center
            model = _ols(shifted, y, degree, True)
            xs = np.linspace(np.min(x), np.max(x), 300)
            ys, ml, mu, il, iu = _poly_prediction_limits(model, xs - center, self.fit_alpha)
            row_pred, row_ml, row_mu, row_il, row_iu = _poly_prediction_limits(model, shifted, self.fit_alpha)
            curves = [(xs, ys)]
            finite = np.isfinite(ml) & np.isfinite(mu)
            color = _COLORS[(self._next_fit_id - 1) % len(_COLORS)]
            if np.any(finite):
                curves += [(xs[finite], ml[finite], color, 1, Qt.DashLine),
                           (xs[finite], mu[finite], color, 1, Qt.DashLine)]
            finite = np.isfinite(il) & np.isfinite(iu)
            if np.any(finite):
                curves += [(xs[finite], il[finite], color, 1, Qt.DotLine),
                           (xs[finite], iu[finite], color, 1, Qt.DotLine)]
            report_text = _linear_report(
                f"Fit Centered Polynomial {degree}", f"{old_name} - {_fmt(center)}",
                self.attr_y.name, model, degree,
                "Centered polynomial: powers are fit after subtracting the X mean.")
            coeffs = []
            for beta, power, se, tv, pv in zip(model["beta"], model["powers"],
                                               model["stderr"], model["tvals"], model["pvals"]):
                term = "Intercept" if power == 0 else f"({old_name}-{_fmt(center)})" if power == 1 else f"({old_name}-{_fmt(center)})^{power}"
                coeffs.append((term, beta, se, tv, pv))
            return self._new_fit("polynomial", f"Centered Polynomial {degree}",
                                 report=report_text, predicted=row_pred,
                                 residuals=y - row_pred, mean_lower=row_ml,
                                 mean_upper=row_mu, indiv_lower=row_il,
                                 indiv_upper=row_iu, used_rows=used,
                                 coefficients=coeffs, curves=curves)
        return self._add_or_report_error(run)

    def _add_poly_fit(self, degree, label, intercept=True):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            pred = np.full(len(x), np.nan)
            resid = np.full(len(x), np.nan)
            mean_lower = np.full(len(x), np.nan)
            mean_upper = np.full(len(x), np.nan)
            indiv_lower = np.full(len(x), np.nan)
            indiv_upper = np.full(len(x), np.nan)
            curves = []
            coeffs = []
            reports = []
            grouped = self.group_var is not None
            for group_index, (group_name, mask, group_var, group_value) in enumerate(self._groups(used)):
                if np.sum(mask) < degree + 1:
                    continue
                xx, yy = x[mask], y[mask]
                model = _ols(xx, yy, degree, intercept)
                xs = np.linspace(np.min(xx), np.max(xx), 300)
                ys, ml, mu, il, iu = _poly_prediction_limits(model, xs, self.fit_alpha)
                fit_color = (_group_color(group_index, group_var, group_value)
                             if grouped else _COLORS[(self._next_fit_id - 1) % len(_COLORS)])
                curves.append((xs, ys, fit_color, None, None))
                finite = np.isfinite(ml) & np.isfinite(mu)
                if np.any(finite):
                    curves.append((xs[finite], ml[finite], fit_color, 1, Qt.DashLine))
                    curves.append((xs[finite], mu[finite], fit_color, 1, Qt.DashLine))
                finite = np.isfinite(il) & np.isfinite(iu)
                if np.any(finite):
                    curves.append((xs[finite], il[finite], fit_color, 1, Qt.DotLine))
                    curves.append((xs[finite], iu[finite], fit_color, 1, Qt.DotLine))
                row_pred, row_ml, row_mu, row_il, row_iu = _poly_prediction_limits(model, xx, self.fit_alpha)
                pred[mask] = row_pred
                resid[mask] = yy - row_pred
                mean_lower[mask] = row_ml
                mean_upper[mask] = row_mu
                indiv_lower[mask] = row_il
                indiv_upper[mask] = row_iu
                title = f"Fit {label}" + (f" - {self.group_var}={group_name}" if group_name is not None else "")
                report_text = _linear_report(
                    title, self.attr_x.name, self.attr_y.name, model, degree,
                    _lack_of_fit_for_xy(xx, yy, model))
                if np.any(np.isfinite(row_ml)):
                    level = 100 * (1 - self.fit_alpha)
                    report_text += f"\n\nConfidence Curves\n{level:g}% mean confidence curves are drawn with dashed lines; {level:g}% individual prediction curves are drawn with dotted lines."
                reports.append(report_text)
                for beta, power, se, tv, pv in zip(
                        model["beta"], model["powers"], model["stderr"],
                        model["tvals"], model["pvals"]):
                    term = "Intercept" if power == 0 else self.attr_x.name if power == 1 else f"{self.attr_x.name}^{power}"
                    if group_name is not None:
                        term = f"{self.group_var}={group_name}: {term}"
                    coeffs.append((term, beta, se, tv, pv))
            if not curves:
                raise ValueError("not enough rows for fit")
            return self._new_fit("polynomial", label, report="\n\n".join(reports),
                                 predicted=pred, residuals=resid,
                                 mean_lower=mean_lower, mean_upper=mean_upper,
                                 indiv_lower=indiv_lower, indiv_upper=indiv_upper,
                                 used_rows=used, coefficients=coeffs,
                                 curves=curves)
        return self._add_or_report_error(run)

    def add_fit_special(self, transform="log_y"):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            label = transform.replace("_", " ").title()
            tx, ty = x.copy(), y.copy()
            inverse = lambda z: z
            x_label = self.attr_x.name
            y_label = self.attr_y.name
            intercept = True
            if transform == "log_y":
                mask = y > 0; ty = np.log(y[mask]); tx = x[mask]; used2 = used[mask]; inverse = np.exp; y_label = f"log({y_label})"
            elif transform == "sqrt_y":
                mask = y >= 0; ty = np.sqrt(y[mask]); tx = x[mask]; used2 = used[mask]; inverse = lambda z: z ** 2; y_label = f"sqrt({y_label})"
            elif transform == "square_y":
                mask = np.ones(len(y), dtype=bool); ty = y ** 2; tx = x; used2 = used; inverse = lambda z: np.sqrt(np.maximum(z, 0)); y_label = f"{y_label}^2"
            elif transform == "reciprocal_y":
                mask = y != 0; ty = 1 / y[mask]; tx = x[mask]; used2 = used[mask]; inverse = lambda z: 1 / z; y_label = f"1/{y_label}"
            elif transform == "exp_y":
                mask = np.ones(len(y), dtype=bool); ty = np.exp(y); tx = x; used2 = used; inverse = lambda z: np.log(np.maximum(z, np.nextafter(0, 1))); y_label = f"exp({y_label})"
            elif transform == "log_x":
                mask = x > 0; tx = np.log(x[mask]); ty = y[mask]; used2 = used[mask]; x_label = f"log({x_label})"
            elif transform == "sqrt_x":
                mask = x >= 0; tx = np.sqrt(x[mask]); ty = y[mask]; used2 = used[mask]; x_label = f"sqrt({x_label})"
            elif transform == "square_x":
                mask = np.ones(len(x), dtype=bool); tx = x ** 2; ty = y; used2 = used; x_label = f"{x_label}^2"
            elif transform == "reciprocal_x":
                mask = x != 0; tx = 1 / x[mask]; ty = y[mask]; used2 = used[mask]; x_label = f"1/{x_label}"
            elif transform == "exp_x":
                mask = np.ones(len(x), dtype=bool); tx = np.exp(x); ty = y; used2 = used; x_label = f"exp({x_label})"
            elif transform == "no_intercept":
                used2 = used; intercept = False
            else:
                used2 = used
            if len(tx) < 2:
                raise ValueError("not enough rows after transform")
            model = _ols(tx, ty, 1, intercept)
            xs = np.linspace(np.min(x), np.max(x), 300)
            if transform == "log_x":
                px = np.log(xs.clip(min=np.nextafter(0, 1)))
            elif transform == "sqrt_x":
                px = np.sqrt(np.maximum(xs, 0))
            elif transform == "square_x":
                px = xs ** 2
            elif transform == "reciprocal_x":
                px = 1 / np.where(xs == 0, np.nan, xs)
            elif transform == "exp_x":
                px = np.exp(xs)
            else:
                px = xs
            ys = inverse(_poly_predict(model, px))
            pred = inverse(model["fitted"])
            rep = _linear_report(f"Fit Special: {label}", x_label, y_label, model, 1,
                                 "Fit Special uses a transformed least-squares fit.")
            coeffs = [("Intercept" if p == 0 else x_label, b, se, tv, pv)
                      for b, p, se, tv, pv in zip(model["beta"], model["powers"],
                                                  model["stderr"], model["tvals"],
                                                  model["pvals"])]
            return self._new_fit("special", label, report=rep, predicted=pred,
                                 residuals=y[np.isin(used, used2)] - pred,
                                 used_rows=used2, coefficients=coeffs,
                                 curves=[(xs[np.isfinite(ys)], ys[np.isfinite(ys)])])
        return self._add_or_report_error(run)

    def add_fit_fixed_intercept_dialog(self):
        intercept, ok = QInputDialog.getDouble(
            self, "Constrain Intercept", "Intercept value:", 0.0, -1e12, 1e12, 6)
        if ok:
            return self.add_fit_fixed_intercept(intercept)
        return None

    def add_fit_fixed_slope_dialog(self):
        slope, ok = QInputDialog.getDouble(
            self, "Constrain Slope", "Slope value:", 1.0, -1e12, 1e12, 6)
        if ok:
            return self.add_fit_fixed_slope(slope)
        return None

    def add_fit_fixed_intercept(self, intercept=0.0):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            denom = float(np.sum(x ** 2))
            slope = float(np.sum(x * (y - intercept)) / denom) if denom else np.nan
            return self._add_constrained_line_result("Fixed Intercept", intercept, slope, x, y, used,
                                                     "Intercept is user-constrained; slope is least-squares fit.")
        return self._add_or_report_error(run)

    def add_fit_fixed_slope(self, slope=1.0):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            intercept = float(np.mean(y - slope * x))
            return self._add_constrained_line_result("Fixed Slope", intercept, slope, x, y, used,
                                                     "Slope is user-constrained; intercept is least-squares fit.")
        return self._add_or_report_error(run)

    def add_fit_constrained_line_dialog(self):
        intercept, ok = QInputDialog.getDouble(
            self, "Constrained Line", "Intercept value:", 0.0, -1e12, 1e12, 6)
        if not ok:
            return None
        slope, ok = QInputDialog.getDouble(
            self, "Constrained Line", "Slope value:", 1.0, -1e12, 1e12, 6)
        if not ok:
            return None
        return self.add_fit_constrained_line(intercept, slope)

    def add_fit_constrained_line(self, intercept=0.0, slope=1.0):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            return self._add_constrained_line_result(
                "Constrained Line", intercept, slope, x, y, used,
                "Both intercept and slope are user-constrained.")
        return self._add_or_report_error(run)

    def _add_constrained_line_result(self, label, intercept, slope, x, y, used, note):
        xs = np.array([np.min(x), np.max(x)])
        pred = intercept + slope * x
        rep = "\n".join([
            f"Fit Special: {label}", "-" * (13 + len(label)),
            f"{self.attr_y.name} = {_fmt(intercept)} + {_fmt(slope)}*{self.attr_x.name}",
            note,
            f"Observations: {len(x)}",
            f"RMSE: {_fmt(math.sqrt(np.mean((y - pred) ** 2)))}",
        ])
        return self._new_fit("special", label, report=rep,
                             predicted=pred, residuals=y - pred, used_rows=used,
                             coefficients=[("Intercept", intercept, np.nan, np.nan, np.nan),
                                           (self.attr_x.name, slope, np.nan, np.nan, np.nan)],
                             curves=[(xs, intercept + slope * xs)])

    def add_y_equals_x(self):
        return self.add_fit_constrained_line(0.0, 1.0)

    def add_fit_spline(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            order = np.argsort(x)
            xs0, ys0 = x[order], y[order]
            smoothing = max(float(self.spline_smoothing), 0.0)
            spline = interpolate.UnivariateSpline(xs0, ys0, s=len(x) * np.var(y) * smoothing)
            xs = np.linspace(np.min(x), np.max(x), 300)
            pred = spline(x)
            rep = "\n".join(["Fit Spline", "----------",
                             "Method: scipy UnivariateSpline penalized least squares",
                             f"Smoothing parameter multiplier: {_fmt(smoothing)}",
                             f"Spline weighted residual: {_fmt(spline.get_residual())}",
                             f"Observations: {len(x)}",
                             f"RMSE: {_fmt(math.sqrt(np.mean((y - pred) ** 2)))}",
                             "Note: practical JMP-style approximation, not JMP's exact spline implementation."])
            return self._new_fit("spline", "Spline", report=rep, predicted=pred,
                                 residuals=y - pred, used_rows=used, curves=[(xs, spline(xs))])
        return self._add_or_report_error(run)

    def add_fit_lowess(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            xs = np.linspace(np.min(x), np.max(x), 240)
            alpha = min(max(float(self.lowess_alpha), 0.02), 1.0)
            bandwidth = max((np.max(x) - np.min(x)) * alpha, np.finfo(float).eps)
            ys = []
            for xi in xs:
                w = np.exp(-0.5 * ((x - xi) / bandwidth) ** 2)
                X = np.column_stack((np.ones_like(x), x - xi))
                beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
                ys.append(beta[0])
            pred = np.interp(x, xs, ys)
            rep = "\n".join(["Kernel Smoother / LOWESS", "-----------------------",
                             "Method: local linear Gaussian kernel smoother",
                             f"Alpha: {_fmt(alpha)}",
                             f"Bandwidth: {_fmt(bandwidth)}",
                             f"Observations: {len(x)}",
                             f"RMSE: {_fmt(math.sqrt(np.mean((y - pred) ** 2)))}",
                             "Note: practical LOWESS-style approximation."])
            return self._new_fit("lowess", "LOWESS", report=rep, predicted=pred,
                                 residuals=y - pred, used_rows=used, curves=[(xs, np.asarray(ys))])
        return self._add_or_report_error(run)

    def add_fit_each_value(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            uniq = np.unique(x)
            means = np.array([np.mean(y[x == v]) for v in uniq])
            pred = np.array([means[np.where(uniq == v)[0][0]] for v in x])
            rep = "\n".join(["Fit Each Value", "--------------",
                             f"Unique X values: {len(uniq)}",
                             f"Observations: {len(x)}",
                             f"RMSE: {_fmt(math.sqrt(np.mean((y - pred) ** 2)))}"])
            return self._new_fit("each", "Each Value", report=rep, predicted=pred,
                                 residuals=y - pred, used_rows=used, curves=[(uniq, means)])
        return self._add_or_report_error(run)

    def add_fit_orthogonal_dialog(self):
        ratio, ok = QInputDialog.getDouble(self, "Specified Variance Ratio",
                                           "Y error variance / X error variance:",
                                           self.orthogonal_ratio, 0.0001, 1e6, 4)
        if ok:
            self.orthogonal_ratio = ratio
            self.add_fit_orthogonal("deming", ratio)

    def add_fit_orthogonal(self, mode="deming", ratio=1.0):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            slope, intercept = _deming(x, y, ratio)
            xs = np.array([np.min(x), np.max(x)])
            pred = intercept + slope * x
            label = "Orthogonal Deming" if ratio == 1 else f"Deming Ratio {ratio:g}"
            corr = stats.pearsonr(x, y).statistic if np.std(x) and np.std(y) else np.nan
            rep = "\n".join([label, "-" * len(label),
                             f"{self.attr_y.name} = {_fmt(intercept)} + {_fmt(slope)}*{self.attr_x.name}",
                             "Method: closed-form Deming/orthogonal regression",
                             f"Variance ratio: {_fmt(ratio)}",
                             f"Observations: {len(x)}",
                             f"RMSE (vertical): {_fmt(math.sqrt(np.mean((y - pred) ** 2)))}",
                             "",
                             "Orthogonal Fit Ratio Summary",
                             f"{self.attr_x.name}: mean={_fmt(np.mean(x))}, std={_fmt(np.std(x, ddof=1))}",
                             f"{self.attr_y.name}: mean={_fmt(np.mean(y))}, std={_fmt(np.std(y, ddof=1))}",
                             f"Correlation: {_fmt(corr)}"])
            return self._new_fit("orthogonal", "Orthogonal", report=rep, predicted=pred,
                                 residuals=y - pred, used_rows=used,
                                 coefficients=[("Intercept", intercept, np.nan, np.nan, np.nan),
                                               (self.attr_x.name, slope, np.nan, np.nan, np.nan)],
                                 curves=[(xs, intercept + slope * xs)])
        return self._add_or_report_error(run)

    def add_fit_x_to_y(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            model = _ols(y, x, 1, True)
            b0, b1 = model["beta"]
            slope = 1 / b1 if b1 else np.nan
            intercept = -b0 / b1 if b1 else np.nan
            xs = np.array([np.min(x), np.max(x)])
            pred = intercept + slope * x
            rep = "\n".join(["Fit X to Y", "----------",
                             f"{self.attr_y.name} = {_fmt(intercept)} + {_fmt(slope)}*{self.attr_x.name}",
                             f"Observations: {len(x)}",
                             f"RMSE (vertical): {_fmt(math.sqrt(np.mean((y - pred) ** 2)))}"])
            return self._new_fit("x_to_y", "X to Y", report=rep, predicted=pred,
                                 residuals=y - pred, used_rows=used,
                                 coefficients=[("Intercept", intercept, np.nan, np.nan, np.nan),
                                               (self.attr_x.name, slope, np.nan, np.nan, np.nan)],
                                 curves=[(xs, intercept + slope * xs)])
        return self._add_or_report_error(run)

    def add_fit_passing_bablok(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            details = _passing_bablok_details(x, y)
            slope, intercept = details["slope"], details["intercept"]
            xs = np.array([np.min(x), np.max(x)])
            pred = intercept + slope * x
            color = _COLORS[(self._next_fit_id - 1) % len(_COLORS)]
            rep = "\n".join(["Fit Passing-Bablok", "------------------",
                             f"{self.attr_y.name} = {_fmt(intercept)} + {_fmt(slope)}*{self.attr_x.name}",
                             "Method: Passing-Bablok median pairwise slopes",
                             f"Observations: {len(x)}",
                             "Large data are capped at 200k slope pairs.",
                             f"RMSE (vertical): {_fmt(math.sqrt(np.mean((y - pred) ** 2)))}",
                             "",
                             "Nonparametric: Kendall's tau",
                             f"Kendall tau: {_fmt(details['kendall_tau'])}",
                             f"Prob>|tau|: {_fmt(details['kendall_p'])}",
                             "",
                             "CUSUM Test of Linearity (approximate)",
                             f"Max CUSUM: {_fmt(details['max_cusum'])}",
                             f"H: {_fmt(details['h'])}",
                             f"Prob > H: {_fmt(details['h_p'])}",
                             "",
                             "Parameter Estimates (approximate percentile CI)",
                             "Term\tEstimate\tLower 95%\tUpper 95%",
                             f"Intercept\t{_fmt(intercept)}\t{_fmt(details['intercept_l'])}\t{_fmt(details['intercept_u'])}",
                             f"{self.attr_x.name}\t{_fmt(slope)}\t{_fmt(details['slope_l'])}\t{_fmt(details['slope_u'])}"])
            return self._new_fit("passing_bablok", "Passing-Bablok", report=rep,
                                 predicted=pred, residuals=y - pred, used_rows=used,
                                 coefficients=[("Intercept", intercept, np.nan, np.nan, np.nan),
                                               (self.attr_x.name, slope, np.nan, np.nan, np.nan)],
                                 curves=[(xs, intercept + slope * xs),
                                         (xs, xs, "#808080", 1, Qt.DashLine)])
        return self._add_or_report_error(run)

    def add_fit_robust(self, loss="huber"):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            beta = _robust_irls(x, y, loss)
            intercept, slope = beta
            xs = np.array([np.min(x), np.max(x)])
            pred = intercept + slope * x
            title = "Fit Cauchy" if loss == "cauchy" else "Fit Robust / Huber"
            sigma = math.sqrt(np.mean((y - pred) ** 2))
            null = y - np.mean(y)
            chi = (np.sum(null ** 2) - np.sum((y - pred) ** 2)) / (sigma ** 2) if sigma else np.nan
            pval = stats.chi2.sf(max(chi, 0), 1) if np.isfinite(chi) else np.nan
            logworth = -math.log10(pval) if pval and pval > 0 else np.nan
            rep = "\n".join([title, "-" * len(title),
                             f"{self.attr_y.name} = {_fmt(intercept)} + {_fmt(slope)}*{self.attr_x.name}",
                             "Method: local robust IRLS approximation",
                             f"Observations: {len(x)}",
                             f"Sigma: {_fmt(sigma)}",
                             f"ChiSquare: {_fmt(chi)}",
                             f"PValue: {_fmt(pval)}",
                             f"LogWorth: {_fmt(logworth)}",
                             "",
                             "Parameter\tRobust Estimate\tStd Error",
                             f"Intercept\t{_fmt(intercept)}\tn/a",
                             f"{self.attr_x.name}\t{_fmt(slope)}\tn/a",
                             "Note: practical robust fit, not JMP's exact optimizer."])
            return self._new_fit("robust", title.replace("Fit ", ""), report=rep,
                                 predicted=pred, residuals=y - pred, used_rows=used,
                                 coefficients=[("Intercept", intercept, np.nan, np.nan, np.nan),
                                               (self.attr_x.name, slope, np.nan, np.nan, np.nan)],
                                 curves=[(xs, intercept + slope * xs)])
        return self._add_or_report_error(run)

    def add_density_ellipse(self, level=0.95):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            ellipses = []
            reports = ["Density Ellipse", "---------------"]
            grouped = self.group_var is not None
            for group_index, (gname, mask, group_var, group_value) in enumerate(self._groups(used)):
                xx, yy = x[mask], y[mask]
                if len(xx) < 3:
                    continue
                pts = np.vstack((xx, yy))
                mu = np.mean(pts, axis=1)
                cov = np.cov(pts)
                vals, vecs = np.linalg.eigh(cov)
                angle = np.linspace(0, 2 * np.pi, 241)
                scale = math.sqrt(stats.chi2.ppf(level, 2))
                circle = np.vstack((np.cos(angle), np.sin(angle)))
                ellipse = (vecs @ (np.sqrt(np.maximum(vals, 0))[:, None] * scale * circle)) + mu[:, None]
                ellipse_color = (_group_color(group_index, group_var, group_value)
                                 if grouped else _COLORS[(self._next_fit_id - 1) % len(_COLORS)])
                ellipses.append((ellipse[0], ellipse[1], ellipse_color, None, None))
                corr = stats.pearsonr(xx, yy)
                reports += [
                    f"{gname or 'All'}:",
                    f"  {self.attr_x.name} mean={_fmt(mu[0])}, std={_fmt(np.std(xx, ddof=1))}",
                    f"  {self.attr_y.name} mean={_fmt(mu[1])}, std={_fmt(np.std(yy, ddof=1))}",
                    f"  Level={_fmt(level)}, Correlation={_fmt(corr.statistic)}, Signif. Prob={_fmt(corr.pvalue)}, Number={len(xx)}",
                ]
            reports.append("Method: bivariate normal ellipse using chi-square scaling.")
            return self._new_fit("ellipse", f"Ellipse {level:.2f}", report="\n".join(reports),
                                 used_rows=used, ellipses=ellipses)
        return self._add_or_report_error(run)

    def add_nonpar_density(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            if len(x) < 5:
                raise ValueError("need at least five points")
            kde = stats.gaussian_kde(np.vstack((x, y)))
            xi = np.linspace(np.min(x), np.max(x), 80)
            yi = np.linspace(np.min(y), np.max(y), 80)
            xx, yy = np.meshgrid(xi, yi, indexing="ij")
            z = kde(np.vstack((xx.ravel(), yy.ravel()))).reshape(xx.shape)
            probs = _parse_levels(self.kde_levels)
            levels = np.quantile(z[np.isfinite(z)], probs)
            rep = "\n".join(["Nonpar Density", "--------------",
                             "Method: scipy Gaussian KDE contour approximation.",
                             f"Density quantile levels: {', '.join(_fmt(p) for p in probs)}",
                             f"Observations: {len(x)}"])
            return self._new_fit("kde", "Density", report=rep, used_rows=used,
                                 contours=[(z, (xi[0], xi[-1], yi[0], yi[-1]), lv)
                                           for lv in levels])
        return self._add_or_report_error(run)

    def _last_fit_with_residuals(self):
        return next((fit for fit in reversed(self._fits)
                     if fit.predicted is not None and fit.residuals is not None
                     and fit.used_rows is not None), None)

    def add_residual_diagnostics(self):
        def run():
            fit = self._last_fit_with_residuals()
            if fit is None:
                raise ValueError("add a regression-style fit before requesting diagnostics")
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            row_to_pos = {row: i for i, row in enumerate(used)}
            pos = np.array([row_to_pos[row] for row in fit.used_rows if row in row_to_pos], dtype=int)
            if len(pos) != len(fit.used_rows):
                # Attribute/data changed; fall back to matching the current finite rows length.
                pos = np.arange(min(len(x), len(fit.predicted)))
            report_text = _residual_diagnostics_report(
                fit.label, x[pos], y[pos], fit.predicted[:len(pos)], fit.residuals[:len(pos)])
            return self._new_fit("diagnostics", "Residual Diagnostics",
                                 report=report_text, show_report=True)
        return self._add_or_report_error(run)

    def add_bland_altman(self):
        def run():
            xy = self._xy()
            if xy is None:
                return None
            x, y, used = xy
            diff = y - x
            avg = (x + y) / 2
            bias = float(np.mean(diff))
            sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan
            z = stats.norm.ppf(0.975)
            lower = bias - z * sd if np.isfinite(sd) else np.nan
            upper = bias + z * sd if np.isfinite(sd) else np.nan
            ttest = stats.ttest_rel(y, x) if len(diff) > 1 else None
            corr = stats.pearsonr(avg, diff).statistic if len(diff) > 1 and np.std(avg) else np.nan
            rep = "\n".join([
                "Bland-Altman Analysis", "----------------------",
                f"Paired observations: {len(diff)}",
                f"Bias mean(Y-X): {_fmt(bias)}",
                f"Std dev difference: {_fmt(sd)}",
                f"Lower 95% limit of agreement: {_fmt(lower)}",
                f"Upper 95% limit of agreement: {_fmt(upper)}",
                f"Paired t-test t Ratio: {_fmt(ttest.statistic if ttest is not None else np.nan)}",
                f"Paired t-test Prob>|t|: {_fmt(ttest.pvalue if ttest is not None else np.nan)}",
                f"Correlation average vs difference: {_fmt(corr)}",
            ])
            return self._new_fit("bland_altman", "Bland-Altman", report=rep,
                                 used_rows=used)
        return self._add_or_report_error(run)

    def toggle_last_fit(self):
        if self._fits:
            self._fits[-1].visible = not self._fits[-1].visible
            self._refresh_fit_table()
            self.redraw_fit_overlays()
            self.update_fit_results(redraw=False)

    def undo_last_fit(self):
        self.remove_last_fit()

    def remove_last_fit(self):
        if self._fits:
            self._fits.pop()
            self._update_fit_action_states()
            self._refresh_fit_table()
            self.redraw_fit_overlays()
            self.update_fit_results(redraw=False)
            self.commit.deferred()

    def clear_fits(self):
        self._fits.clear()
        self._update_fit_action_states()
        self._refresh_fit_table()
        self.redraw_fit_overlays()
        self.update_fit_results(redraw=False)
        self.commit.deferred()

    def _update_fit_action_states(self):
        enabled = bool(self._fits)
        for action in (self._undo_fit_action, self._remove_last_fit_action,
                       self._clear_fits_action):
            if action is not None:
                action.setEnabled(enabled)
        for button in (self._undo_fit_button, self._clear_fits_button):
            if button is not None:
                button.setEnabled(enabled)

    def _fit_by_label(self, label):
        return next((fit for fit in self._fits if fit.label == label), None)

    def _refresh_fit_table(self):
        if self._fit_table is None:
            return
        self._updating_fit_table = True
        try:
            self._fit_table.setRowCount(len(self._fits))
            for row, fit in enumerate(self._fits):
                show = QTableWidgetItem()
                show.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                show.setCheckState(Qt.Checked if fit.visible else Qt.Unchecked)
                self._fit_table.setItem(row, 0, show)

                report_item = QTableWidgetItem()
                report_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                report_item.setCheckState(Qt.Checked if fit.show_report else Qt.Unchecked)
                self._fit_table.setItem(row, 1, report_item)

                name = QTableWidgetItem(fit.label)
                name.setFlags(Qt.ItemIsEnabled)
                self._fit_table.setItem(row, 2, name)

                color = QTableWidgetItem(fit.color)
                color.setBackground(QColor(fit.color))
                color.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self._fit_table.setItem(row, 3, color)

                width = QSpinBox()
                width.setRange(1, 8)
                width.setValue(fit.width)
                width.valueChanged.connect(lambda value, f=fit: self._set_fit_width(f, value))
                self._fit_table.setCellWidget(row, 4, width)

                style = QComboBox()
                for name_, style_ in _STYLE_ITEMS:
                    style.addItem(name_, style_)
                style.setCurrentText(_style_name(fit.style))
                style.currentIndexChanged.connect(
                    lambda index, box=style, f=fit: self._set_fit_style(f, box.itemData(index)))
                self._fit_table.setCellWidget(row, 5, style)

                remove = QToolButton()
                remove.setText("×")
                remove.clicked.connect(lambda checked=False, f=fit: self._remove_fit(f))
                self._fit_table.setCellWidget(row, 6, remove)
            self._fit_table.resizeColumnsToContents()
        finally:
            self._updating_fit_table = False

    def _fit_table_item_changed(self, item):
        if self._updating_fit_table:
            return
        row = item.row()
        if not 0 <= row < len(self._fits):
            return
        fit = self._fits[row]
        if item.column() == 0:
            fit.visible = item.checkState() == Qt.Checked
            self.redraw_fit_overlays()
        elif item.column() == 1:
            fit.show_report = item.checkState() == Qt.Checked
        self.update_fit_results(redraw=False)
        self.commit.deferred()

    def _set_fit_width(self, fit, value):
        fit.width = value
        self.redraw_fit_overlays()

    def _set_fit_style(self, fit, style):
        fit.style = style
        self.redraw_fit_overlays()

    def _remove_fit(self, fit):
        if fit in self._fits:
            self._fits.remove(fit)
            self._update_fit_action_states()
            self._refresh_fit_table()
            self.redraw_fit_overlays()
            self.update_fit_results(redraw=False)
            self.commit.deferred()

    def _choose_fit_color(self, row, _column):
        if row < 0 or row >= len(self._fits):
            return
        fit = self._fits[row]
        color = QColorDialog.getColor(QColor(fit.color), self, "Fit Color")
        if color.isValid():
            fit.color = color.name()
            self._refresh_fit_table()
            self.redraw_fit_overlays()

    def redraw_fit_overlays(self):
        if self.graph is None:
            return
        self.graph.clear_fit_items()
        for idx, fit in enumerate(self._fits):
            fit.items.clear()
            if not fit.visible:
                continue
            color = fit.color or _COLORS[idx % len(_COLORS)]
            for curve in fit.curves:
                if len(curve) == 2:
                    x, y = curve
                    curve_color, curve_width, curve_style = color, fit.width, fit.style
                else:
                    x, y, curve_color, curve_width, curve_style = curve
                    curve_width = fit.width if curve_width is None else curve_width
                    curve_style = fit.style if curve_style is None else curve_style
                fit.items.append(self.graph.add_fit_curve(x, y, curve_color, curve_width, curve_style))
            for ellipse in fit.ellipses:
                if len(ellipse) == 2:
                    x, y = ellipse
                    ellipse_color, ellipse_width, ellipse_style = color, fit.width, fit.style
                else:
                    x, y, ellipse_color, ellipse_width, ellipse_style = ellipse
                    ellipse_width = fit.width if ellipse_width is None else ellipse_width
                    ellipse_style = fit.style if ellipse_style is None else ellipse_style
                fit.items.append(self.graph.add_fit_ellipse(
                    x, y, ellipse_color, ellipse_width, ellipse_style))
            for grid, bounds, level in fit.contours:
                fit.items.append(self.graph.add_fit_contour(grid, bounds, level, color, fit.width))

    def update_fit_results(self, redraw=True):
        if self.results is None:
            return
        if redraw:
            self.redraw_fit_overlays()
        if self._report_tabs is not None:
            self._report_tabs.clear()
        if self.data is None:
            self.results.setPlainText("Connect a data table, then choose X and Y.")
            return
        if self.attr_x is None or self.attr_y is None:
            self.results.setPlainText("Choose X and Y variables.")
            return
        if not (self.attr_x.is_continuous and self.attr_y.is_continuous):
            self.results.setPlainText("Fit Y by X currently supports continuous X and Y.")
            return
        if not self._fits:
            self.results.setPlainText("Choose a fit from Bivariate Fit.")
            return
        parts = []
        for fit in self._fits:
            if fit.show_report:
                state = "" if fit.visible else " (hidden)"
                parts.append(f"[{fit.label}{state}]\n{fit.report}")
                if self._report_tabs is not None:
                    text = QPlainTextEdit()
                    text.setReadOnly(True)
                    text.setPlainText(fit.report)
                    self._report_tabs.addTab(text, fit.label[:24])
        self.results.setPlainText("\n\n".join(parts))

    @gui.deferred
    def commit(self):
        super().commit()
        self.Outputs.augmented_data.send(self._make_augmented_data())
        self.Outputs.coefficients.send(self._make_coefficients_table())

    def _make_augmented_data(self):
        if self.data is None or not self._fits:
            return None
        table = self.data
        for fit in self._fits:
            if fit.predicted is None or fit.used_rows is None:
                continue
            pred = np.full(len(self.data), np.nan)
            resid = np.full(len(self.data), np.nan)
            pred[fit.used_rows] = fit.predicted
            if fit.residuals is not None:
                resid[fit.used_rows] = fit.residuals
            prefix = fit.label.replace(" ", "_")
            table = table.add_column(ContinuousVariable(f"{prefix}_Predicted"), pred, to_metas=True)
            table = table.add_column(ContinuousVariable(f"{prefix}_Residual"), resid, to_metas=True)
            for attr, suffix in (("mean_lower", "Lower_95_Mean"),
                                 ("mean_upper", "Upper_95_Mean"),
                                 ("indiv_lower", "Lower_95_Indiv"),
                                 ("indiv_upper", "Upper_95_Indiv")):
                values = getattr(fit, attr, None)
                if values is None:
                    continue
                col = np.full(len(self.data), np.nan)
                col[fit.used_rows] = values
                table = table.add_column(ContinuousVariable(f"{prefix}_{suffix}"), col, to_metas=True)
        return table

    def _make_coefficients_table(self):
        rows = []
        metas = []
        for fit in self._fits:
            for term, estimate, stderr, tval, pval in fit.coefficients:
                rows.append([estimate, stderr, tval, pval])
                metas.append([fit.label, term])
        if not rows:
            return None
        attrs = [ContinuousVariable(n) for n in ("Estimate", "Std Error", "t Ratio", "Prob>|t|")]
        domain = Domain(attrs, metas=[StringVariable("Fit"), StringVariable("Term")])
        return Table.from_numpy(domain, np.asarray(rows, dtype=float), metas=np.asarray(metas, dtype=object))

    def _get_send_report_caption(self):
        caption = super()._get_send_report_caption()
        fit_caption = report.render_items_vert((
            ("Bivariate Fits", ", ".join(f.label for f in self._fits) or "None"),
            ("Group By", self.group_var or "None"),
        ))
        return caption + fit_caption


# Orange widget discovery scans imported classes in module-global insertion order.
# Keep only this widget's classes visible so Fit Y by X does not mask Scatter Plot.
del _OWScatterPlot, _OWScatterPlotGraph


if __name__ == "__main__":  # pragma: no cover
    table = Table("iris")
    WidgetPreview(OWFitYByX).run(set_data=table)
