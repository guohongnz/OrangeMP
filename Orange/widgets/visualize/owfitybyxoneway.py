"""JMP-style Fit Y by X Oneway widget for continuous Y by categorical X."""

import math

import numpy as np
import pyqtgraph as pg
from scipy import stats

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import (
    QAction, QInputDialog, QMenu, QPlainTextEdit, QTabWidget, QTableWidget,
    QTableWidgetItem, QToolButton
)

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.widgets import gui, report
from Orange.widgets.settings import ContextSetting, DomainContextHandler
from Orange.widgets.utils import saveplot
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import OWWidget, Input, Output, Msg


_COLORS = (
    "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860",
    "#da8bc3", "#ccb974", "#64b5cd", "#2f4b7c", "#7a5195", "#ef5675",
)


class DraggableAxisItem(pg.AxisItem):
    """Axis that pans/zooms its linked view when dragged/wheeled, JMP-style."""

    def mouseDragEvent(self, ev):
        view = self.linkedView()
        if view is None or ev.button() != Qt.LeftButton:
            ev.ignore()
            return
        ev.accept()
        if not ev.isStart():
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
            center = sum(xr) / 2
            half = (xr[1] - xr[0]) * factor / 2
            view.setXRange(center - half, center + half, padding=0)
        else:
            center = sum(yr) / 2
            half = (yr[1] - yr[0]) * factor / 2
            view.setYRange(center - half, center + half, padding=0)


def _fmt(value, digits=6):
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}g}"


def _safe_name(var, raw):
    if isinstance(var, DiscreteVariable):
        if np.isnan(raw):
            return None
        idx = int(raw)
        return var.values[idx] if 0 <= idx < len(var.values) else str(idx)
    return var.repr_val(raw)


def _group_values(data, y_var, x_var):
    y = np.asarray(data.get_column(y_var), dtype=float)
    x = np.asarray(data.get_column(x_var), dtype=float)
    mask = np.isfinite(y) & np.isfinite(x)
    y, x = y[mask], x[mask]
    groups = []
    for raw in sorted(np.unique(x), key=lambda v: str(_safe_name(x_var, v))):
        name = _safe_name(x_var, raw)
        if name is None:
            continue
        vals = y[x == raw].astype(float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            groups.append((name, vals))
    return groups


def _summary_stats(groups):
    rows = []
    for name, vals in groups:
        n = len(vals)
        mean = float(np.mean(vals)) if n else np.nan
        sd = float(np.std(vals, ddof=1)) if n > 1 else np.nan
        se = sd / math.sqrt(n) if n > 1 else np.nan
        q = np.percentile(vals, [0, 25, 50, 75, 100]) if n else [np.nan] * 5
        rows.append({
            "name": name, "n": n, "mean": mean, "sd": sd, "se": se,
            "min": q[0], "q1": q[1], "median": q[2], "q3": q[3], "max": q[4],
        })
    return rows


def _anova(groups):
    vals = [v for _, v in groups if len(v)]
    if len(vals) < 2 or any(len(v) < 2 for v in vals):
        return None
    all_y = np.concatenate(vals)
    n = len(all_y)
    k = len(vals)
    grand = float(np.mean(all_y))
    ss_between = sum(len(v) * (float(np.mean(v)) - grand) ** 2 for v in vals)
    ss_within = sum(float(np.sum((v - np.mean(v)) ** 2)) for v in vals)
    df_between = k - 1
    df_within = n - k
    ms_between = ss_between / df_between if df_between else np.nan
    ms_within = ss_within / df_within if df_within else np.nan
    f = ms_between / ms_within if ms_within else np.nan
    p = stats.f.sf(f, df_between, df_within) if np.isfinite(f) else np.nan
    r2 = ss_between / (ss_between + ss_within) if ss_between + ss_within else np.nan
    return {
        "n": n, "k": k, "grand": grand, "ss_between": ss_between,
        "ss_within": ss_within, "ss_total": ss_between + ss_within,
        "df_between": df_between, "df_within": df_within, "df_total": n - 1,
        "ms_between": ms_between, "ms_within": ms_within,
        "f": f, "p": p, "r2": r2, "rmse": math.sqrt(ms_within) if np.isfinite(ms_within) else np.nan,
    }


def _welch_anova(groups):
    rows = [(name, v, len(v), np.mean(v), np.var(v, ddof=1))
            for name, v in groups if len(v) > 1]
    k = len(rows)
    if k < 2 or any(var <= 0 or not np.isfinite(var) for _, _, _, _, var in rows):
        return None
    w = np.array([n / var for _, _, n, _, var in rows], dtype=float)
    means = np.array([mean for _, _, _, mean, _ in rows], dtype=float)
    ns = np.array([n for _, _, n, _, _ in rows], dtype=float)
    ybar = float(np.sum(w * means) / np.sum(w))
    numerator = np.sum(w * (means - ybar) ** 2) / (k - 1)
    c = 1 + (2 * (k - 2) / (k ** 2 - 1)) * np.sum((1 / (ns - 1)) * (1 - w / np.sum(w)) ** 2)
    f = numerator / c
    df1 = k - 1
    df2 = (k ** 2 - 1) / (3 * np.sum((1 / (ns - 1)) * (1 - w / np.sum(w)) ** 2))
    p = stats.f.sf(f, df1, df2) if np.isfinite(f) and np.isfinite(df2) else np.nan
    return {"f": f, "df1": df1, "df2": df2, "p": p}


def _levene(groups, center="median"):
    vals = [v for _, v in groups if len(v) > 1]
    if len(vals) < 2:
        return None
    stat, p = stats.levene(*vals, center=center)
    return stat, p


def _bartlett(groups):
    vals = [v for _, v in groups if len(v) > 1]
    if len(vals) < 2:
        return None
    stat, p = stats.bartlett(*vals)
    return stat, p


def _nonparametric(groups):
    vals = [v for _, v in groups if len(v)]
    if len(vals) < 2:
        return None, None
    kw = stats.kruskal(*vals) if all(len(v) for v in vals) else None
    if len(vals) == 2:
        mw = stats.mannwhitneyu(vals[0], vals[1], alternative="two-sided")
    else:
        mw = None
    return kw, mw


def _pairwise(groups, mse=None, df=None):
    rows = []
    usable = [(name, v) for name, v in groups if len(v) > 1]
    k = len(usable)
    for i in range(k):
        name1, a = usable[i]
        for j in range(i + 1, k):
            name2, b = usable[j]
            diff = float(np.mean(a) - np.mean(b))
            se_welch = math.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
            t_welch = diff / se_welch if se_welch else np.nan
            df_welch = se_welch ** 4 / ((np.var(a, ddof=1) / len(a)) ** 2 / (len(a) - 1) +
                                        (np.var(b, ddof=1) / len(b)) ** 2 / (len(b) - 1)) if se_welch else np.nan
            p_welch = 2 * stats.t.sf(abs(t_welch), df_welch) if np.isfinite(t_welch) else np.nan
            tukey_p = np.nan
            if mse is not None and df is not None and np.isfinite(mse) and df > 0:
                se_tukey = math.sqrt(mse / 2 * (1 / len(a) + 1 / len(b)))
                q = abs(diff) / se_tukey if se_tukey else np.nan
                tukey_p = stats.studentized_range.sf(q, k, df) if np.isfinite(q) else np.nan
            rows.append((name1, name2, diff, t_welch, df_welch, p_welch, tukey_p))
    return rows


def _games_howell(groups):
    rows = []
    usable = [(name, v) for name, v in groups if len(v) > 1]
    k = len(usable)
    for i, (name1, a) in enumerate(usable):
        for name2, b in usable[i + 1:]:
            va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
            na, nb = len(a), len(b)
            diff = float(np.mean(a) - np.mean(b))
            se = math.sqrt(va / na + vb / nb)
            t = diff / se if se else np.nan
            df = (va / na + vb / nb) ** 2 / (
                (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
            ) if se else np.nan
            q = abs(t) * math.sqrt(2) if np.isfinite(t) else np.nan
            p = stats.studentized_range.sf(q, k, df) if np.isfinite(q) and np.isfinite(df) else np.nan
            rows.append((name1, name2, diff, t, df, p))
    return rows


def _dunnett_vs_control(groups, control_name=None):
    if len(groups) < 2:
        return []
    control_name = control_name or groups[0][0]
    control = next((vals for name, vals in groups if name == control_name), None)
    if control is None or len(control) < 2:
        return []
    rows = []
    for name, vals in groups:
        if name == control_name or len(vals) < 2:
            continue
        diff = float(np.mean(vals) - np.mean(control))
        se = math.sqrt(np.var(vals, ddof=1) / len(vals) +
                       np.var(control, ddof=1) / len(control))
        t = diff / se if se else np.nan
        df = se ** 4 / (
            (np.var(vals, ddof=1) / len(vals)) ** 2 / (len(vals) - 1) +
            (np.var(control, ddof=1) / len(control)) ** 2 / (len(control) - 1)
        ) if se else np.nan
        # Practical approximation: Sidak-adjusted two-sided Welch p-value.
        raw = 2 * stats.t.sf(abs(t), df) if np.isfinite(t) and np.isfinite(df) else np.nan
        p = 1 - (1 - raw) ** (len(groups) - 1) if np.isfinite(raw) else np.nan
        rows.append((control_name, name, diff, t, df, min(p, 1) if np.isfinite(p) else np.nan))
    return rows


def _robust_location(vals, loss="huber", iterations=60):
    vals = np.asarray(vals, dtype=float)
    mu = float(np.median(vals))
    for _ in range(iterations):
        r = vals - mu
        scale = 1.4826 * np.median(np.abs(r - np.median(r))) or np.std(vals) or 1.0
        u = r / scale
        if loss == "cauchy":
            weights = 1 / (1 + u ** 2)
        else:
            c = 1.345
            weights = np.minimum(1, c / np.maximum(np.abs(u), np.finfo(float).eps))
        denom = np.sum(weights)
        if not denom:
            break
        new_mu = float(np.sum(weights * vals) / denom)
        if abs(new_mu - mu) < 1e-10:
            mu = new_mu
            break
        mu = new_mu
    sigma = math.sqrt(float(np.mean((vals - mu) ** 2))) if len(vals) else np.nan
    return mu, sigma


def _robust_group_estimates(groups):
    rows = []
    for name, vals in groups:
        if len(vals):
            huber, huber_sigma = _robust_location(vals, "huber")
            cauchy, cauchy_sigma = _robust_location(vals, "cauchy")
            rows.append((name, len(vals), huber, huber_sigma, cauchy, cauchy_sigma))
    return rows


def _normal_quantile_rows(groups):
    rows = []
    for name, vals in groups:
        if len(vals) < 3:
            continue
        osm, osr = stats.probplot(vals, dist="norm", fit=False)
        corr = stats.pearsonr(osm, osr).statistic if len(osr) > 1 else np.nan
        shapiro = stats.shapiro(vals).pvalue if len(vals) <= 5000 else np.nan
        rows.append((name, len(vals), corr, shapiro))
    return rows


class OWFitYByXOneway(OWWidget):
    name = "Fit Y by X - Oneway"
    description = "JMP-style one-way analysis for continuous Y by categorical X."
    icon = "icons/BoxPlot.svg"
    priority = 111
    keywords = "fit y by x, oneway, anova, box plot, jmp"

    class Inputs:
        data = Input("Data", Table)

    class Outputs:
        summary = Output("Oneway Summary", Table)
        pairwise = Output("Pairwise Comparisons", Table)
        anova = Output("Oneway ANOVA", Table)
        tests = Output("Oneway Tests", Table)
        robust = Output("Robust Estimates", Table)

    class Error(OWWidget.Error):
        not_enough = Msg("Choose a continuous Y and categorical X with at least two groups.")

    settingsHandler = DomainContextHandler()
    y_var = ContextSetting(None)
    x_var = ContextSetting(None)
    show_points = ContextSetting(True)
    show_mean_lines = ContextSetting(True)
    show_mean_diamonds = ContextSetting(True)
    show_box = ContextSetting(True)
    show_quantiles = ContextSetting(True)
    show_anova = ContextSetting(True)
    show_stddev = ContextSetting(True)
    show_unequal = ContextSetting(True)
    show_nonparametric = ContextSetting(True)
    show_compare_means = ContextSetting(True)
    show_robust = ContextSetting(False)
    show_normal_quantile = ContextSetting(False)
    alpha = ContextSetting(0.05)

    def __init__(self):
        super().__init__()
        self.data = None
        self.groups = []
        self.y_model = DomainModel(valid_types=ContinuousVariable)
        self.x_model = DomainModel(valid_types=DiscreteVariable)

        box = gui.vBox(self.controlArea, "Variables")
        gui.comboBox(box, self, "y_var", label="Y, Response:", model=self.y_model,
                     contentsLength=12, searchable=True, orientation=Qt.Horizontal,
                     callback=self.update_analysis)
        gui.comboBox(box, self, "x_var", label="X, Factor:", model=self.x_model,
                     contentsLength=12, searchable=True, orientation=Qt.Horizontal,
                     callback=self.update_analysis)

        opts = gui.vBox(self.controlArea, "Plot")
        self._add_analysis_menu(opts)
        gui.checkBox(opts, self, "show_points", "Show points", callback=self.update_analysis)
        gui.checkBox(opts, self, "show_box", "Box plots", callback=self.update_analysis)
        gui.checkBox(opts, self, "show_mean_diamonds", "Mean diamonds", callback=self.update_analysis)
        gui.checkBox(opts, self, "show_mean_lines", "Mean CI lines", callback=self.update_analysis)
        gui.doubleSpin(opts, self, "alpha", 0.001, 0.5, 0.005,
                       label="Alpha:", decimals=3, callback=self.update_analysis)
        gui.button(opts, self, "Refresh", callback=self.update_analysis, autoDefault=False)
        gui.button(opts, self, "Save Plot...", callback=self.save_plot, autoDefault=False)

        self.plot = pg.PlotWidget(
            background="w",
            axisItems={"left": DraggableAxisItem("left"),
                       "bottom": DraggableAxisItem("bottom")})
        self.plot.setMinimumHeight(220)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=True, y=True)
        self.plot.getPlotItem().buttonsHidden = True
        self.plot.setToolTip("Drag inside the plot to pan. Drag the X or Y axis to move only that scale; mouse-wheel over an axis to zoom that scale.")
        self.mainArea.layout().addWidget(self.plot)
        self.stats_table = QTableWidget()
        self.stats_table.setMinimumHeight(90)
        self.mainArea.layout().addWidget(self.stats_table)
        self.report_tabs = QTabWidget()
        self.report_tabs.setMinimumHeight(130)
        self.mainArea.layout().addWidget(self.report_tabs)
        self.report_tables = {}
        for name in ("Summary", "ANOVA", "Unequal Var", "Nonparametric",
                     "Pairwise", "Robust", "Normal Q"):
            table = QTableWidget()
            table.setAlternatingRowColors(True)
            self.report_tables[name] = table
            self.report_tabs.addTab(table, name)
        self.report_text = QPlainTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(80)
        self.report_text.setMaximumHeight(160)
        self.mainArea.layout().addWidget(self.report_text)

    def _add_analysis_menu(self, box):
        button = QToolButton(box)
        button.setText("▼ Oneway Analysis")
        button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        button.setPopupMode(QToolButton.InstantPopup)
        button.setStyleSheet("QToolButton { color: #c00000; font-weight: bold; }")
        menu = QMenu(button)
        for label, attr in (
                ("Quantiles", "show_quantiles"),
                ("Means/ANOVA", "show_anova"),
                ("Means and Std Dev", "show_stddev"),
                ("Unequal Variances", "show_unequal"),
                ("Nonparametric", "show_nonparametric"),
                ("Compare Means", "show_compare_means"),
                ("Robust", "show_robust"),
                ("Normal Quantile Plot", "show_normal_quantile")):
            action = QAction(label, self, checkable=True, checked=getattr(self, attr))
            action.triggered.connect(lambda checked, a=attr: self._set_report_toggle(a, checked))
            menu.addAction(action)
        menu.addSeparator()
        menu.addAction("Set Alpha...", self._set_alpha_dialog)
        button.setMenu(menu)
        box.layout().addWidget(button)

    def _set_report_toggle(self, attr, checked):
        setattr(self, attr, checked)
        self.update_analysis()

    def _set_alpha_dialog(self):
        alpha, ok = QInputDialog.getDouble(
            self, "Set Alpha", "Alpha:", self.alpha, 0.001, 0.5, 3)
        if ok:
            self.alpha = alpha
            self.update_analysis()

    @Inputs.data
    def set_data(self, data):
        self.closeContext()
        self.data = data
        self.y_model.set_domain(data.domain if data is not None else None)
        self.x_model.set_domain(data.domain if data is not None else None)
        if data is not None:
            cont = [v for v in data.domain.variables + data.domain.metas if isinstance(v, ContinuousVariable)]
            disc = [v for v in data.domain.variables + data.domain.metas if isinstance(v, DiscreteVariable)]
            if self.y_var not in cont:
                self.y_var = cont[0] if cont else None
            if self.x_var not in disc:
                self.x_var = disc[0] if disc else None
        self.openContext(data)
        self.update_analysis()

    def update_analysis(self):
        self.Error.not_enough.clear()
        self.plot.clear()
        if self.data is None or self.y_var is None or self.x_var is None:
            self.report_text.setPlainText("Connect data, then choose continuous Y and categorical X.")
            self._clear_tables()
            self.Outputs.summary.send(None)
            self.Outputs.pairwise.send(None)
            self.Outputs.anova.send(None)
            self.Outputs.tests.send(None)
            self.Outputs.robust.send(None)
            return
        self.groups = _group_values(self.data, self.y_var, self.x_var)
        if len(self.groups) < 2:
            self.Error.not_enough()
            self.report_text.setPlainText("Need at least two non-empty groups.")
            self._clear_tables()
            self.Outputs.summary.send(None)
            self.Outputs.pairwise.send(None)
            self.Outputs.anova.send(None)
            self.Outputs.tests.send(None)
            self.Outputs.robust.send(None)
            return
        self._draw_plot()
        self._update_stats_table()
        self._update_report_tables()
        self.report_text.setPlainText(self._make_report())
        self.Outputs.summary.send(self._summary_table())
        self.Outputs.pairwise.send(self._pairwise_table())
        self.Outputs.anova.send(self._anova_table())
        self.Outputs.tests.send(self._tests_table())
        self.Outputs.robust.send(self._robust_table())

    def save_plot(self):
        saveplot.save_plot(self.plot, self.graph_writers,
                           filename="fit-y-by-x-oneway")

    def _draw_plot(self):
        self.plot.clear()
        plot_item = self.plot.getPlotItem()
        plot_item.showAxis("left", True)
        plot_item.showAxis("bottom", True)
        plot_item.showAxis("right", False)
        plot_item.showAxis("top", False)
        plot_item.setLabel("left", self.y_var.name)
        plot_item.setLabel("bottom", self.x_var.name)
        plot_item.getAxis("left").setPen(pg.mkPen("#333333"))
        plot_item.getAxis("left").setTextPen(pg.mkPen("#333333"))
        plot_item.getAxis("bottom").setPen(pg.mkPen("#333333"))
        plot_item.getAxis("bottom").setTextPen(pg.mkPen("#333333"))
        plot_item.getAxis("left").setStyle(showValues=True)
        plot_item.getAxis("bottom").setStyle(showValues=True, tickTextOffset=10)
        ticks = []
        rng = np.random.default_rng(12345)
        for i, (name, vals) in enumerate(self.groups, start=1):
            color = _COLORS[(i - 1) % len(_COLORS)]
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            se = sd / math.sqrt(len(vals)) if len(vals) > 1 else np.nan
            ci = stats.t.ppf(1 - self.alpha / 2, len(vals) - 1) * se if len(vals) > 1 else np.nan
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
            if self.show_points:
                jitter = rng.uniform(-0.12, 0.12, len(vals))
                self.plot.addItem(pg.ScatterPlotItem(
                    x=np.full(len(vals), i) + jitter, y=vals, size=7,
                    brush=pg.mkBrush(color), pen=pg.mkPen("#333333", width=0.4)))
            if self.show_box:
                pen = pg.mkPen("#333333", width=1.2)
                brush = pg.mkBrush(color + "80")
                self.plot.addItem(pg.BarGraphItem(x=[i], height=[q3 - q1], y0=[q1], width=0.45, brush=brush, pen=pen))
                self.plot.plot([i - 0.25, i + 0.25], [med, med], pen=pg.mkPen("#000000", width=2))
                self.plot.plot([i, i], [vmin, q1], pen=pen)
                self.plot.plot([i, i], [q3, vmax], pen=pen)
                self.plot.plot([i - 0.15, i + 0.15], [vmin, vmin], pen=pen)
                self.plot.plot([i - 0.15, i + 0.15], [vmax, vmax], pen=pen)
            if self.show_mean_diamonds and np.isfinite(ci):
                left, right = i - 0.32, i + 0.32
                diamond_x = np.array([left, i, right, i, left], dtype=float)
                diamond_y = np.array([mean, mean + ci, mean, mean - ci, mean], dtype=float)
                self.plot.addItem(pg.PlotCurveItem(
                    diamond_x, diamond_y,
                    pen=pg.mkPen("#c00000", width=2),
                    brush=pg.mkBrush(192, 0, 0, 35), fillLevel=mean))
            if self.show_mean_lines:
                self.plot.plot([i - 0.28, i + 0.28], [mean, mean], pen=pg.mkPen("#c00000", width=2))
                if np.isfinite(ci):
                    self.plot.plot([i, i], [mean - ci, mean + ci], pen=pg.mkPen("#c00000", width=1.5, style=Qt.DashLine))
                    self.plot.plot([i - 0.12, i + 0.12], [mean - ci, mean - ci], pen=pg.mkPen("#c00000", width=1.5))
                    self.plot.plot([i - 0.12, i + 0.12], [mean + ci, mean + ci], pen=pg.mkPen("#c00000", width=1.5))
            ticks.append((i, name))
        y_all = np.concatenate([vals for _, vals in self.groups])
        ymin, ymax = float(np.min(y_all)), float(np.max(y_all))
        pad = (ymax - ymin) * 0.08 or 1.0
        self.plot.getAxis("bottom").setTicks([ticks])
        self.plot.setXRange(0.4, len(self.groups) + 0.6, padding=0)
        self.plot.setYRange(ymin - pad, ymax + pad, padding=0)
        self.plot.showGrid(x=False, y=True, alpha=0.25)

    def _clear_tables(self):
        for table in [self.stats_table, *getattr(self, "report_tables", {}).values()]:
            table.clear()
            table.setRowCount(0)
            table.setColumnCount(0)

    def _set_table(self, table, headers, rows):
        table.clear()
        table.setColumnCount(len(headers))
        table.setRowCount(len(rows))
        table.setHorizontalHeaderLabels(headers)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                if value is None:
                    text = ""
                elif isinstance(value, (int, np.integer)):
                    text = str(value)
                elif isinstance(value, (float, np.floating)):
                    text = _fmt(float(value))
                else:
                    text = str(value)
                item = QTableWidgetItem(text)
                if c > 0:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, c, item)
        table.resizeColumnsToContents()

    def _update_stats_table(self):
        rows = _summary_stats(self.groups)
        headers = [
            "Level", "N", "Mean", "Lower 95%", "Upper 95%", "Std Dev",
            "Std Error", "Min", "Q1", "Median", "Q3", "Max",
        ]
        table_rows = []
        for row in rows:
            n = row["n"]
            ci = (stats.t.ppf(1 - self.alpha / 2, n - 1) * row["se"]
                  if n > 1 and np.isfinite(row["se"]) else np.nan)
            table_rows.append([
                row["name"], n, row["mean"], row["mean"] - ci, row["mean"] + ci,
                row["sd"], row["se"], row["min"], row["q1"], row["median"],
                row["q3"], row["max"],
            ])
        self._set_table(self.stats_table, headers, table_rows)

    def _update_report_tables(self):
        anova = _anova(self.groups)
        welch = _welch_anova(self.groups)
        lev_med = _levene(self.groups, "median")
        lev_mean = _levene(self.groups, "mean")
        bartlett = _bartlett(self.groups)
        kw, mw = _nonparametric(self.groups)
        pairwise = _pairwise(self.groups, anova["ms_within"] if anova else None,
                             anova["df_within"] if anova else None)
        games = _games_howell(self.groups)
        dunnett = _dunnett_vs_control(self.groups)
        robust = _robust_group_estimates(self.groups)
        normal_q = _normal_quantile_rows(self.groups)

        summary_rows = []
        if anova and self.show_anova:
            summary_rows = [
                ["RSquare", anova["r2"]],
                ["Root Mean Square Error", anova["rmse"]],
                ["Mean of Response", anova["grand"]],
                ["Observations", anova["n"]],
                ["Alpha", self.alpha],
            ]
        self._set_table(self.report_tables["Summary"], ["Metric", "Value"], summary_rows)

        anova_rows = []
        if anova and self.show_anova:
            anova_rows = [
                [self.x_var.name, anova["df_between"], anova["ss_between"], anova["ms_between"], anova["f"], anova["p"]],
                ["Error", anova["df_within"], anova["ss_within"], anova["ms_within"], None, None],
                ["C. Total", anova["df_total"], anova["ss_total"], None, None, None],
            ]
        self._set_table(self.report_tables["ANOVA"],
                        ["Source", "DF", "Sum of Squares", "Mean Square", "F Ratio", "Prob > F"],
                        anova_rows)

        unequal_rows = []
        if self.show_unequal and welch:
            unequal_rows.append(["Welch ANOVA", welch["f"], welch["df1"], welch["df2"], welch["p"]])
        if self.show_unequal and lev_med:
            unequal_rows.append(["Brown-Forsythe / Levene median", lev_med[0], None, None, lev_med[1]])
        if self.show_unequal and lev_mean:
            unequal_rows.append(["Levene mean", lev_mean[0], None, None, lev_mean[1]])
        if self.show_unequal and bartlett:
            unequal_rows.append(["Bartlett", bartlett[0], None, None, bartlett[1]])
        self._set_table(self.report_tables["Unequal Var"],
                        ["Test", "Statistic", "DF Num", "DF Den", "Prob"], unequal_rows)

        nonpar_rows = []
        if self.show_nonparametric and kw:
            nonpar_rows.append(["Kruskal-Wallis", kw.statistic, None, kw.pvalue])
        if self.show_nonparametric and mw:
            nonpar_rows.append(["Wilcoxon / Mann-Whitney", mw.statistic, None, mw.pvalue])
        self._set_table(self.report_tables["Nonparametric"],
                        ["Test", "Statistic", "DF", "Prob"], nonpar_rows)

        pair_rows = []
        if self.show_compare_means:
            pair_rows.extend([[a, b, diff, t, df, p, tukey_p, "Welch/Tukey"]
                              for a, b, diff, t, df, p, tukey_p in pairwise])
            pair_rows.extend([[a, b, diff, t, df, p, np.nan, "Games-Howell"]
                              for a, b, diff, t, df, p in games])
            pair_rows.extend([[control, level, diff, t, df, p, np.nan, "Dunnett approx."]
                              for control, level, diff, t, df, p in dunnett])
        self._set_table(self.report_tables["Pairwise"],
                        ["Level 1", "Level 2", "Difference", "Welch t", "DF", "Prob>|t|", "Tukey Prob", "Method"],
                        pair_rows)

        robust_rows = [[name, n, huber, hs, cauchy, cs]
                       for name, n, huber, hs, cauchy, cs in robust] if self.show_robust else []
        self._set_table(self.report_tables["Robust"],
                        ["Level", "N", "Huber Mean", "Huber Sigma", "Cauchy Mean", "Cauchy Sigma"],
                        robust_rows)

        normal_rows = [[name, n, corr, p]
                       for name, n, corr, p in normal_q] if self.show_normal_quantile else []
        self._set_table(self.report_tables["Normal Q"],
                        ["Level", "N", "Normal Quantile Corr", "Shapiro Prob"],
                        normal_rows)

    def _make_report(self):
        summaries = _summary_stats(self.groups)
        anova = _anova(self.groups)
        welch = _welch_anova(self.groups)
        lev_med = _levene(self.groups, "median")
        lev_mean = _levene(self.groups, "mean")
        bartlett = _bartlett(self.groups)
        kw, mw = _nonparametric(self.groups)
        pairwise = _pairwise(self.groups, anova["ms_within"] if anova else None,
                             anova["df_within"] if anova else None)
        games = _games_howell(self.groups)
        dunnett = _dunnett_vs_control(self.groups)
        robust = _robust_group_estimates(self.groups)
        normal_q = _normal_quantile_rows(self.groups)
        parts = [
            "Fit Y by X - Oneway", "--------------------",
            f"Y, Response: {self.y_var.name}",
            f"X, Factor: {self.x_var.name}",
            f"Alpha: {_fmt(self.alpha)}",
            "",
        ]
        if self.show_quantiles:
            parts += ["Quantiles", "Level\tMin\t25%\tMedian\t75%\tMax"]
            for r in summaries:
                parts.append(f"{r['name']}\t{_fmt(r['min'])}\t{_fmt(r['q1'])}\t{_fmt(r['median'])}\t{_fmt(r['q3'])}\t{_fmt(r['max'])}")
        if self.show_stddev:
            parts += ["", "Means and Std Deviations", "Level\tNumber\tMean\tStd Dev\tStd Error"]
            for r in summaries:
                parts.append(f"{r['name']}\t{r['n']}\t{_fmt(r['mean'])}\t{_fmt(r['sd'])}\t{_fmt(r['se'])}")
        if anova and self.show_anova:
            parts += [
                "", "Means/ANOVA", "Source\tDF\tSum of Squares\tMean Square\tF Ratio\tProb > F",
                f"{self.x_var.name}\t{anova['df_between']}\t{_fmt(anova['ss_between'])}\t{_fmt(anova['ms_between'])}\t{_fmt(anova['f'])}\t{_fmt(anova['p'])}",
                f"Error\t{anova['df_within']}\t{_fmt(anova['ss_within'])}\t{_fmt(anova['ms_within'])}\t\t",
                f"C. Total\t{anova['df_total']}\t{_fmt(anova['ss_total'])}\t\t\t",
                "", "Summary of Fit",
                f"RSquare: {_fmt(anova['r2'])}",
                f"Root Mean Square Error: {_fmt(anova['rmse'])}",
                f"Mean of Response: {_fmt(anova['grand'])}",
                f"Observations: {anova['n']}",
            ]
        if welch and self.show_unequal:
            parts += ["", "Unequal Variances", "Welch ANOVA",
                      f"F Ratio: {_fmt(welch['f'])}", f"DF Num: {_fmt(welch['df1'])}",
                      f"DF Den: {_fmt(welch['df2'])}", f"Prob > F: {_fmt(welch['p'])}"]
        if self.show_unequal and (lev_med or lev_mean or bartlett):
            parts += ["", "Tests That Variances Are Equal"]
            if lev_med:
                parts.append(f"Brown-Forsythe/Levene median: F={_fmt(lev_med[0])}, Prob > F={_fmt(lev_med[1])}")
            if lev_mean:
                parts.append(f"Levene mean: F={_fmt(lev_mean[0])}, Prob > F={_fmt(lev_mean[1])}")
            if bartlett:
                parts.append(f"Bartlett: ChiSquare={_fmt(bartlett[0])}, Prob > ChiSq={_fmt(bartlett[1])}")
        if self.show_nonparametric and kw:
            parts += ["", "Nonparametric Tests",
                      f"Kruskal-Wallis: ChiSquare={_fmt(kw.statistic)}, Prob>ChiSq={_fmt(kw.pvalue)}"]
        if self.show_nonparametric and mw:
            parts.append(f"Wilcoxon/Mann-Whitney: U={_fmt(mw.statistic)}, Prob>|Z|={_fmt(mw.pvalue)}")
        if self.show_compare_means and pairwise:
            parts += ["", "Compare Means - Each Pair", "Level - Level\tDifference\tWelch t\tDF\tProb>|t|\tTukey Prob"]
            for a, b, diff, t, df, p, tukey_p in pairwise:
                parts.append(f"{a} - {b}\t{_fmt(diff)}\t{_fmt(t)}\t{_fmt(df)}\t{_fmt(p)}\t{_fmt(tukey_p)}")
        if self.show_compare_means and games:
            parts += ["", "Games-Howell All Pairs (approx.)", "Level - Level\tDifference\tWelch t\tDF\tProb"]
            for a, b, diff, t, df, p in games:
                parts.append(f"{a} - {b}\t{_fmt(diff)}\t{_fmt(t)}\t{_fmt(df)}\t{_fmt(p)}")
        if self.show_compare_means and dunnett:
            parts += ["", "Dunnett With Control (Sidak/Welch approx.)", "Control - Level\tDifference\tWelch t\tDF\tProb"]
            for control, level, diff, t, df, p in dunnett:
                parts.append(f"{control} - {level}\t{_fmt(diff)}\t{_fmt(t)}\t{_fmt(df)}\t{_fmt(p)}")
        if self.show_robust and robust:
            parts += ["", "Robust Fits", "Level\tN\tHuber Mean\tHuber Sigma\tCauchy Mean\tCauchy Sigma"]
            for name, n, huber, hs, cauchy, cs in robust:
                parts.append(f"{name}\t{n}\t{_fmt(huber)}\t{_fmt(hs)}\t{_fmt(cauchy)}\t{_fmt(cs)}")
            parts.append("Note: robust locations use local IRLS approximations.")
        if self.show_normal_quantile and normal_q:
            parts += ["", "Normal Quantile Summary", "Level\tN\tCorrelation\tShapiro Prob"]
            for name, n, corr, p in normal_q:
                parts.append(f"{name}\t{n}\t{_fmt(corr)}\t{_fmt(p)}")
        parts += ["", "Notes", "JMP-style practical implementation using scipy/numpy; approximate methods are labelled."]
        return "\n".join(parts)

    def _summary_table(self):
        rows = _summary_stats(self.groups)
        if not rows:
            return None
        attrs = [ContinuousVariable(n) for n in ("N", "Mean", "Std Dev", "Std Error", "Min", "Q1", "Median", "Q3", "Max")]
        domain = Domain(attrs, metas=[StringVariable("Level")])
        X = np.array([[r["n"], r["mean"], r["sd"], r["se"], r["min"], r["q1"], r["median"], r["q3"], r["max"]] for r in rows], dtype=float)
        metas = np.array([[r["name"]] for r in rows], dtype=object)
        return Table.from_numpy(domain, X, metas=metas)

    def _pairwise_table(self):
        anova = _anova(self.groups)
        rows = _pairwise(self.groups, anova["ms_within"] if anova else None,
                         anova["df_within"] if anova else None)
        games = _games_howell(self.groups)
        dunnett = _dunnett_vs_control(self.groups)
        all_rows = (
            [(a, b, diff, t, df, p, tukey_p, "Welch/Tukey")
             for a, b, diff, t, df, p, tukey_p in rows] +
            [(a, b, diff, t, df, p, np.nan, "Games-Howell")
             for a, b, diff, t, df, p in games] +
            [(control, level, diff, t, df, p, np.nan, "Dunnett approx.")
             for control, level, diff, t, df, p in dunnett]
        )
        if not all_rows:
            return None
        attrs = [ContinuousVariable(n) for n in ("Difference", "Welch t", "DF", "Prob>|t|", "Tukey Prob")]
        domain = Domain(attrs, metas=[
            StringVariable("Level 1"), StringVariable("Level 2"),
            StringVariable("Method")])
        X = np.array([[diff, t, df, p, tukey_p]
                      for _, _, diff, t, df, p, tukey_p, _ in all_rows], dtype=float)
        metas = np.array([[a, b, method] for a, b, *_, method in all_rows], dtype=object)
        return Table.from_numpy(domain, X, metas=metas)

    def _anova_table(self):
        anova = _anova(self.groups)
        if not anova:
            return None
        attrs = [ContinuousVariable(n) for n in
                 ("DF", "Sum of Squares", "Mean Square", "F Ratio", "Prob > F")]
        domain = Domain(attrs, metas=[StringVariable("Source")])
        rows = [
            [anova["df_between"], anova["ss_between"], anova["ms_between"], anova["f"], anova["p"]],
            [anova["df_within"], anova["ss_within"], anova["ms_within"], np.nan, np.nan],
            [anova["df_total"], anova["ss_total"], np.nan, np.nan, np.nan],
        ]
        metas = np.array([[self.x_var.name], ["Error"], ["C. Total"]], dtype=object)
        return Table.from_numpy(domain, np.asarray(rows, dtype=float), metas=metas)

    def _tests_table(self):
        anova = _anova(self.groups)
        welch = _welch_anova(self.groups)
        lev_med = _levene(self.groups, "median")
        lev_mean = _levene(self.groups, "mean")
        bartlett = _bartlett(self.groups)
        kw, mw = _nonparametric(self.groups)
        rows = []
        if anova:
            rows.append(("ANOVA", anova["f"], anova["df_between"], anova["df_within"], anova["p"]))
        if welch:
            rows.append(("Welch ANOVA", welch["f"], welch["df1"], welch["df2"], welch["p"]))
        if lev_med:
            rows.append(("Brown-Forsythe / Levene median", lev_med[0], np.nan, np.nan, lev_med[1]))
        if lev_mean:
            rows.append(("Levene mean", lev_mean[0], np.nan, np.nan, lev_mean[1]))
        if bartlett:
            rows.append(("Bartlett", bartlett[0], np.nan, np.nan, bartlett[1]))
        if kw:
            rows.append(("Kruskal-Wallis", kw.statistic, np.nan, np.nan, kw.pvalue))
        if mw:
            rows.append(("Wilcoxon / Mann-Whitney", mw.statistic, np.nan, np.nan, mw.pvalue))
        if not rows:
            return None
        domain = Domain(
            [ContinuousVariable(n) for n in ("Statistic", "DF 1", "DF 2", "Prob")],
            metas=[StringVariable("Test")])
        return Table.from_numpy(
            domain,
            np.asarray([[stat, df1, df2, p] for _, stat, df1, df2, p in rows], dtype=float),
            metas=np.asarray([[name] for name, *_ in rows], dtype=object))

    def _robust_table(self):
        rows = _robust_group_estimates(self.groups)
        if not rows:
            return None
        domain = Domain(
            [ContinuousVariable(n) for n in
             ("N", "Huber Mean", "Huber Sigma", "Cauchy Mean", "Cauchy Sigma")],
            metas=[StringVariable("Level")])
        X = np.asarray([[n, huber, hs, cauchy, cs]
                        for _, n, huber, hs, cauchy, cs in rows], dtype=float)
        metas = np.asarray([[name] for name, *_ in rows], dtype=object)
        return Table.from_numpy(domain, X, metas=metas)

    def _get_send_report_caption(self):
        caption = report.render_items_vert((("Y", self.y_var.name if self.y_var else ""),
                                            ("X", self.x_var.name if self.x_var else "")))
        return caption + "<pre>" + self.report_text.toPlainText() + "</pre>"


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWFitYByXOneway).run(set_data=Table("iris"))
