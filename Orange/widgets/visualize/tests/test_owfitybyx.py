import unittest

import numpy as np
from AnyQt.QtGui import QColor

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.visualize.owfitybyx import (
    DraggableFitAxisItem, OWFitYByX, _ols
)


def bivariate_table(with_missing=False):
    x = np.linspace(0, 9, 10)
    y = 2 + 3 * x
    g = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)
    if with_missing:
        y[3] = np.nan
    domain = Domain(
        [ContinuousVariable("x"), ContinuousVariable("y"),
         DiscreteVariable("g", values=("a", "b"))])
    return Table.from_numpy(domain, np.column_stack((x, y, g)))


class TestOWFitYByX(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWFitYByX)

    def test_ols_known_line(self):
        x = np.arange(6, dtype=float)
        y = 2 + 3 * x
        model = _ols(x, y, 1)
        np.testing.assert_allclose(model["beta"], [2, 3], atol=1e-10)

    def test_jmp_style_boxed_frame(self):
        plot_item = self.widget.graph.plot_widget.plotItem
        self.assertTrue(plot_item.getAxis("top").isVisible())
        self.assertTrue(plot_item.getAxis("right").isVisible())

    def test_axes_are_draggable(self):
        plot_item = self.widget.graph.plot_widget.plotItem
        for axis in ("left", "bottom", "right", "top"):
            self.assertIsInstance(plot_item.getAxis(axis), DraggableFitAxisItem)

    def test_fit_line_outputs_augmented_and_coefficients(self):
        data = bivariate_table(with_missing=True)
        self.send_signal(self.widget.Inputs.data, data)
        self.widget.attr_x = data.domain["x"]
        self.widget.attr_y = data.domain["y"]
        self.widget.add_fit_line()
        self.widget.commit.now()

        augmented = self.get_output(self.widget.Outputs.augmented_data)
        coefficients = self.get_output(self.widget.Outputs.coefficients)
        self.assertIsNotNone(augmented)
        self.assertIsNotNone(coefficients)
        self.assertGreaterEqual(len(augmented.domain.metas), 2)
        pred_idx = [var.name for var in augmented.domain.metas].index("Line_1_Predicted")
        pred = augmented.metas[:, pred_idx].astype(float)
        self.assertTrue(np.isnan(pred[3]))
        self.assertEqual(len(coefficients), 2)

    def test_menu_backed_fits_do_not_crash(self):
        data = bivariate_table()
        self.send_signal(self.widget.Inputs.data, data)
        self.widget.attr_x = data.domain["x"]
        self.widget.attr_y = data.domain["y"]
        for method in (
                self.widget.add_summary_statistics,
                self.widget.add_fit_mean,
                self.widget.add_fit_polynomial,
                self.widget.add_fit_spline,
                self.widget.add_fit_lowess,
                self.widget.add_fit_each_value,
                self.widget.add_fit_orthogonal,
                self.widget.add_fit_x_to_y,
                self.widget.add_fit_passing_bablok,
                self.widget.add_fit_robust,
                self.widget.add_density_ellipse,
                self.widget.add_nonpar_density,
                self.widget.add_bland_altman):
            method()
            self.assertFalse(self.widget.Error.fit_failed.is_shown())
        self.assertGreaterEqual(len(self.widget._fits), 10)

    def test_group_by_creates_group_coefficients(self):
        data = bivariate_table()
        self.send_signal(self.widget.Inputs.data, data)
        self.widget.attr_x = data.domain["x"]
        self.widget.attr_y = data.domain["y"]
        self.widget.set_group_var(data.domain["g"])
        self.widget.add_fit_line()
        coeffs = self.widget._make_coefficients_table()
        self.assertIsNotNone(coeffs)
        self.assertGreaterEqual(len(coeffs), 4)
        line_colors = {curve[2] for curve in self.widget._fits[-1].curves
                       if len(curve) > 2 and curve[4] is None}
        expected = {QColor(*map(int, data.domain["g"].colors[i])).name()
                    for i in range(2)}
        self.assertEqual(line_colors, expected)

        self.widget.add_density_ellipse(0.90)
        ellipse_colors = {ellipse[2] for ellipse in self.widget._fits[-1].ellipses
                          if len(ellipse) > 2}
        self.assertEqual(ellipse_colors, expected)

    def test_small_data_errors_are_reported(self):
        domain = Domain([ContinuousVariable("x"), ContinuousVariable("y")])
        data = Table.from_numpy(domain, np.array([[1, 1], [2, 2]], dtype=float))
        self.send_signal(self.widget.Inputs.data, data)
        self.widget.attr_x = data.domain["x"]
        self.widget.attr_y = data.domain["y"]
        self.widget.add_nonpar_density()
        self.assertTrue(self.widget.Error.fit_failed.is_shown())


if __name__ == "__main__":
    unittest.main()
