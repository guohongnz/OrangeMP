import unittest

import numpy as np

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.visualize.owfitybyxoneway import (
    OWFitYByXOneway, _anova, _games_howell, _group_values,
    _robust_group_estimates
)


def oneway_table(two_groups=False, with_missing=False):
    y = np.array([1, 2, 3, 2, 3, 4, 8, 9, 10, 9, 10, 11], dtype=float)
    x = np.array([0] * 4 + [1] * 4 + [2] * 4, dtype=float)
    if two_groups:
        y = y[:8]
        x = x[:8]
    if with_missing:
        y[1] = np.nan
    domain = Domain(
        [ContinuousVariable("y"),
         DiscreteVariable("group", values=("a", "b", "c"))])
    return Table.from_numpy(domain, np.column_stack((y, x)))


class TestOWFitYByXOneway(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWFitYByXOneway)

    def test_anova_known_groups(self):
        data = oneway_table()
        groups = _group_values(data, data.domain["y"], data.domain["group"])
        anova = _anova(groups)
        self.assertEqual(anova["k"], 3)
        self.assertGreater(anova["f"], 1)

    def test_outputs_for_multigroup_data(self):
        data = oneway_table()
        self.send_signal(self.widget.Inputs.data, data)

        self.assertIsNotNone(self.get_output(self.widget.Outputs.summary))
        self.assertIsNotNone(self.get_output(self.widget.Outputs.pairwise))
        self.assertIsNotNone(self.get_output(self.widget.Outputs.anova))
        self.assertIsNotNone(self.get_output(self.widget.Outputs.tests))
        self.assertIsNotNone(self.get_output(self.widget.Outputs.robust))
        self.assertIn("Means/ANOVA", self.widget.report_text.toPlainText())

    def test_two_group_nonparametric_and_games_howell(self):
        data = oneway_table(two_groups=True)
        self.send_signal(self.widget.Inputs.data, data)
        tests = self.get_output(self.widget.Outputs.tests)
        pairwise = self.get_output(self.widget.Outputs.pairwise)
        self.assertIsNotNone(tests)
        self.assertIsNotNone(pairwise)
        self.assertIn("Wilcoxon", "\n".join(tests.metas[:, 0].astype(str)))
        groups = _group_values(data, data.domain["y"], data.domain["group"])
        self.assertEqual(len(_games_howell(groups)), 1)

    def test_missing_values_are_ignored(self):
        data = oneway_table(with_missing=True)
        groups = _group_values(data, data.domain["y"], data.domain["group"])
        self.assertEqual(sum(len(vals) for _, vals in groups), len(data) - 1)
        self.send_signal(self.widget.Inputs.data, data)
        self.assertFalse(self.widget.Error.not_enough.is_shown())

    def test_robust_estimates(self):
        data = oneway_table()
        groups = _group_values(data, data.domain["y"], data.domain["group"])
        rows = _robust_group_estimates(groups)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(np.isfinite(row[2]) for row in rows))


if __name__ == "__main__":
    unittest.main()
