"""MaAI プロットは、表示するグラフが 9 個までは 1 列、10 個以上で 2 列（Qt と Web で同じ）。"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication
except ImportError:  # pragma: no cover
    QApplication = None

_REPO = Path(__file__).resolve().parents[1]


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class PlotColumnsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_up_to_nine_graphs_stay_in_one_column(self) -> None:
        from maai_sds.maai.plot_window import MAAI_PLOT_VISIBILITY_SPECS, MaaiPlotWindow

        win = MaaiPlotWindow(frame_rate=12.5, sample_rate=16000)
        win.init_full_layout()
        ids = [panel_id for panel_id, _label in MAAI_PLOT_VISIBILITY_SPECS]
        win.configure_maai_plot_panel_visibility({i: False for i in ids})
        seen: dict[int, int] = {}
        for i in ids:
            win.configure_maai_plot_panel_visibility({i: True})
            lay = win.graph.ci.layout
            n = lay.count()
            seen[n] = lay.columnCount()
        self.assertIn(9, seen, seen)
        self.assertIn(10, seen, seen)
        for n, cols in seen.items():
            self.assertEqual(cols, 1 if n <= 9 else 2, f"{n} 個のとき {cols} 列")
        win.close()

    def test_window_is_tall_with_one_column_and_wide_with_two(self) -> None:
        from maai_sds.maai.plot_window import MAAI_PLOT_VISIBILITY_SPECS, MaaiPlotWindow

        win = MaaiPlotWindow(frame_rate=12.5, sample_rate=16000)
        win.init_full_layout()
        ids = [panel_id for panel_id, _label in MAAI_PLOT_VISIBILITY_SPECS]
        win.configure_maai_plot_panel_visibility({i: False for i in ids})
        win.configure_maai_plot_panel_visibility({ids[0]: True})
        self.assertEqual(win.graph.ci.layout.columnCount(), 1)
        self.assertGreater(win.height(), win.width(), "1 列は縦長")
        # 1 列のまま手で横長にしても、列の数が変わらない間はそのまま
        win.resize(900, 600)
        win.configure_maai_plot_panel_visibility({ids[1]: True})
        self.assertEqual((win.width(), win.height()), (900, 600))
        win.configure_maai_plot_panel_visibility({i: True for i in ids})
        self.assertEqual(win.graph.ci.layout.columnCount(), 2)
        self.assertGreater(win.width(), win.height(), "2 列は横長")
        win.configure_maai_plot_panel_visibility({i: False for i in ids[1:]})
        self.assertGreater(win.height(), win.width(), "1 列に戻ったら縦長")
        win.close()

    def test_user_p_bins_panel_plots_the_users_values(self) -> None:
        """ユーザーのp_bins の欄は [ユーザー, システム] の先頭（ユーザー）を描く。しきい値の線も動く。"""
        from maai_sds.maai.plot_window import MaaiPlotWindow, maai_plot_default_visible

        self.assertFalse(maai_plot_default_visible("p_bins_user"))
        win = MaaiPlotWindow(frame_rate=12.5, sample_rate=16000)
        win.init_full_layout()
        win.configure_maai_plot_panel_visibility({"p_bins_user": True})
        for i in range(5):
            win.ingest_result({"source_ts_end": 100.0 + 0.08 * i, "p_now": [0.4, 0.6],
                               "p_bins_now": [0.9, 0.2], "p_bins_future": [0.7, 0.1]})
        win.flush_maai_draw(now_ts=100.4)
        _x, y_future = win.curves["p_bins_user"]["future"].getData()
        _x, y_now = win.curves["p_bins_user"]["now"].getData()
        self.assertAlmostEqual(float(y_future[-1]), 0.7)
        self.assertAlmostEqual(float(y_now[-1]), 0.9)
        win.set_thresholds(interrupt_vad_threshold=0.7, interrupt_p_now_threshold=0.45,
                           turn_p_now_threshold=0.55, interrupt_p_bins_threshold=0.35)
        self.assertAlmostEqual(win._threshold_lines["interrupt_p_bins"].value(), 0.35)
        win.close()

    def test_web_uses_the_same_threshold(self) -> None:
        js = (_REPO / "web/app/plot.js").read_text(encoding="utf-8")
        self.assertRegex(js, r"const twoColumns = visibleCount > 9;")
        py = (_REPO / "src/maai_sds/maai/plot_window.py").read_text(encoding="utf-8")
        self.assertTrue(re.search(r"use_two_cols = n_visible > 9", py))


if __name__ == "__main__":
    unittest.main()
