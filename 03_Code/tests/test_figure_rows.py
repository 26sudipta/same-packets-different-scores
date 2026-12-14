"""Data shaping of the figures that replaced tables (JNSM pass, 11 December 2026)."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_figures as MF  # noqa: E402


def sensitivity_row(variant, bench, k1="not supported (undecided)", k1_changed=False,
                    h2_flow="holds", h2_conv="holds", k3_changed=False, k4=0, k5=0, of=12):
    return {"variant": variant, "benchmark": bench, "H4_diff": -0.05, "H4_lo": -0.1, "H4_hi": 0.01,
            "K1_H4": k1, "K1_changed": k1_changed, "K2_H2_flow": h2_flow, "K2_changed": False,
            "K3_H2_conversation": h2_conv, "K3_changed": k3_changed, "K4_changed": k4, "K4_of": of,
            "K5_changed": k5, "K5_of": of}


class TestRq4SettingsRows(unittest.TestCase):
    def test_orders_settings_and_marks_changes(self):
        st = pd.DataFrame([
            sensitivity_row("rule_bytes", "CICIDS2017", h2_conv="does not hold", k3_changed=True, k4=4),
            sensitivity_row("fold_scoring", "CICIDS2017", k1="reversed", k1_changed=True),
            sensitivity_row("baseline", "CICIDS2017"),
            sensitivity_row("episode", "UNSW-NB15", h2_flow="not estimable", of=10),
        ])
        rows = MF.rq4_settings_rows(st)
        self.assertEqual([r["label"] for r in rows if r["header"]], ["CICIDS2017", "UNSW-NB15"])
        cic = rows[1:4]
        self.assertEqual([r["label"] for r in cic],
                         [MF.N.VARIANT_NAME[v] for v in ("baseline", "rule_bytes", "fold_scoring")])
        self.assertEqual(cic[0]["cells"], [("undecided", False), ("yes", False), ("yes", False),
                                           ("0/12", False), ("0/12", False)])
        self.assertEqual(cic[1]["cells"][2], ("no", True))
        self.assertEqual(cic[1]["cells"][3], ("4/12", True))
        self.assertEqual(cic[2]["cells"][0], ("reversed", True))
        self.assertEqual(rows[5]["cells"][1], ("n/e", False))

    def test_unnamed_setting_stops(self):
        with self.assertRaises(AssertionError):
            MF.rq4_settings_rows(pd.DataFrame([sensitivity_row("T7", "CICIDS2017")]))


class TestFpcRows(unittest.TestCase):
    def fpc_frame(self, conv_lycos=5):
        rows = []
        for c, base in (("benign", 1.5), ("web_xss", 2.0), ("bot", 1.0), ("heartbleed", 11.0),
                        ("MACRO_ATTACK", 4.0)):
            for k, arm in enumerate(MF.F1.CIC_ARMS):
                conv = conv_lycos if (arm == "lycos" and c == "bot") else 5
                rows.append({"variant": "all", "day": "ALL", "population": "common",
                             "benchmark": "CICIDS2017", "class": c, "arm": arm,
                             "fpc": base + k / 100, "conversations": conv})
        return pd.DataFrame(rows)

    def test_rows_order_and_macro_without_heartbleed(self):
        labels, z = MF.fpc_rows(self.fpc_frame())
        self.assertEqual(labels[:4], ["Benign (5)", "Bot (5)", "Heartbleed (5)", "Web XSS (5)"])
        self.assertEqual(labels[4], "")
        self.assertTrue(all(pd.isna(z[4])))
        self.assertAlmostEqual(z[5][0], 4.0)             # macro row read from the file
        self.assertAlmostEqual(z[6][0], (1.0 + 2.0) / 2)  # without Heartbleed: bot and web_xss

    def test_unequal_common_population_stops(self):
        with self.assertRaises(AssertionError):
            MF.fpc_rows(self.fpc_frame(conv_lycos=6))


class TestRq1RatioRows(unittest.TestCase):
    ARMS = ["a", "b", "c"]
    BLOCKS = (("B", ARMS, "all", "Bench"),)

    def tables(self, drop_pair=False):
        pairs = [("a", "b", 0.99, 0.6), ("a", "c", 0.97, 0.4), ("b", "c", 0.98, 0.9)]
        if drop_pair:
            pairs = pairs[:2]
        m = pd.DataFrame([{"variant": "all", "benchmark": "B", "day": "ALL", "class": cls,
                           "arm_a": x, "arm_b": y, "conv_jaccard": cj, "flow_jaccard": fj}
                          for cls, _ in MF.RQ1_CLASSES for x, y, cj, fj in pairs])
        f = pd.DataFrame([{"variant": "all", "benchmark": "B", "day": "ALL", "class": cls,
                           "population": pop, "arm": arm, "flows": fl, "conversations": cv}
                          for cls, _ in MF.RQ1_CLASSES
                          for pop, scale in (("own", 1), ("common", 7))
                          for arm, fl, cv in (("a", 100 * scale, 50), ("b", 300, 51 * scale),
                                              ("c", 150, 50))])
        return m, f

    def test_ratios_from_own_population_and_jaccard_ranges(self):
        with patch.object(MF, "RQ1_BLOCKS", self.BLOCKS):
            rows = MF.rq1_ratio_rows(*self.tables())
        self.assertEqual([r["label"] for r in rows],
                         ["Bench"] + [lab for _, lab in MF.RQ1_CLASSES])
        r = rows[1]
        self.assertAlmostEqual(r["flow_ratio"], 3.0)      # 300 / 100, the common rows ignored
        self.assertAlmostEqual(r["conv_ratio"], 51 / 50)
        self.assertEqual(r["conv_j"], (0.97, 0.99))
        self.assertEqual(r["flow_j"], (0.4, 0.9))

    def test_missing_arm_pair_stops(self):
        with patch.object(MF, "RQ1_BLOCKS", self.BLOCKS), self.assertRaises(AssertionError):
            MF.rq1_ratio_rows(*self.tables(drop_pair=True))


if __name__ == "__main__":
    unittest.main()
