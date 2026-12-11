import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import feedback_alignment_audit as A  # noqa: E402


def first_review(n_per_group=6):
    rows = []
    for tier in ("B", "none"):
        for bench in ("CICIDS2017", "UNSW-NB15"):
            for i in range(n_per_group):
                rows.append({"case_id": f"{bench[:3]}-{tier}-{i}", "bench": bench, "day": "d",
                             "review_tier": tier, "h_overall": "correct"})
    rows[0]["h_overall"] = "direction error"
    return pd.DataFrame(rows)


class TestSecondReview(unittest.TestCase):
    def test_pick_is_blind_balanced_and_keeps_first_review_errors(self):
        with tempfile.TemporaryDirectory() as d:
            out, first = Path(d), first_review()
            first.to_csv(out / "first.csv", index=False)
            A.pick_second(out, out / "first.csv", seed=1)
            s = pd.read_csv(out / "second_review_sheet.csv", dtype=str, keep_default_na=False)
            self.assertEqual(len(s), 20)
            self.assertIn(first.loc[0, "case_id"], set(s["case_id"]))
            self.assertNotIn("h_overall", s.columns)
            tiers = first.set_index("case_id").loc[s["case_id"], ["review_tier", "bench"]].value_counts()
            self.assertTrue((tiers == 5).all())

    def test_fresh_pick_leaves_out_every_case_already_seen(self):
        with tempfile.TemporaryDirectory() as d:
            out, first = Path(d), first_review(12)
            first.to_csv(out / "first.csv", index=False)
            A.pick_second(out, out / "first.csv", seed=1)
            A.pick_second(out, out / "first.csv", seed=1, exclude=out / "second_review_sheet.csv",
                          name="fresh.csv")
            seen = set(pd.read_csv(out / "second_review_sheet.csv")["case_id"])
            fresh = pd.read_csv(out / "fresh.csv", dtype=str, keep_default_na=False)
            self.assertEqual(len(fresh), 20)
            self.assertFalse(seen & set(fresh["case_id"]))

    def test_agreement_ignores_case_and_blank_rows(self):
        with tempfile.TemporaryDirectory() as d:
            path, first = Path(d) / "second.csv", first_review()
            pd.DataFrame({"case_id": first["case_id"][:3],
                          "overall": ["Direction error ", "correct", ""]}).to_csv(path, index=False)
            self.assertEqual(A.second_agreement(path, first), (2, 2))
            self.assertEqual(A.second_agreement(Path(d) / "missing.csv", first), (0, 0))


if __name__ == "__main__":
    unittest.main()
