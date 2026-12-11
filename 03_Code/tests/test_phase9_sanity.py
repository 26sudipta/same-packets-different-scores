import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import krippendorff
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase9_sanity as sanity


class SanityDrawTest(unittest.TestCase):
    def test_draw_survives_move_to_supplement_but_rejects_unquoted_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            defs = "".join("\\newcommand{\\" + name + "}{1}\n" for name in sanity.DRAWN)
            main = "\\input{numbers}\n\\begin{document}\n\\end{document}\n"
            for edition in ("springer", "cose"):
                folder = root / "05_Paper" / edition
                folder.mkdir(parents=True)
                (folder / "numbers.tex").write_text(defs)
                (folder / "manuscript.tex").write_text(main)
                (folder / "supplement.tex").write_text(main)
            cose = root / "05_Paper" / "cose"
            (cose / "supplement.tex").write_text(
                main.replace(r"\end{document}", r"\input{body}\end{document}"))
            body = cose / "body.tex"
            body.write_text("\n".join("\\" + name for name in sanity.DRAWN))
            (root / "numbers.csv").write_text("macro,value\n" + "".join(
                f"{name},1\n" for name in [*sanity.DRAWN, "RQother"]))
            with patch.object(sanity, "ROOT", root), patch.object(sanity, "OUT", root):
                self.assertEqual(sanity.redo_draw()[0], 3)
                body.write_text(body.read_text().replace("\\" + sanity.DRAWN[0],
                                                       "% \\" + sanity.DRAWN[0]) + "\n\\RQother")
                with self.assertRaisesRegex(AssertionError, sanity.DRAWN[0]):
                    sanity.redo_draw()


class BootstrapTest(unittest.TestCase):
    def test_exact_package_results_and_checkpoint_resume(self):
        rng = np.random.default_rng(9)
        matrix = rng.integers(0, 4, size=(7, 81)).astype(float)
        matrix[2:, ::3] = np.nan
        matrix[0, 0] = 17  # some draws omit the rare category
        seed = sanity.DRAW_SEED
        rng = np.random.default_rng(seed)
        def reference(m):
            return krippendorff.alpha(reliability_data=m, level_of_measurement="nominal")
        expected = [reference(matrix[:, rng.integers(0, 81, 81)]) for _ in range(1000)]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            point, prefix = sanity.bootstrap_alpha(matrix, 100, seed, 1, cache)
            self.assertEqual(point.hex(), reference(matrix).hex())
            np.testing.assert_array_equal(prefix, expected[:100])
            with patch.object(sanity, "sampled_alpha", wraps=sanity.sampled_alpha) as calculate:
                _, all_values = sanity.bootstrap_alpha(matrix, 1000, seed, 8, cache)
                self.assertEqual(calculate.call_count, 901)  # point estimate plus 900 new draws
            np.testing.assert_array_equal(all_values, expected)
            changed = matrix[:, ::-1]
            sanity.bootstrap_alpha(changed, 1, seed, 8, cache)
            self.assertEqual(len(list(cache.glob("*.json"))), 2)

    def test_sum_order_across_sparse_blocks(self):
        rng = np.random.default_rng(11)
        patterns = rng.integers(0, 5, (7, 60)).astype(float)
        patterns[3:, ::2] = np.nan
        matrix = patterns[:, rng.integers(0, 60, 70017)]
        unit, profiles = sanity.nominal_profiles(matrix)
        expected = krippendorff.alpha(reliability_data=matrix, level_of_measurement="nominal")
        self.assertEqual(sanity.sampled_alpha(unit, profiles).hex(), expected.hex())
