"""
Unit tests for flowalign.py, the command line tool: the synthetic fixture, and the checksum check
of a dataset folder (verify --data).

Run from the workspace root:
    .venv/bin/python -m unittest discover -s 03_Code/tests -v
"""
import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import flowalign as FA  # noqa: E402


def quiet(fn, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


class TestFlowalign(unittest.TestCase):
    def test_selftest_passes_on_the_fixture(self):
        self.assertEqual(quiet(FA.main, ["selftest"]), 0)

    def test_verify_data_reports_ok_missing_and_mismatch_and_skips_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            (data / "rel").mkdir(parents=True)
            (data / "rel" / "good.csv").write_text("a,b\n1,2\n")
            (data / "rel" / "bad.csv").write_text("changed\n")
            sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
            hashes = Path(tmp) / "input_hashes.csv"
            hashes.write_text("path,bytes,sha256,link_to\n"
                              f"rel/good.csv,8,{sha('a,b\n1,2\n')},\n"
                              f"rel/bad.csv,9,{sha('original\n')},\n"
                              f"rel/gone.csv,1,{sha('x')},\n"
                              f"repo/.git/HEAD,1,{sha('y')},\n"   # skipped: clone metadata
                              "rel/link.csv,0,,target.csv\n")      # skipped: symlink, no hash
            self.assertEqual(quiet(FA.check_data, data, hashes), 2)
            (data / "rel" / "bad.csv").write_text("original\n")
            (data / "rel" / "gone.csv").write_text("x")
            self.assertEqual(quiet(FA.check_data, data, hashes), 0)

    def test_verify_data_refuses_paths_that_leave_the_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            hashes = Path(tmp) / "input_hashes.csv"
            hashes.write_text("path,bytes,sha256,link_to\n../x.csv,1," + "0" * 64 + ",\n")
            with self.assertRaises(FA.Usage):
                quiet(FA.check_data, tmp, hashes)


if __name__ == "__main__":
    unittest.main()
