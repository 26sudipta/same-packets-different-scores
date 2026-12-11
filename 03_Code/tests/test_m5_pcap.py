import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m5_pcap  # noqa: E402


class TestM5Pcap(unittest.TestCase):
    def test_gap_split_key_string_and_interval_match(self):
        m5_pcap.selftest()


if __name__ == "__main__":
    unittest.main()
