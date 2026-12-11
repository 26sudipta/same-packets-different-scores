import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "freeze_progress.sh"


class FreezeProgressTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.freeze = self.root / "04_Results/freeze"
        (self.freeze / "logs").mkdir(parents=True)
        (self.freeze / "steps").mkdir()
        (self.root / "03_Code").mkdir()
        runner = self.root / "03_Code/run_all.sh"
        runner.write_text('sleep 120 &\necho "$!"\nread -r unused\n')
        self.proc = subprocess.Popen(
            ["bash", "03_Code/run_all.sh"], cwd=self.root, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, start_new_session=True,
        )
        self.addCleanup(self.stop_runner)
        self.child = int(self.proc.stdout.readline())
        # The fixture models a host whose process table is visible to the display.
        probe = self.root / "systemd-detect-virt"
        probe.write_text("#!/bin/sh\nexit 1\n")
        probe.chmod(0o755)
        self.env = {**os.environ, "PATH": str(self.root) + os.pathsep + os.environ["PATH"]}

    def stop_runner(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=5)
        self.proc.stdin.close()
        self.proc.stdout.close()

    def display(self, *events):
        stamp = "2026-12-10 11:00:00 "
        lines = ["run_all.sh at commit test", *events]
        (self.freeze / "run.log").write_text("".join(stamp + s + "\n" for s in lines))
        return subprocess.check_output(
            ["bash", str(SCRIPT), str(self.root)], text=True, env=self.env,
        )

    def test_active_paused_and_missing_worker(self):
        cell = "04_Results/revision/w3/shortcut/cells/bench/arm/one.csv"
        (self.freeze / "cleared.txt").write_text(cell + "\n" + cell.replace("one", "two") + "\n")
        (self.root / cell).parent.mkdir(parents=True)
        (self.root / cell).touch()
        step = "start w3_shortcut"
        report = self.display("FAILED prior", "run_all.sh at commit resumed", step)
        self.assertIn("Status: RUNNING\n", report)
        self.assertIn("1 of 2 model cells written", report)
        self.assertNotIn("FAILED prior", report)
        os.kill(self.child, signal.SIGSTOP)
        self.assertIn("Status: WORKER PAUSED", self.display(step))
        os.kill(self.child, signal.SIGKILL)
        self.assertIn("Status: NO LIVE WORKER", self.display(step))

    def test_kill_wait_failure_and_resume(self):
        start = "start ref_checks"
        kill = "KILLED ref_checks (signal 15, try 1 of 10)"
        wait = "waiting for 9000 MB of free memory (now 2100 MB)"
        report = self.display(start, kill, wait)
        self.assertIn("Status: WAITING FOR RAM", report)
        self.assertIn(wait, report)
        self.assertNotIn("Historical estimate:", report)
        self.assertIn("Last worker interruption", self.display(start, kill, wait, start))
        (self.freeze / "logs/ref_checks.log").write_text("test failure message\n")
        report = self.display(start, "FAILED ref_checks")
        self.assertIn("Status: FAILED", report)
        self.assertIn("test failure message", report)

    def test_fit_estimate_needs_observations_from_this_attempt(self):
        names = [f"04_Results/revision/w3/harm/cells/bench/arm/{i}.csv" for i in range(4)]
        (self.freeze / "cleared.txt").write_text("\n".join(names) + "\n")
        (self.root / names[0]).parent.mkdir(parents=True)
        for name in names[:3]:
            (self.root / name).touch()
        log = self.freeze / "logs/w3_harm.log"
        log.write_text("bench arm rf_grouped_s1: train 10 test 5\n")
        self.assertNotIn("pace of this attempt", self.display("start w3_harm"))
        with log.open("a") as f:
            f.write("bench arm rf_grouped_s2: train 10 test 5\n")
        report = self.display("start w3_harm")
        self.assertIn("3 of 4 model cells written", report)
        self.assertIn("pace of this attempt", report)

    def test_stopped_clone_and_finished_run(self):
        # A live runner in a different clone must not count for this one.
        other = self.root / "other"
        (other / "03_Code").mkdir(parents=True)
        (other / "03_Code/run_all.sh").touch()
        self.root = other
        self.freeze = other / "04_Results/freeze"
        self.freeze.mkdir(parents=True)
        report = self.display("start ref_checks")
        self.assertIn("Status: STOPPED", report)
        self.assertNotIn("Historical estimate:", report)
        (self.freeze / "start_time").write_text("100")
        (self.freeze / "end_time").write_text("220")
        self.assertIn("Status: FINISHED", self.display("ALL DONE"))
