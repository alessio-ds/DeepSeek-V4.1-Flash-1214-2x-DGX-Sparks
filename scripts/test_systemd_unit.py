#!/usr/bin/env python3
"""Verify the optional unit; opt in to transient stub-only user-manager tests."""
import configparser
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
UNIT = ROOT / "systemd/dsv41-tensorfold.service"


class UnitSyntaxTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("systemd-analyze"), "systemd-analyze is not installed")
    def test_systemd_accepts_template(self):
        # Verification is offline; provide a private runtime path even on headless CI.
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, XDG_RUNTIME_DIR=folder)
            env.pop("DBUS_SESSION_BUS_ADDRESS", None)
            result = subprocess.run(["systemd-analyze", "--user", "verify", str(UNIT)],
                                    env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)


class SuperviseAdoptWaitTest(unittest.TestCase):
    def test_adopted_container_survives_transient_docker_wait_error(self):
        with tempfile.TemporaryDirectory(prefix="tf-supervise-") as folder:
            root = Path(folder)
            (root / "scripts").mkdir()
            (root / "systemd").mkdir()
            for rel in ("scripts/config.sh", "scripts/nodes.sh", "scripts/memavail.sh", "systemd/supervise.sh"):
                shutil.copy2(ROOT / rel, root / rel)
            (root / "scripts" / "local.sh").write_text("WORKER=user@192.0.2.2\nCONTAINER_NAME=tf-test-adopt\n")
            bin_dir = root / "bin"
            bin_dir.mkdir()
            state = root / "wait-calls"
            # First `docker wait` fails transiently while container is still running; second returns 137.
            (bin_dir / "docker").write_text(
                "#!/usr/bin/env bash\n"
                "case \"$1\" in\n"
                "  info) exit 0 ;;\n"
                "  inspect)\n"
                "    if [[ \"$*\" == *ExitCode* ]]; then\n"
                "      echo 'true 0'\n"
                "    else\n"
                "      echo 'true'\n"
                "    fi\n"
                "    exit 0 ;;\n"
                "  wait)\n"
                f"    n=$(cat '{state}' 2>/dev/null || echo 0)\n"
                "    n=$((n + 1))\n"
                f"    echo \"$n\" > '{state}'\n"
                "    if (( n == 1 )); then exit 1; fi\n"
                "    echo 137; exit 0 ;;\n"
                "esac\n"
                "exit 0\n"
            )
            (bin_dir / "docker").chmod(0o755)
            # Replace sleep with instant no-op so retry completes immediately.
            (bin_dir / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (bin_dir / "sleep").chmod(0o755)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=folder)
            r = subprocess.run(["bash", str(root / "systemd" / "supervise.sh")],
                               cwd=root, env=env, capture_output=True, text=True, timeout=10)
            calls = state.read_text().strip() if state.exists() else ""
        self.assertEqual(r.returncode, 137, r.stdout + r.stderr)
        self.assertEqual(calls, "2")
        self.assertIn("retrying", r.stderr)

    def test_adopted_container_sigterm_exits_promptly_without_orphan_pipes(self):
        import signal

        with tempfile.TemporaryDirectory(prefix="tf-supervise-term-") as folder:
            root = Path(folder)
            (root / "scripts").mkdir()
            (root / "systemd").mkdir()
            for rel in ("scripts/config.sh", "scripts/nodes.sh", "scripts/memavail.sh", "systemd/supervise.sh"):
                shutil.copy2(ROOT / rel, root / rel)
            (root / "scripts" / "local.sh").write_text("WORKER=user@192.0.2.2\nCONTAINER_NAME=tf-test-adopt\n")
            bin_dir = root / "bin"
            bin_dir.mkdir()
            waiting = root / "waiting"
            (bin_dir / "docker").write_text(
                "#!/usr/bin/env bash\n"
                "case \"$1\" in\n"
                "  info) exit 0 ;;\n"
                "  inspect) echo 'true'; exit 0 ;;\n"
                f"  wait) touch '{waiting}'; exec sleep 30 ;;\n"
                "esac\n"
                "exit 0\n"
            )
            (bin_dir / "docker").chmod(0o755)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=folder)
            with subprocess.Popen(["bash", str(root / "systemd" / "supervise.sh")],
                                  cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not waiting.exists():
                    time.sleep(0.05)
                self.assertTrue(waiting.exists(), "supervise.sh never entered docker wait")
                p.send_signal(signal.SIGTERM)
                out, err = p.communicate(timeout=5)
                self.assertEqual(p.returncode, 130, out + err)


@unittest.skipUnless(os.environ.get("RUN_SYSTEMD_LIFECYCLE_TESTS") == "1",
                     "opt in to temporary user-manager lifecycle tests")
class UnitLifecycleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("systemd-run") or not shutil.which("systemctl"):
            raise unittest.SkipTest("systemd user-manager tools are not installed")
        check = subprocess.run(["systemctl", "--user", "show-environment"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        if check.returncode:
            raise unittest.SkipTest("no reachable systemd user manager")

    def exercise(self, status):
        with tempfile.TemporaryDirectory(prefix="tf systemd test ") as folder:
            root = Path(folder)
            (root / "start.sh").write_text(
                '#!/usr/bin/env bash\nset -eu\n'
                'printf "%s %s\\n" "$FOREGROUND" "$PREPARE" >> starts\n'
                'if [[ "$TF_TEST_STATUS" == hold ]]; then exec sleep 30; fi\n'
                'exit "$TF_TEST_STATUS"\n')
            (root / "stop.sh").write_text('#!/usr/bin/env bash\nprintf "stop\\n" >> stops\n')
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read(UNIT)
            service = cfg["Service"]
            # Only ever execute our relative stub scripts, even if the real unit changes.
            start = shlex.split(service["ExecStart"])
            stop = shlex.split(service["ExecStop"])
            self.assertEqual(start, ["/usr/bin/bash", "./start.sh"])
            self.assertEqual(stop, ["/usr/bin/bash", "./stop.sh"])
            name = "tf-unit-test-" + uuid.uuid4().hex + ".service"
            command = ["systemd-run", "--user", "--quiet", "--collect", "--unit=" + name]
            properties = {
                "Type": service["Type"], "Restart": service["Restart"],
                "StartLimitBurst": cfg["Unit"]["StartLimitBurst"],
                "WorkingDirectory": folder, "ExecStop": service["ExecStop"],
                # Exercise the real policy with short test-only timers.
                "RestartSec": "100ms", "StartLimitIntervalSec": "10s", "TimeoutStopSec": "3s",
            }
            command += ["--property=" + key + "=" + value for key, value in properties.items()]
            command += ["--setenv=" + value for value in shlex.split(service["Environment"])]
            command += ["--setenv=TF_TEST_STATUS=" + str(status)] + start

            def state():
                result = subprocess.run(["systemctl", "--user", "show", name,
                                         "-p", "ActiveState", "-p", "LoadState"],
                                        capture_output=True, text=True, timeout=5)
                return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

            def starts():
                return (root / "starts").read_text().splitlines() if (root / "starts").exists() else []

            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                until = time.monotonic() + 10
                while time.monotonic() < until:
                    current = state()
                    if status == "hold" and starts() and current.get("ActiveState") == "active":
                        break
                    if status != "hold" and starts() and current.get("ActiveState") in ("failed", "inactive"):
                        break
                    time.sleep(0.05)
                else:
                    self.fail("transient unit did not reach the expected final state")
                if status == "hold":
                    subprocess.run(["systemctl", "--user", "stop", name], check=True,
                                   capture_output=True, timeout=10)
                    time.sleep(0.3)  # longer than the test-only restart delay
                    self.assertEqual(starts(), ["1 0"])
                    self.assertTrue((root / "stops").exists(), "ExecStop did not run")
                    self.assertEqual(state().get("ActiveState"), "inactive")
                else:
                    expected = 1 if status == 0 else 3
                    self.assertEqual(starts(), ["1 0"] * expected)
            finally:
                subprocess.run(["systemctl", "--user", "stop", name],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
                subprocess.run(["systemctl", "--user", "reset-failed", name],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)

    def test_failure_exits_stop_at_start_limit(self):
        for status in (1, 137):
            with self.subTest(status=status):
                self.exercise(status)

    def test_success_does_not_restart(self):
        self.exercise(0)

    def test_explicit_stop_does_not_restart(self):
        self.exercise("hold")


if __name__ == "__main__":
    unittest.main()
