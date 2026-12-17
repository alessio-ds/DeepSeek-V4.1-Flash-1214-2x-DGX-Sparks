"""Regression tests for stop.sh, ./start.sh with the prepared marker, and the prepared marker itself (scripts/config.sh).

Stop.sh and marker cases written for the 4-Spark recipe by SvangenStudios (MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold,
pull requests #4 and #5), adapted to this recipe's two ranks.

Offline: no Spark, GPU, Docker or network. Each test copies the scripts into a temporary folder and puts fake `ssh`, `scp`,
`docker`, `curl` and `getent` first on PATH. The fake ssh runs a worker's command locally with that worker's own HOME
and container list (under the test's folder); the fake docker keeps each Spark's containers as lines in a file.
Run: python3 -IB scripts/test_scripts.py       SCRIPTS_DIR=<a repository copy> tests the scripts there instead.
The scripts need bash 4 or later: BASH4=<path> picks one, else the first bash on PATH (or Homebrew's) that is.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("SCRIPTS_DIR") or Path(__file__).resolve().parent.parent)
COPY = ["stop.sh", "start.sh", "scripts", "zig"]


def find_bash():
    for cand in [os.environ.get("BASH4"), shutil.which("bash"), "/opt/homebrew/bin/bash", "/usr/local/bin/bash"]:
        if not cand or not os.path.exists(cand):
            continue
        out = subprocess.run([cand, "-c", "echo ${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"], capture_output=True, text=True).stdout.strip().split()
        if len(out) == 2 and out[0].isdigit() and out[1].isdigit() and (int(out[0]), int(out[1])) >= (4, 3):
            return cand
    return None


BASH = find_bash()

FAKE_SSH = r"""#!BASH
# fake ssh: ssh [-o opt]... host command...; a host listed in $SIM/unreachable cannot be reached, one in $SIM/flaky
# answers `true` (the reachability probe) and drops every other command
while [[ "$1" == -o ]]; do shift 2; done
host=$1; shift
echo "$host $*" >> "$SIM/ssh.log"
grep -qxF "$host" "$SIM/unreachable" 2>/dev/null && { echo "ssh: connect to host $host: No route to host" >&2; exit 255; }
grep -qxF "$host" "$SIM/flaky" 2>/dev/null && [[ "$*" != true && "$*" != "bash -c true" ]] && { echo "Connection to $host closed by remote host." >&2; exit 255; }
mkdir -p "$SIM/home/$host"
SIM_HOST=$host HOME="$SIM/home/$host" exec BASH -c "$*"
"""

FAKE_SCP = r"""#!BASH
# Copy launcher files into the same per-worker home that fake ssh uses.
set -eu
[[ "$1" != -q ]] || shift
[[ $# == 2 && "$2" == "w1:.local/state/dsv41-tensorfold/"* ]]
cp "$1" "$SIM/home/w1/${2#w1:}"
"""

FAKE_DOCKER = r"""#!BASH
# fake docker: each Spark's containers are lines in $SIM/hosts/<host>/containers; a container named in
# $SIM/hosts/<host>/stuck cannot be stopped or removed; with $SIM/hosts/<host>/ps_fails `docker ps` fails; with
# $SIM/image the image exists (its identity: "image-ident"); `run -d --name N` adds N
h=${SIM_HOST:-head}; d="$SIM/hosts/$h"; mkdir -p "$d"; touch "$d/containers"
echo "$h docker $*" >> "$SIM/docker.log"
has() { grep -qxF "$1" "$d/containers"; }
stuck() { grep -qxF "$1" "$d/stuck" 2>/dev/null; }
last=${!#}
case "$1" in
  ps) [[ ! -e "$d/ps_fails" ]] || { echo "Cannot connect to the Docker daemon" >&2; exit 1; }; cat "$d/containers" ;;
  inspect) has "$last" || { echo "Error: No such object: $last" >&2; exit 1; }
           [[ "$*" != *State.Running* ]] || echo true ;;
  stop) stuck "$last" && { echo "Error response from daemon: cannot stop container: $last" >&2; exit 1; }; true ;;
  rm) stuck "$last" && { echo "Error response from daemon: cannot remove container: $last" >&2; exit 1; }
      grep -vxF "$last" "$d/containers" > "$d/c.$$.new" || true; mv "$d/c.$$.new" "$d/containers" ;;
  logs) echo "a log line" ;;
  image) [[ -e "$SIM/image" ]] || exit 1; echo image-ident ;;
  run) n=""; prev=""; for a in "$@"; do [[ "$prev" != --name ]] || n=$a; prev=$a; done; echo "$n" >> "$d/containers"; echo container-id ;;
  *) exit 0 ;;
esac
"""

FAKE_CURL = """#!/bin/sh
echo '{"requests_running": 0}'
"""

FAKE_GETENT = """#!/bin/sh
exit 2
"""

# macOS's paste reads stdin only when told "-" (GNU paste, on a Spark, by itself): stop.sh's `paste -sd, <<<...`
FAKE_PASTE = """#!/bin/sh
for a in "$@"; do case "$a" in -*) ;; *) exec /usr/bin/paste "$@" ;; esac; done
exec /usr/bin/paste "$@" -
"""

# (not the recipe's own container name: a sandboxed start.sh must never name a real one, whatever it leaves behind)
NAME = "tf-scripts-test-container"
WORKERS = {"WORKER": "w1"}


@unittest.skipIf(BASH is None, "needs bash 4 or later")
class ScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tf-scripts-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        for name in COPY:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, self.repo / name, ignore=shutil.ignore_patterns("local.sh", "__pycache__"))
            else:
                shutil.copy2(src, self.repo / name)
        self.sim = self.tmp / "sim"
        (self.sim / "hosts").mkdir(parents=True)
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        for name, body in [("ssh", FAKE_SSH), ("scp", FAKE_SCP), ("docker", FAKE_DOCKER), ("curl", FAKE_CURL), ("getent", FAKE_GETENT)]:
            p = bin_ / name
            p.write_text(body.replace("BASH", BASH))
            p.chmod(0o755)
        if sys.platform == "darwin":
            (bin_ / "paste").write_text(FAKE_PASTE)
            (bin_ / "paste").chmod(0o755)
        # the scripts' #!/usr/bin/env bash: a bash 4 first on PATH
        (bin_ / "bash").symlink_to(BASH)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.model = self.home / "model"
        self.model.mkdir()
        for name in ("config.json", "model.safetensors.index.json"):
            (self.model / name).write_text("{}")
        self.env = {
            "PATH": f"{bin_}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(self.home),
            "SIM": str(self.sim),
            "LANG": "C",
            "MODEL_DIR": str(self.model),
            "VISION": "0",  # the two rank launches are the subject of these tests
            "IMAGES_MODE": "0",
            "CONTAINER_NAME": NAME,
            "SPARK_ATTIC": "0",    # keep sandboxed tests isolated from host /run/spark-attic
            "MEMGUARD_GIB": "0",   # no background watchdog in a sandbox: start.sh would leave it running when the test ends
            **WORKERS,
        }

    def break_model_hash(self):
        # Fail reading the index but let the digest of stdin run. A truncated pipeline is not a valid fingerprint.
        real = shutil.which("sha256sum")
        self.assertIsNotNone(real)
        fake = self.tmp / "bin" / "sha256sum"
        fake.write_text('#!/bin/sh\ncase "$*" in *model.safetensors.index.json*) exit 1;; esac\n'
                        f'exec "{real}" "$@"\n')
        fake.chmod(0o755)

    def containers(self, host, *names):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "containers").write_text("".join(n + "\n" for n in names))

    def left(self, host):
        f = self.sim / "hosts" / host / "containers"
        return f.read_text().split() if f.exists() else []

    def stuck(self, host):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "stuck").write_text(NAME + "\n")

    def unreachable(self, *hosts):
        (self.sim / "unreachable").write_text("".join(h + "\n" for h in hosts))

    def flaky(self, *hosts):
        (self.sim / "flaky").write_text("".join(h + "\n" for h in hosts))

    def ps_fails(self, host):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "ps_fails").write_text("")

    def run_script(self, args, extra_env=None, timeout=20):
        env = {**self.env, **(extra_env or {})}
        try:
            r = subprocess.run([BASH, *args], cwd=self.repo, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:   # a script that waits for a Spark: its output so far tells where
            out = lambda b: b.decode(errors="replace") if isinstance(b, bytes) else (b or "")
            return 124, f"timed out after {timeout} s\n" + out(e.stdout) + out(e.stderr)
        return r.returncode, r.stdout + r.stderr

    def bash(self, body, extra_env=None):
        """Source config.sh and nodes.sh in the copy, then run body; returns (exit code, output)."""
        script = f"set -euo pipefail\ncd {self.repo}\nsource ./scripts/config.sh\nsource ./scripts/nodes.sh\n{body}\n"
        return self.run_script(["-c", script], extra_env)

    def assertNoTraceback(self, out):
        self.assertNotIn("unbound variable", out)
        self.assertNotIn("syntax error", out)
        self.assertNotIn("command not found", out)


class StopSh(ScriptTest):
    def all_up(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)

    def test_every_rank_stopped_exits_zero(self):
        self.all_up()
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 0, out)
        self.assertIn("its GPU memory is free again", out)
        for h in ["head", "w1"]:
            self.assertEqual(self.left(h), [], h)

    def test_nothing_to_stop_exits_zero(self):
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 0, out)
        self.assertIn("nothing to stop", out)

    def test_worker_that_cannot_be_stopped_fails(self):
        self.all_up()
        self.stuck("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("could not stop rank 1", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [], "rank 0 is still stopped")
        self.assertNoTraceback(out)

    def test_unreachable_worker_fails(self):
        self.all_up()
        self.unreachable("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [])
        self.assertNoTraceback(out)

    def test_unreachable_worker_is_not_nothing_to_stop(self):
        self.unreachable("w1")
        self.containers("w1", NAME)
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertNotIn("nothing to stop", out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNoTraceback(out)

    def test_container_list_failing_on_a_worker_fails(self):
        self.all_up()
        self.ps_fails("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [])
        self.assertNoTraceback(out)

    def test_ssh_dropping_after_the_probe_fails(self):
        self.all_up()
        self.flaky("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertNoTraceback(out)

    def test_container_list_failing_here_fails(self):
        self.all_up()
        self.ps_fails("head")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 0 was left alone", out)
        self.assertNotIn("nothing to stop", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("head"), [NAME])
        self.assertEqual(self.left("w1"), [])
        self.assertNoTraceback(out)

    def test_container_list_failing_here_alone_is_not_nothing_to_stop(self):
        self.containers("head", NAME)
        self.ps_fails("head")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertNotIn("nothing to stop", out)
        self.assertEqual(self.left("head"), [NAME])

    def test_dry_run_stops_nothing(self):
        self.all_up()
        code, out = self.run_script(["stop.sh"], {"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertIn("nothing is stopped", out)
        for h in ["head", "w1"]:
            self.assertEqual(self.left(h), [NAME], h)

    def test_dry_run_with_a_spark_it_cannot_list_fails(self):
        for case, setup in [("docker ps fails", lambda: self.ps_fails("w1")), ("unreachable", lambda: self.unreachable("w1"))]:
            with self.subTest(case=case):
                self.setUp()
                self.all_up()
                setup()
                code, out = self.run_script(["stop.sh"], {"DRY_RUN": "1"})
                self.assertEqual(code, 1, out)
                self.assertIn("nothing is stopped", out)
                for h in ["head", "w1"]:
                    self.assertEqual(self.left(h), [NAME], h)


class StartRestart(ScriptTest):
    """./start.sh with only what needs a Spark replaced: the links (detect_links), flock, ss, free, hostname, curl's
    answers (the server ready, the smoke test's reply) and scripts/prepare.sh (it records that it ran)."""
    FAKES = {
        "flock": "#!/bin/sh\nexit 0\n",
        "ss": "#!/bin/sh\nexit 0\n",
        "free": "#!/bin/sh\necho 'Mem: 128 1 1 0 0 120'\n",
        "hostname": "#!/bin/sh\necho 10.0.0.1\n",
        "curl": "#!/bin/sh\ncase \"$*\" in *completions*) echo '{\"choices\": [{\"message\": {\"content\": \"OK\"}}], \"usage\": {\"completion_tokens\": 1}}' ;; "
                "*) echo '{\"requests_running\": 0}' ;; esac\n",
    }

    def setUp(self):
        super().setUp()
        bin_ = self.tmp / "bin"
        for name, body in self.FAKES.items():
            (bin_ / name).write_text(body)
            (bin_ / name).chmod(0o755)
        nodes = self.repo / "scripts" / "nodes.sh"
        nodes.write_text(nodes.read_text() + """
detect_links() {
  MASTER_ADDR=127.0.0.1
  NODE_DEV=(fake fake); NODE_HCAS=(fake fake); NODE_GID=(0 0); LINK_HEAD_ADDR=(127.0.0.1 127.0.0.1)
}
""")
        # the serve-flag check reads the image's capabilities: nothing to read here
        (self.repo / "scripts" / "zig_flags.py").write_text("import sys\nsys.stdin.read()\n")
        (self.repo / "scripts" / "prepare.sh").write_text("#!/usr/bin/env bash\necho prepared >> \"$SIM/events\"\n")
        (self.sim / "image").write_text("")
        self.env["MIN_AVAIL_GIB"] = "0"   # the memory check reads this machine's /proc/meminfo

    def launched(self):
        log = (self.sim / "docker.log").read_text() if (self.sim / "docker.log").exists() else ""
        return [l.split()[0] for l in log.splitlines() if " docker run -d " in l]

    def prepared(self):
        return (self.sim / "events").exists()

    def test_restart_starts_every_rank(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertEqual(code, 0, out)
        self.assertEqual(sorted(self.launched()), ["head", "w1"], out)
        self.assertIn("is now LIVE", out)

    def test_context_and_pool_are_independent(self):
        code, out = self.run_script(["start.sh", "restart"], {
            "PREPARE": "0", "CONTEXT": "400000", "POOL_TOKENS": "1048576", "PARALLEL": "6",
        })
        self.assertEqual(code, 0, out)
        commands = [s for s in (self.sim / "docker.log").read_text().splitlines() if " docker run -d " in s]
        self.assertEqual([s.split()[0] for s in commands], ["w1", "head"])
        for cmd in commands:
            self.assertIn("TF_DSV41_POOL_TOKENS=1048576", cmd.split())
        self.assertIn("--context 400000 --parallel 6", commands[1])

    def test_restart_stops_when_a_rank_cannot_be_stopped(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        self.stuck("w1")
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("could not stop rank 1", out)
        self.assertEqual(self.launched(), [], out)
        self.assertNotIn("is now LIVE", out)

    def test_restart_stops_when_a_worker_cannot_be_checked(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        self.ps_fails("w1")
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertNotEqual(code, 0, out)
        self.assertEqual(self.launched(), [], out)

    def test_failed_model_hash_starts_nothing(self):
        # no marker yet, or an empty one: a failed hash must not read as "Ready" and start the ranks
        self.break_model_hash()
        state = self.home / ".local/state/dsv41-tensorfold"
        for marker in [None, ""]:
            with self.subTest(marker=marker):
                if marker is not None:
                    state.mkdir(parents=True, exist_ok=True)
                    (state / "prepared").write_text(marker)
                code, out = self.run_script(["start.sh"])
                self.assertNotEqual(code, 0, out)
                self.assertNotIn("Ready:", out)
                self.assertIn("cannot compute prepared_state", out)
                self.assertEqual(self.launched(), [], out)
                self.assertFalse(self.prepared(), out)

    def test_old_marker_runs_prepare_once(self):
        state = self.home / ".local/state/dsv41-tensorfold"
        state.mkdir(parents=True)
        (state / "prepared").write_text("model=old image=old kit=old\n")
        code, out = self.run_script(["start.sh"])
        self.assertEqual(code, 0, out)
        self.assertEqual((self.sim / "events").read_text().splitlines(), ["prepared"])


class ProgramLimit(ScriptTest):
    """PROGRAMS_MAX reaches both ranks only when set, including zero."""

    def forwarded(self, extra):
        code, out = self.bash('dsv41_engine_env E\nprintf "%s\\n" "${E[@]}"', extra)
        self.assertEqual(code, 0, out)
        return [line for line in out.splitlines() if line.startswith("TF_DSV41_PROGRAMS_MAX=")]

    def test_unset_is_not_forwarded(self):
        self.assertEqual(self.forwarded({}), [])

    def test_set_is_forwarded(self):
        self.assertEqual(self.forwarded({"PROGRAMS_MAX": "0"}), ["TF_DSV41_PROGRAMS_MAX=0"])

    def test_engine_variable_is_kept_and_the_recipe_variable_wins(self):
        self.assertEqual(self.forwarded({"TF_DSV41_PROGRAMS_MAX": "64"}), ["TF_DSV41_PROGRAMS_MAX=64"])
        self.assertEqual(self.forwarded({"TF_DSV41_PROGRAMS_MAX": "64", "PROGRAMS_MAX": "32"}), ["TF_DSV41_PROGRAMS_MAX=32"])


class PreparedState(ScriptTest):
    BODY = 'image_ident() { echo image-ident; }\nprepared_state'

    def state(self, extra=None):
        code, out = self.bash(self.BODY, extra)
        self.assertEqual(code, 0, out)
        self.assertNoTraceback(out)
        return out.strip()

    def assertChanges(self, extra=None, edit=None):
        before = self.state()
        if edit:
            edit()
        after = self.state(extra)
        self.assertNotEqual(before, after, f"the marker did not change: {after}")

    def test_same_settings_same_marker(self):
        self.assertEqual(self.state(), self.state())

    def test_model_dirs_change_marker(self):
        for key in ("MODEL_DIR", "WORKER_MODEL_DIR"):
            with self.subTest(key=key):
                self.assertChanges({key: str(self.tmp / "other-model")})

    def test_engram_identity_changes_marker(self):
        for key, value in (("ENGRAM_ID", "local/model"), ("ENGRAM_REVISION", "123456789abcdef"),
                           ("HEAD_ENGRAM_DIR", "/a"), ("WORKER_ENGRAM_DIR", "/b")):
            with self.subTest(key=key):
                self.assertChanges({key: value})

    def test_pool_and_slots_change_marker(self):
        for key, value in (("CONTEXT", "32768"), ("POOL_TOKENS", "1048576"), ("KV_SPLIT", "1"), ("PARALLEL", "6")):
            with self.subTest(key=key):
                self.assertChanges({key: value})

    def test_missing_checkpoint_metadata_changes_marker(self):
        for name in ("config.json", "model.safetensors.index.json"):
            with self.subTest(name=name):
                path = self.model / name
                self.assertChanges(edit=path.unlink)
                self.assertIn("@missing", self.state())
                path.write_text("{}")

    def test_config_change_changes_marker(self):
        self.assertChanges(edit=lambda: (self.model / "config.json").write_text('{"width":128}'))

    def test_same_length_index_change_changes_marker(self):
        path = self.model / "model.safetensors.index.json"
        path.write_text('{"shard":1}')
        self.assertChanges(edit=lambda: path.write_text('{"shard":2}'))

    def test_spaces_in_paths_count(self):
        a = self.state({"ASSETS_DIR": "/data/my assets"})
        b = self.state({"ASSETS_DIR": "/data/myassets"})
        self.assertNotEqual(a, b)

    def test_no_two_settings_give_the_same_marker(self):
        # a field's value holding the next field's text must not shift it into that field
        a = {"HEAD_ENGRAM_DIR": "/a wengram=/b", "WORKER_ENGRAM_DIR": "/c"}
        b = {"HEAD_ENGRAM_DIR": "/a", "WORKER_ENGRAM_DIR": "/b wengram=/c"}
        self.assertNotEqual(self.state(a), self.state(b))

    def test_model_hash_failure_rejects_marker(self):
        self.break_model_hash()
        for setting in ("set -o pipefail", "set +o pipefail"):
            with self.subTest(setting=setting):
                code, out = self.bash(setting + "\n" + self.BODY)
                self.assertNotEqual(code, 0, out)
                self.assertNotIn("model=", out)

    def test_marker_does_not_depend_on_the_locale(self):
        a = self.state({"ASSETS_DIR": "/data/\u00e5", "LC_ALL": "C"})
        utf8 = "en_US.UTF-8" if sys.platform == "darwin" else "C.UTF-8"
        b = self.state({"ASSETS_DIR": "/data/\u00e5", "LC_ALL": utf8})
        self.assertEqual(a, b)

    def test_writing_the_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        body = 'image_ident() { echo image-ident; }\nmkdir -p "$STATE_DIR"\nwrite_prepared_marker'
        code, out = self.bash(body)
        self.assertEqual(code, 0, out)
        self.assertEqual(marker.read_text().strip(), self.state())

    def test_failed_hash_keeps_the_previous_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        marker.parent.mkdir(parents=True)
        marker.write_text("model=valid-before\n")
        self.break_model_hash()
        code, out = self.bash('image_ident() { echo image-ident; }\nwrite_prepared_marker')
        self.assertNotEqual(code, 0, out)
        self.assertEqual(marker.read_text(), "model=valid-before\n")
        self.assertFalse(marker.with_name("prepared.new").exists(), out)

    def test_failed_rename_keeps_the_previous_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        marker.parent.mkdir(parents=True)
        marker.write_text("model=valid-before\n")
        fake = self.tmp / "bin" / "mv"
        fake.write_text("#!/bin/sh\necho 'mv: cannot move' >&2\nexit 1\n")
        fake.chmod(0o755)
        code, out = self.bash('image_ident() { echo image-ident; }\nwrite_prepared_marker')
        self.assertNotEqual(code, 0, out)
        self.assertEqual(marker.read_text(), "model=valid-before\n")

    def test_existing_fields_still_change_marker(self):
        for var, value in [("DRAFTS", "0"), ("ASSETS_DIR", "/other/assets"), ("WORKER", "w9"), ("TF_REF", "1234")]:
            with self.subTest(var=var):
                self.assertChanges({var: value})


if __name__ == "__main__":
    unittest.main()
