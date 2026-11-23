"""Check repeated builds, saved results and batch-script failures without CUDA or Slurm."""

from array import array
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SMALL = "data/water1_def2svp_mp2"


def run(command, cwd, **env):
    return subprocess.run(command, cwd=cwd, env={**os.environ, **env},
                          capture_output=True, text=True, timeout=120)


def write_executable(path, body):
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


def read_doubles(path):
    values = array("d")
    values.frombytes(Path(path).read_bytes())
    return values


def compile_cpu(sources, output):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(compiler + ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas", *sources,
                               "src/harness.cpp", "src/system.cpp", "src/linalg_cpu.cpp", "-o", str(output)],
                   cwd=ROOT, check=True, timeout=300)


class RepeatedBuilds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory(prefix="dh-repeats-")
        cls.addClassCleanup(scratch.cleanup)
        cls.driver = Path(scratch.name) / "repeat_failure"
        compile_cpu(["tests/repeat_failure.cpp"], cls.driver)

    def test_every_successful_build_is_checked(self):
        result = run([str(self.driver), SMALL, "--repeat", "3"], ROOT, TEST_FAIL_RUN="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr.splitlines(), ["checked run 1", "checked run 2", "checked run 3"])
        self.assertEqual(result.stdout.count("check against the reference"), 1)
        self.assertIn("median total of 3 runs", result.stdout)
        self.assertTrue(result.stdout.rstrip().endswith("PASS"))

    def test_failure_on_any_build_stops_the_driver(self):
        for fail_run in (1, 2, 3):
            with self.subTest(fail_run=fail_run):
                result = run([str(self.driver), SMALL, "--repeat", "3"], ROOT, TEST_FAIL_RUN=str(fail_run))
                self.assertEqual(result.returncode, 1, result.stderr)
                checked = [line for line in result.stderr.splitlines() if line.startswith("checked run")]
                self.assertEqual(checked, [f"checked run {n}" for n in range(1, fail_run + 1)])
                self.assertIn(f"failed on run {fail_run} of 3", result.stderr)
                self.assertIn(f"median total of {fail_run} run", result.stdout)
                self.assertEqual(result.stdout.count("check against the reference"), 1)
                self.assertTrue(result.stdout.rstrip().endswith("FAIL"))


class SavedResults(unittest.TestCase):
    """--save writes what tools/finish_gradient.py reads, equal to the reference files."""

    def test_saved_arrays_match_the_reference(self):
        with tempfile.TemporaryDirectory(prefix="dh-save-") as scratch:
            driver = Path(scratch) / "dh_cpu"
            compile_cpu(["src/dh_cpu.cpp"], driver)
            out = Path(scratch) / "out" / "water1"
            result = run([str(driver), SMALL, "--save", str(out)], ROOT)
            self.assertEqual(result.returncode, 0, result.stderr)
            energies = dict(line.split() for line in (out / "pt2_energy.txt").read_text().splitlines())
            self.assertEqual(set(energies), {"e_os", "e_ss"})
            for name in ("p_occ", "p_vir", "y_occ", "y_vir", "grad_ns"):
                ours = read_doubles(out / f"{name}.bin")
                reference = read_doubles(ROOT / SMALL / f"ref_{name}.bin")
                self.assertEqual(len(ours), len(reference), name)
                self.assertLess(max(abs(x - y) for x, y in zip(ours, reference)), 1e-10, name)


class BatchScripts(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="dh-batch-")
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        for name in ("a", "b", "c"):
            (self.work / "data" / name).mkdir(parents=True)
        write_executable(self.work / "dh_gpu", 'echo "$1"\n'
                         'if [[ "$1" == data/b/ ]]; then exit "${FAIL_STATUS:-0}"; fi\n')

    def test_run_script_success(self):
        result = run(["bash", str(ROOT / "scripts/run_gpu.sbatch")], self.work, FAIL_STATUS="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), ["data/a/", "data/b/", "data/c/"])

    def test_run_script_preserves_failure_and_stops(self):
        result = run(["bash", str(ROOT / "scripts/run_gpu.sbatch")], self.work, FAIL_STATUS="7")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(result.stdout.split(), ["data/a/", "data/b/"])

    def test_run_script_missing_binary(self):
        (self.work / "dh_gpu").unlink()
        result = run(["bash", str(ROOT / "scripts/run_gpu.sbatch")], self.work)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("./dh_gpu:", result.stderr)

    def test_check_script_stops_on_failure(self):
        write_executable(self.work / "dh_gpu", 'echo "$1 $*"\n'
                         'if [[ "$*" == *--batch-mb* ]]; then exit "${FAIL_STATUS:-0}"; fi\n')
        cuda = self.work / "cuda"
        (cuda / "bin").mkdir(parents=True)
        write_executable(cuda / "bin/compute-sanitizer", 'echo sanitizer\n')
        write_executable(self.work / "dh_gpu_debug", "exit 0\n")
        result = run(["bash", str(ROOT / "scripts/check_gpu.sbatch")], self.work, CUDA_HOME=str(cuda),
                     FAIL_STATUS="3")
        self.assertEqual(result.returncode, 3, result.stderr)
        result = run(["bash", str(ROOT / "scripts/check_gpu.sbatch")], self.work, CUDA_HOME=str(cuda),
                     FAIL_STATUS="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("sanitizer"), 5)

    def test_profile_script_success_and_failures(self):
        cuda = self.work / "cuda"
        (cuda / "bin").mkdir(parents=True)
        write_executable(cuda / "bin/nsys", 'echo nsys\nexit "$NSYS_STATUS"\n')
        write_executable(cuda / "bin/ncu", 'echo ncu\nexit "$NCU_STATUS"\n')
        for nsys_status, ncu_status, expected in ((0, 0, ["nsys", "ncu"]),
                                                  (7, 0, ["nsys"]),
                                                  (0, 9, ["nsys", "ncu"])):
            with self.subTest(nsys=nsys_status, ncu=ncu_status):
                result = run(["bash", str(ROOT / "scripts/profile_gpu.sbatch"), "data/a", "test"],
                             self.work, CUDA_HOME=str(cuda), NSYS_STATUS=str(nsys_status),
                             NCU_STATUS=str(ncu_status))
                self.assertEqual(result.returncode, nsys_status or ncu_status, result.stderr)
                self.assertEqual(result.stdout.split(), expected)


if __name__ == "__main__":
    unittest.main()
