"""Tests for source-wheel orchestrator options without a CUDA toolkit."""

import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class LocalBuildOptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup = Path(__file__).resolve().parents[1] / "setup.py"
        with (
            patch.object(sys, "argv", [str(setup), "--no-cuda", "--no-hip"]),
            patch("setuptools.setup"),
        ):
            cls.helpers = runpy.run_path(str(setup))

    def test_native_build_directory_is_backend_specific(self):
        resolve = self.helpers["native_build_directory"]
        with TemporaryDirectory(prefix="native objects ") as directory:
            with patch.dict("os.environ", {"COMFY_KITCHEN_NATIVE_BUILD_DIR": directory}):
                root = Path(directory).resolve()
                self.assertEqual(resolve("default", "cuda"), root / "cuda")
                self.assertEqual(resolve("default", "hip"), root / "hip")
            with patch.dict("os.environ", {"COMFY_KITCHEN_NATIVE_BUILD_DIR": "relative"}):
                with self.assertRaisesRegex(ValueError, "must be an absolute path"):
                    resolve("default", "cuda")
            with patch.dict("os.environ", {"COMFY_KITCHEN_NATIVE_BUILD_DIR": ""}):
                self.assertEqual(resolve(directory, "cuda"), root / "cuda")

    def test_cmake_environment_job_limit_takes_precedence(self):
        args = self.helpers["cmake_build_args"]
        with patch("os.cpu_count", return_value=8):
            with patch.dict("os.environ", {"CMAKE_BUILD_PARALLEL_LEVEL": ""}):
                self.assertEqual(args("Release"), ["--config", "Release", "--parallel", "8"])
            with patch.dict("os.environ", {"CMAKE_BUILD_PARALLEL_LEVEL": "3"}):
                self.assertEqual(args("Release"), ["--config", "Release"])

    def test_native_link_output_name_matches_python_abi(self):
        name = self.helpers["native_extension_name"]
        with patch.object(sys, "version_info", (3, 11)):
            with patch("sysconfig.get_config_var", return_value=".cpython-311-test.so"):
                self.assertEqual(name(), "_C.cpython-311-test.so")
        with patch.object(sys, "version_info", (3, 12)):
            self.assertRegex(name(), r"^_C\.abi3\.(so|pyd)$")


if __name__ == "__main__":
    unittest.main()
