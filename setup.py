import pathlib
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = pathlib.Path(__file__).resolve().parent


class BuildShim(build_py):
    def run(self):
        if sys.platform == "darwin":
            out = ROOT / "src/jax_plugins/metal_shim/pjrt_plugin_metal_shim.dylib"
            subprocess.check_call([
                "clang", "-O2", "-Wall", "-shared",
                str(ROOT / "shim/pjrt_metal_shim.c"),
                "-o", str(out),
            ])
        super().run()


setup(cmdclass={"build_py": BuildShim})
