"""Build script compiling libaxiom shared library and packaging axiom."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent


def build_native_lib() -> Path:
    is_mac = sys.platform == "darwin"
    ext = "dylib" if is_mac else "so"
    out = ROOT / "axiom" / f"libaxiom.{ext}"
    cc = os.environ.get("CC", "clang" if is_mac else "cc")

    flags = [
        cc,
        "-O3",
        "-std=c11",
        "-ffp-contract=off",
        "-fno-strict-aliasing",
        "-pthread",
        "-shared",
        "-fPIC",
    ]
    if is_mac and platform.machine() == "arm64":
        flags.append("-mcpu=native")
    else:
        flags.append("-march=native")

    for inc in ("/opt/homebrew/include", "/usr/local/include"):
        if Path(inc).is_dir():
            flags.append(f"-I{inc}")
    for lib in ("/opt/homebrew/lib", "/usr/local/lib"):
        if Path(lib).is_dir():
            flags.append(f"-L{lib}")
            if is_mac:
                flags.append(f"-Wl,-rpath,{lib}")

    flags += [str(ROOT / "src" / "axiom_core.c"), "-lzstd", "-lm", "-lpthread", "-o", str(out)]
    subprocess.check_call(flags)
    return out


class BuildPyWithNative(_build_py):
    def run(self):
        build_native_lib()
        super().run()


setup(
    packages=["axiom"],
    package_data={"axiom": ["libaxiom.dylib", "libaxiom.so", "studio.html"]},
    cmdclass={"build_py": BuildPyWithNative},
)
