"""Compiled kernels (optional: without a C compiler torchspin installs and runs on its
torch fallbacks).  All other metadata is in pyproject.toml."""
import sys

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel

_args = ['/O2', '/fp:precise'] if sys.platform == 'win32' else [
    '-O3', '-ffp-contract=off', '-fno-math-errno', '-fvisibility=hidden']


class abi3_wheel(bdist_wheel):
    """One wheel per platform for every CPython >= 3.10 (stable ABI)."""

    def finalize_options(self):
        self.py_limited_api = 'cp310'
        super().finalize_options()


setup(ext_modules=[Extension('torchspin._ckernels', ['torchspin/_ckernels.c'], extra_compile_args=_args,
                             py_limited_api=True, optional=True)],
      cmdclass={'bdist_wheel': abi3_wheel})
