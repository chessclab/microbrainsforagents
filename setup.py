"""Keep local training files out of distributions built from a working tree."""

import json
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "aetheris_microbrains/memory/store/neuro_brains"
FILES = set(json.loads((ROOT / "aetheris_microbrains/bundled_models.json").read_bytes()))


def approved(path):
    path = Path(path).absolute()
    return not path.is_relative_to(MODELS) or path.relative_to(MODELS).as_posix() in FILES


class Build(build_py):
    def find_data_files(self, package, src_dir):
        return [p for p in super().find_data_files(package, src_dir) if approved(p)]


class Source(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, [p for p in files if approved(p)])


setup(cmdclass={"build_py": Build, "sdist": Source})
