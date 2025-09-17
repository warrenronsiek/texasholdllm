from __future__ import annotations

from pathlib import Path

from setuptools import Extension, find_packages, setup


def build_extensions():
    try:
        from Cython.Build import cythonize
    except Exception as e:  # pragma: no cover - optional cython
        raise SystemExit(
            "Cython is required to build the extension. Install with `pip install -r requirements.txt`."
        ) from e
    try:
        import numpy as np
        np_includes = [np.get_include()]
    except Exception as e:  # pragma: no cover - require numpy headers
        raise SystemExit(
            "NumPy is required to build Cython extensions. Install numpy first."
        ) from e

    exts = [
        Extension(
            name="texasholdllm.cdeck",
            sources=["src/texasholdllm/cdeck.pyx"],
            extra_compile_args=["-O3"],
            include_dirs=np_includes,
        ),
        Extension(
            name="texasholdllm.chand",
            sources=["src/texasholdllm/chand.pyx"],
            extra_compile_args=["-O3"],
            include_dirs=np_includes,
        ),
        Extension(
            name="texasholdllm.cgame",
            sources=["src/texasholdllm/cgame.pyx"],
            extra_compile_args=["-O3"],
            include_dirs=np_includes,
        ),
    ]
    return cythonize(exts, language_level="3")


this_dir = Path(__file__).parent

setup(
    name="texasholdllm",
    version="0.0.0",
    description="Poker utilities (deck) for Texas Hold'em experiments.",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=build_extensions(),
)
