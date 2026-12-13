"""Compile the two C entry points loaded through ctypes."""

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            f"visual_map._{name}",
            [f"native/{name}.cpp"],
            language="c++",
            extra_compile_args=["-std=c++17", "-O3"],
        )
        for name in ("regions", "bound")
    ]
)
