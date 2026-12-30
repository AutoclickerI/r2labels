import sys

from setuptools import Extension, setup

# No relaxed floating point. The margin tests rely on finite values and
# independent operations, including the last subtraction from a half tie.
args = (["/std:c++20", "/O2", "/fp:strict"] if sys.platform == "win32"
        else ["-std=c++20", "-O3", "-fno-fast-math", "-ffp-contract=off",
              "-fno-math-errno"])
setup(ext_modules=[Extension("r2labels._grid", ["src/r2labels/grid.cpp"],
                             language="c++", extra_compile_args=args)])
