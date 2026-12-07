from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    name="cython_merge_cvrp",
    sources=["cython_merge_cvrp.pyx"],
    include_dirs=[np.get_include()],
)

setup(
    name="cython-merge-cvrp",
    ext_modules=cythonize([ext], language_level="3"),
)
