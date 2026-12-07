# python pyth


from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    name="cython_merge",
    sources=["cython_merge.pyx"],
    include_dirs=[np.get_include()],
)

setup(
    name="cython-merge",
    ext_modules=cythonize([ext], language_level="3"),
)
