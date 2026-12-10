#!/usr/bin/env python3

from setuptools import find_packages, setup

tests_require = [
    "pytest",
    "pytest-dependency",
    "pytest-cov",
]

extras = {
    "test": tests_require,
}

# What packages are required for this module to be executed?
REQUIRED = [
    "aiohttp",
    "affine",
    "bokeh",
    "botocore",
    "click",
    "datacube[s3,performance]==1.9.18",
    "dea-tools",
    "eo-tides",
    "Fiona",
    "geopandas",
    "matplotlib",
    "mapclassify",
    "numpy",
    "odc-algo @ git+https://github.com/opendatacube/odc-algo.git",
    "odc-geo",
    "odc-stac>=0.5.0",
    "odc_ui",
    "pandas",
    "psycopg2-binary",
    "pyarrow>=17,<18",
    "pydantic",
    "pyproj",
    "pyTMD @ git+https://github.com/piksel-ina/pyTMD.git@2.2.9-with-INATIDES",
    "python_geohash",
    "pytz",
    "PyYAML",
    "rasterio>=1.4.3",
    "rioxarray",
    "s3path",
    "scikit_image",
    "scikit_learn",
    "scipy",
    "setuptools",
    "Shapely",
    "tqdm>=4.66.5",
    "xarray",
    "pyyaml",
    "dea-intertidal",
    "dep-tools @ git+https://github.com/digitalearthpacific/dep-tools.git@fb8667b40bff46caf34193fe522b35f607020196",
]

# Package metadata
NAME = "coastlines"
DESCRIPTION = "Tools for running Coastlines"
URL = "https://github.com/auspatious/coastlines"
EMAIL = "alex@auspatious.com"
AUTHOR = "Alex Leith"
REQUIRES_PYTHON = ">=3.10.0"

# Setup kwargs
setup_kwargs = {
    "name": NAME,
    "description": DESCRIPTION,
    "long_description": DESCRIPTION,
    "long_description_content_type": "text/markdown",
    "author": AUTHOR,
    "author_email": EMAIL,
    "python_requires": REQUIRES_PYTHON,
    "url": URL,
    "install_requires": REQUIRED,
    "tests_require": tests_require,
    "extras_require": extras,
    "packages": find_packages(),
    "include_package_data": True,
    "license": "Apache License 2.0",
    "entry_points": {
        "console_scripts": [
            "coastlines-print-tiles = coastlines.print_tiles:cli",
            "coastlines-combined = coastlines.combined:cli",
            "coastlines-merge = coastlines.merge_tiles:cli",
            "coastlines-create-pmtiles = coastlines.create_pmtiles:cli",
            "intertidal = coastlines.intertidal:cli",
        ]
    },
}

setup(**setup_kwargs)
