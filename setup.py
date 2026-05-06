from setuptools import find_packages, setup

setup(
    name="betwixt",
    version="0.1.0",
    description="Dual-view BiXT model for single-cell representation learning.",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy",
        "torch",
        "anndata",
        "scanpy",
        "scikit-learn",
    ],
)
