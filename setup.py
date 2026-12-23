from setuptools import setup, find_packages

setup(
    name="arcefn",
    version="1.0.0",
    python_requires=">=3.10, <3.13",
    packages=find_packages(include=["arcefn", "arcefn.*"]),
    package_data={'arcefn': ['config.json']},
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24,<2",
        "awkward",
        "vector",
        "h5py",
        "hdf5plugin",
        "fastjet",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "umap-learn",
        "pandas",
        "pyarrow",
        "tables",
        "scipy",
        "tqdm",
    ],
    author="Thirathep N. Phiankham",
    description="EFN-ArcFace Top Quark Tagging and Jet Substructure via Hyperspherical Prototypes",
)
