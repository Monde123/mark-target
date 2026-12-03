from setuptools import find_packages, setup

subpackages = find_packages(exclude=("tests", "tests.*", "docs", "examples", "generated_mixamo"))

setup(
    name="mark-target",
    version="2.0.0",
    description="Moteur universel de retargeting cinématique 3D par marqueurs de surface et cages rigides (100% CPU SVD)",
    author="Pipeline Signes Team",
    packages=subpackages + ["mark_target"],
    package_dir={"mark_target": "."},
    py_modules=["cli", "run_marker_retarget", "quickstart"],
    package_data={
        "": [
            "visualizer/*.html",
            "visualizer/*.js",
            "visualizer/*.json",
            "mappings/profiles/*.json",
        ],
    },
    include_package_data=True,
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.20.0",
        "pygltflib>=1.15.0",
    ],
    extras_require={
        "gltf": ["pygltflib>=1.15.0"],
        "dev": ["pytest>=7.0.0"],
        "all": ["pygltflib>=1.15.0", "pytest>=7.0.0"],
    },
    entry_points={
        "console_scripts": [
            "target=cli:main",
            "mark-target=cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Multimedia :: Graphics :: 3D Modeling",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
)
