from setuptools import setup, find_packages

setup(
    name="mark-target",
    version="1.0.0",
    description="Universal 3D Surface Marker & Multi-Point Kabsch Retargeting Framework",
    author="Pipeline Signes Team",
    packages=find_packages(),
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
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "pygltflib>=1.15.0",
    ],
    extras_require={
        "gltf": ["pygltflib>=1.15.0"],
        "all": ["pygltflib>=1.15.0"],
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
