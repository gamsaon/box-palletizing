from setuptools import setup

package_name = "nero_g2_calibration"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
        (f"share/{package_name}/launch", ["launch/capture.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="Palletizing team",
    maintainer_email="palletizing@example.invalid",
    description="Fixed supply camera eye-to-hand calibration for NERO and G2.",
    license="UNLICENSED",
    entry_points={
        "console_scripts": [
            "capture = nero_g2_calibration.capture:main",
            "solve = nero_g2_calibration.solve:main",
            "publish_calibration = nero_g2_calibration.publish:main",
        ],
    },
)
