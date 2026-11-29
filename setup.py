import setuptools
from setuptools import dist


class BinaryDistribution(dist.Distribution):
    """Makes 'bdist_wheel' produce a platform wheel (the FI binaries are native code)."""

    def has_ext_modules(self):
        return True


setuptools.setup(
    distclass=BinaryDistribution,
)
