"""Smoke test: the core dependencies import and the package is installed."""


def test_imports():
    import cv2
    import matplotlib
    import numpy
    import open3d
    import pycolmap
    import scipy
    import yaml

    import slam

    # SIFT lives in the main cv2 namespace since OpenCV 4.4.
    assert hasattr(cv2, "SIFT_create")
