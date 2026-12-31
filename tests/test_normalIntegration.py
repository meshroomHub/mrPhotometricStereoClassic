"""
Tests of the normal integration: DCT, accuracy on analytic surfaces and on the synthetic dataset, outputs of the whole
chain (photometric stereo then normal integration) and run of the AliceVision C++ node on the same input.
"""

import shutil

import numpy as np
import OpenImageIO as oiio
import pytest

from conftest import readImage
from makeSyntheticDataset import MASK_ELLIPSE, runCommand
from photometricStereoHalide import normalIntegration as ni


def dctMatrix(n):
    k = np.arange(n)[:, None]
    C = np.sqrt(2.0 / n) * np.cos(np.pi * k * (2 * np.arange(n) + 1) / (2 * n))
    C[0] /= np.sqrt(2)
    return C


@pytest.mark.parametrize("shape", [(5, 7), (6, 8), (1, 4)])
def test_dct(shape):
    a = np.random.default_rng(0).random(shape)
    assert np.allclose(ni.dct2(a), dctMatrix(shape[0]) @ a @ dctMatrix(shape[1]).T, atol=1e-12)
    assert np.allclose(ni.idct2(ni.dct2(a)), a, atol=1e-12)


def analyticSurface(height, width):
    """ Tilted plane with a Gaussian bump. """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    return 0.5 * xx - 0.3 * yy - 80 * np.exp(-((xx - 0.5 * width) ** 2 + (yy - 0.45 * height) ** 2) / (2 * 30 ** 2))


def surfaceNormals(points):
    """ (3, H, W) unit normals towards the camera (negative z) of a (3, H, W) grid of 3D points. """
    normals = np.cross(np.gradient(points, axis=2), np.gradient(points, axis=1), axis=0)
    normals /= np.linalg.norm(normals, axis=0)
    return (normals * -np.sign(normals[2])).astype(np.float32)


def test_orthographic():
    height, width = 200, 260
    depth = 1000 + analyticSurface(height, width)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    K = np.array([[300.0, 0, width / 2], [0, 300.0, height / 2], [0, 0, 1]])
    result = ni.integrate(surfaceNormals(np.stack([xx, yy, depth])), np.ones((height, width), np.float32), K, False)
    error = result - depth
    assert np.abs(error - error.mean()).max() < 0.1
    assert np.median(result) == pytest.approx(ni.REFERENCE_DEPTH * K[0, 0])


def test_perspective():
    height, width, f = 200, 260, 300.0
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    depth = 1000 + analyticSurface(height, width)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    points = np.stack([(xx - K[0, 2]) * depth / f, (yy - K[1, 2]) * depth / f, depth])
    result = ni.integrate(surfaceNormals(points), np.ones((height, width), np.float32), K, True)
    # Depth up to a scale factor
    ratio = result / depth
    assert np.std(ratio) / np.mean(ratio) < 1e-4

    # Distance to the camera center
    distance = ni.depthToDistance(result, K)
    assert np.allclose(distance, np.linalg.norm(points, axis=0) * ratio, rtol=1e-4)


def test_groundTruthHeight(dataset):
    """
    Orthographic integration of the ground truth normals: the depth is the opposite of the height, up to an offset.
    The gradients are set to 0 outside of the mask and the sphere is not part of the surface: the gradient field is
    not integrable across these areas, which bends the surface around them.
    """
    height, width = dataset.height, dataset.width
    yy, xx = np.mgrid[0:height, 0:width]
    ex, ey, ax, ay = MASK_ELLIPSE
    ellipse = (((xx - ex * width) / (ax * width)) ** 2 + ((yy - ey * height) / (ay * height)) ** 2) < 1
    K = np.array([[300.0, 0, width / 2], [0, 300.0, height / 2], [0, 0, 1]])
    for name, mask in [("A", ellipse), ("B", np.ones((height, width), bool))]:
        groundTruth = dataset.heights[name]
        depth = ni.integrate(dataset.groundTruth[name].transpose(2, 0, 1), mask.astype(np.float32), K, False)
        valid = mask & ~np.isnan(groundTruth)
        error = (depth + groundTruth)[valid]
        error -= np.median(error)
        assert np.isnan(depth[~mask]).all()
        assert np.sqrt(np.mean(error ** 2)) < 0.05 * np.ptp(groundTruth[valid])


def readAttributes(path):
    """ AliceVision metadata of an image: {name: (type, value)}. """
    image = oiio.ImageInput.open(str(path))
    attributes = {a.name: (a.type, a.value) for a in image.spec().extra_attribs if a.name.startswith("AliceVision:")}
    image.close()
    return attributes


@pytest.mark.parametrize("perspective", [True, False], ids=["perspective", "orthographic"])
def test_outputs(dataset, runHalide, tmp_path, perspective):
    psOutput = runHalide(maskPath=dataset.maskFolder, sfmPath=dataset.posedSfmPath)
    output = tmp_path / "normalIntegration"
    output.mkdir()
    ni.normalIntegration(dataset.posedSfmPath, str(psOutput), str(output), perspective=perspective)

    for poseId in dataset.poseIds.values():
        depth = readImage(output / f"{poseId}_depthMap.exr")[..., 0]
        mask = readImage(psOutput / f"{poseId}_mask.png")[..., 0] > 0
        assert depth.shape == (dataset.height, dataset.width)
        assert (depth[~mask] == -1).all()
        assert (depth[mask] > 0).all()

        # Camera metadata, with the types read by AliceVision and Meshroom
        attributes = readAttributes(output / f"{poseId}_depthMap.exr")
        assert attributes["AliceVision:P"][0] == oiio.TypeDesc(oiio.DOUBLE, oiio.MATRIX44)
        assert attributes["AliceVision:downscale"][0] == oiio.TypeDesc("int")
        P = np.array(attributes["AliceVision:P"][1]).reshape(4, 4)
        iCam = np.array(attributes["AliceVision:iCamArr"][1]).reshape(3, 3)
        assert np.allclose(P[3], [0, 0, 0, 1])
        assert np.allclose(P[:3, :3] @ iCam, np.eye(3), atol=1e-9)
        assert np.allclose(attributes["AliceVision:CArr"][1], 0)


def test_noPoseAndDownscale(dataset, runHalide, tmp_path):
    """ SfMData without poses, downscaled normal maps, no mask (pose B). """
    psOutput = runHalide()
    output = tmp_path / "normalIntegration"
    output.mkdir()
    ni.normalIntegration(dataset.sfmPath, str(psOutput), str(output), downscale=2)
    for poseId in dataset.poseIds.values():
        depth = readImage(output / f"{poseId}_depthMap.exr")[..., 0]
        assert depth.shape == (dataset.height // 2, dataset.width // 2)
        assert (depth > 0).all()
        assert "AliceVision:P" not in readAttributes(output / f"{poseId}_depthMap.exr")


def test_missingNormals(dataset, tmp_path):
    with pytest.raises(RuntimeError, match="No normal map"):
        ni.normalIntegration(dataset.sfmPath, str(tmp_path), str(tmp_path))


def test_aliceVisionRuns(dataset, runHalide, tmp_path):
    """ The AliceVision C++ node runs on the same input (its results are not compared, see the README). """
    if not shutil.which("aliceVision_normalIntegration"):
        pytest.skip("aliceVision_normalIntegration is not available.")
    psOutput = runHalide(maskPath=dataset.maskFolder)
    output = tmp_path / "aliceVision"
    output.mkdir()
    runCommand(["aliceVision_normalIntegration", "--inputPath", str(psOutput), "--sfmDataFile", dataset.sfmPath,
                "--outputPath", str(output), "--verboseLevel", "error"])
    # Without poses, the C++ node only integrates the pose of the first view
    assert len(list(output.glob("*_depthMap.exr"))) == 1
