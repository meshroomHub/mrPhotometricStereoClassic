"""
Normal integration: depth maps from the normal maps of the photometric stereo.

Port of AliceVision's normalIntegration (DCT solution of the Poisson equation with Neumann boundary conditions),
with numpy. The normals are in the camera coordinate system of AliceVision (x right, y down, z forward, normals
towards the camera: negative z).

- Orthographic model: the gradient of the depth z is (-nx/nz, -ny/nz).
- Perspective model: the gradient of -log(z) is (-nx, -ny) / -(u.nx + v.ny + f.nz), with (u, v) the pixel
  coordinates relative to the principal point.
"""

import logging
import os

import numpy as np

from . import dataIO

# Pixels with a mask value above this threshold are integrated and get a depth
MASK_THRESHOLD = 0.7
# Depth of the median point of the surface, in focal lengths (the integration gives the depth up to an offset in the
# orthographic model and up to a scale factor in the perspective one)
REFERENCE_DEPTH = 10.0


def _dct(a: np.ndarray, axis: int) -> np.ndarray:
    """ Orthonormal DCT-II along an axis (same as OpenCV's cv::dct), computed with an FFT of the same size. """
    a = np.moveaxis(a, axis, -1)
    n = a.shape[-1]
    v = np.concatenate([a[..., ::2], a[..., 1::2][..., ::-1]], axis=-1)
    k = np.arange(n)
    result = np.real(np.fft.fft(v, axis=-1) * np.exp(-1j * np.pi * k / (2 * n)))
    result *= np.where(k == 0, np.sqrt(1.0 / n), np.sqrt(2.0 / n))
    return np.moveaxis(result, -1, axis)


def _idct(a: np.ndarray, axis: int) -> np.ndarray:
    """ Inverse of the orthonormal DCT-II along an axis (same as OpenCV's cv::idct). """
    a = np.moveaxis(a, axis, -1)
    n = a.shape[-1]
    k = np.arange(n)
    y = a / np.where(k == 0, np.sqrt(1.0 / n), np.sqrt(2.0 / n))
    # Y[N - k], with Y[N] = 0
    yReversed = np.concatenate([np.zeros_like(y[..., :1]), y[..., :0:-1]], axis=-1)
    v = np.real(np.fft.ifft((y - 1j * yReversed) * np.exp(1j * np.pi * k / (2 * n)), axis=-1))
    result = np.empty_like(v)
    half = (n + 1) // 2
    result[..., ::2] = v[..., :half]
    result[..., 1::2] = v[..., half:][..., ::-1]
    return np.moveaxis(result, -1, axis)


def dct2(a: np.ndarray) -> np.ndarray:
    return _dct(_dct(a, 0), 1)


def idct2(a: np.ndarray) -> np.ndarray:
    return _idct(_idct(a, 0), 1)


def normalsToGradients(normals: np.ndarray, valid: np.ndarray, K: np.ndarray, perspective: bool):
    """
    Gradients (p, q) along x and y of the integrated quantity (depth or -log(depth)), from (3, H, W) normals.
    The gradients are null outside of the valid pixels.
    """
    nx, ny, nz = normals.astype(np.float64)
    height, width = valid.shape
    if perspective:
        f = (K[0, 0] + K[1, 1]) / 2
        u = np.arange(width) - K[0, 2]
        v = (np.arange(height) - K[1, 2])[:, None]
        denom = np.maximum(-(u * nx + v * ny + f * nz), 1e-4)
        p, q = -nx / denom, -ny / denom
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            p, q = -nx / nz, -ny / nz
        valid = valid & (nz != 0)
    return np.where(valid, p, 0.0), np.where(valid, q, 0.0)


def divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """ Divergence of (p, q) with central differences (one-sided differences of half the step on the borders). """
    px = np.zeros_like(p)
    px[:, 1:-1] = 0.5 * (p[:, 2:] - p[:, :-2])
    px[:, 0] = 0.5 * (p[:, 1] - p[:, 0])
    px[:, -1] = 0.5 * (p[:, -1] - p[:, -2])
    qy = np.zeros_like(q)
    qy[1:-1] = 0.5 * (q[2:] - q[:-2])
    qy[0] = 0.5 * (q[1] - q[0])
    qy[-1] = 0.5 * (q[-1] - q[-2])
    return px + qy


def applyBoundaryConditions(p: np.ndarray, q: np.ndarray, f: np.ndarray) -> np.ndarray:
    """ Non-homogeneous Neumann boundary conditions: the normal derivative on the borders is given by (p, q). """
    f = f.copy()
    f[0, 1:-1] += q[0, 1:-1]
    f[-1, 1:-1] -= q[-1, 1:-1]
    f[1:-1, 0] += p[1:-1, 0]
    f[1:-1, -1] -= p[1:-1, -1]
    # Corners: the boundary term is (outward normal / sqrt(2)) . (p, q), applied with a factor sqrt(2)
    f[0, 0] += q[0, 0] + p[0, 0]
    f[0, -1] += q[0, -1] - p[0, -1]
    f[-1, -1] -= q[-1, -1] + p[-1, -1]
    f[-1, 0] -= q[-1, 0] - p[-1, 0]
    return f


def solvePoisson(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """ Surface whose gradient is (p, q) in the least squares sense, up to an offset (DCT solution). """
    height, width = p.shape
    f = applyBoundaryConditions(p, q, divergence(p, q))
    i = np.arange(height)[:, None]
    j = np.arange(width)
    denom = 4 * (np.sin(0.5 * np.pi * j / width) ** 2 + np.sin(0.5 * np.pi * i / height) ** 2)
    return idct2(-dct2(f) / np.maximum(denom, 1e-4))


def integrate(normals: np.ndarray, mask: np.ndarray, K: np.ndarray, perspective: bool) -> np.ndarray:
    """
    Depth map (z along the optical axis, in pixels) from (3, H, W) normals and a (H, W) mask.
    The median depth of the valid pixels is REFERENCE_DEPTH focal lengths. Invalid pixels are NaN.
    """
    valid = mask > MASK_THRESHOLD
    if not valid.any():
        raise RuntimeError("The mask is empty: no pixel to integrate.")
    z = solvePoisson(*normalsToGradients(normals, valid, K, perspective))
    reference = REFERENCE_DEPTH * K[0, 0]
    z -= np.median(z[valid])
    # Perspective: z is -log(depth)
    depth = reference * np.exp(-z) if perspective else z + reference
    return np.where(valid, depth, np.nan).astype(np.float32)


def depthToDistance(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """ Distance to the camera center (AliceVision depth map convention) from the depth along the optical axis. """
    height, width = depth.shape
    x = (np.arange(width) - K[0, 2]) / K[0, 0]
    y = ((np.arange(height) - K[1, 2]) / K[1, 1])[:, None]
    return (depth * np.sqrt(x * x + y * y + 1)).astype(np.float32)


def depthMapMetadata(K: np.ndarray, rotation: np.ndarray, center: np.ndarray, scale: float) -> dict:
    """
    AliceVision depth map metadata, as written by the depth map estimation: downscale factor, projection matrix of the
    original image (P, 4x4), camera center (CArr) and inverse of K.R at the depth map resolution (iCamArr).
    "K" is the depth map one, and "scale" the depth map width divided by the original image width.
    """
    originalK = K.copy()
    originalK[:2] /= scale
    P = np.eye(4)
    P[:3] = originalK @ np.hstack([rotation, -rotation @ center.reshape(3, 1)])
    return {
        "AliceVision:downscale": max(1, int(round(1.0 / scale))),
        "AliceVision:P": P,
        "AliceVision:CArr": center.reshape(3).astype(np.float64),
        "AliceVision:iCamArr": np.linalg.inv(K @ rotation),
    }


def normalIntegration(sfmPath: str, inputFolder: str, outputFolder: str, perspective: bool = True, downscale: int = 1,
                      logger=logging.getLogger(__name__)):
    """
    Integrate the normal maps of every pose of an SfMData file.

    Args:
        sfmPath: input SfMData file (the one given to the photometric stereo).
        inputFolder: photometric stereo output folder, with "<poseId>_normals.exr" (camera coordinates) and
                     optionally "<poseId>_mask.png".
        outputFolder: output folder, where "<poseId>_depthMap.exr" are written (distance to the camera center,
                      -1 outside of the mask).
        perspective: perspective (pinhole intrinsics) or orthographic camera model.
        downscale: downscale factor of the normal maps.
    """
    sfm = dataIO.loadSfmData(sfmPath)
    views = sfm.getViews()

    nbProcessed = 0
    for group in dataIO.groupViewsByPose(sfm, removeAmbient=False):
        normalsPath = os.path.join(inputFolder, f"{group.poseId}_normals.exr")
        if not os.path.isfile(normalsPath):
            logger.warning(f"No normal map for pose {group.poseId} ('{normalsPath}'): skipped.")
            continue
        logger.info(f"Pose Id: {group.poseId}")

        normals = dataIO.readImageRGB(normalsPath, downscale)
        height, width = normals.shape[1:]
        maskPath = os.path.join(inputFolder, f"{group.poseId}_mask.png")
        mask = dataIO.readMask(maskPath, downscale) if os.path.isfile(maskPath) else np.ones((height, width), np.float32)
        if mask.shape != (height, width):
            raise RuntimeError(f"Size mismatch between '{normalsPath}' and '{maskPath}'.")

        view = views[group.viewIds[0]]
        K, intrinsicWidth = dataIO.getPinholeK(sfm, view)
        scale = width / intrinsicWidth
        K[:2] *= scale

        depth = integrate(normals, mask, K, perspective)
        distance = depthToDistance(depth, K)
        distance[np.isnan(distance)] = -1.0

        metadata = {}
        pose = dataIO.getPose(sfm, view)
        if pose is not None:
            metadata = depthMapMetadata(K, *pose, scale)
        dataIO.writeDepthMap(os.path.join(outputFolder, f"{group.poseId}_depthMap.exr"), distance, metadata)
        nbProcessed += 1

    if nbProcessed == 0:
        raise RuntimeError(f"No normal map found in '{inputFolder}' for the poses of '{sfmPath}'.")
