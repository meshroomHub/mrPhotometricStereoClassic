__version__ = "1.0"

import logging
import os

from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL


class NormalIntegrationPy(desc.Node):
    """
Reconstruct a depth map by integrating a surface normal map, implemented in Python (numpy).

Given the normal maps of the photometric stereo, this node integrates the normals to recover the depth of the
surface: it solves the Poisson equation (with a discrete cosine transform) to find the depth whose gradients best
match the normals. The depth is only known up to an offset (orthographic model) or a scale factor (perspective model).

Drop-in replacement of the AliceVision NormalIntegration node (same inputs and outputs).
"""

    size = desc.DynamicNodeSize("sfmDataFile")
    category = "Photometric Stereo"
    cpu = desc.Level.NORMAL
    ram = desc.Level.NORMAL

    inputs = [
        desc.File(
            name="inputPath",
            label="Normal Maps Folder",
            description="Path to the folder containing the normal maps and the masks\n"
                        "(<POSE_ID>_normals.exr and <POSE_ID>_mask.png, from PhotometricStereo).",
            value="",
        ),
        desc.File(
            name="sfmDataFile",
            label="SfMData",
            description="Input SfMData file.",
            value="",
        ),
        desc.BoolParam(
            name="perspective",
            label="Perspective",
            description="Perspective camera model (pinhole intrinsics of the SfMData), orthographic otherwise.",
            value=True,
            advanced=True,
        ),
        desc.IntParam(
            name="downscale",
            label="Downscale Factor",
            description="Downscale factor for faster results.",
            value=1,
            range=(1, 10, 1),
            advanced=True,
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug, trace).",
            values=VERBOSE_LEVEL,
            value="info",
        ),
    ]

    outputs = [
        desc.File(
            name="depthMap",
            label="Depth Map Camera",
            description="Generated depth in the camera coordinate system.",
            semantic="image",
            value="{nodeCacheFolder}/<POSE_ID>_depthMap.exr",
        ),
    ]

    def processChunk(self, chunk):
        # Imported here: these dependencies are only available in the node's execution environment
        from photometricStereoHalide.normalIntegration import normalIntegration

        logger = logging.getLogger("NormalIntegrationPy")
        logger.setLevel(chunk.node.verboseLevel.value.upper().replace("FATAL", "CRITICAL").replace("TRACE", "DEBUG"))
        normalIntegration(
            sfmPath=chunk.node.sfmDataFile.value,
            inputFolder=chunk.node.inputPath.value,
            outputFolder=os.path.dirname(chunk.node.depthMap.value),
            perspective=chunk.node.perspective.value,
            downscale=chunk.node.downscale.value,
            logger=logger,
        )
