"""
MediaPipe Pose landmark definitions.

MediaPipe Pose detects 33 landmarks on the human body.
This module provides enums and utilities for working with these landmarks.
"""

from enum import IntEnum


class LandmarkType(IntEnum):
    """
    From MediaPipe Pose landmark indices.

    33 landmarks covering face, torso, and limbs.
    See: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
    """

    # Face
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10

    # Torso
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP = 23
    RIGHT_HIP = 24

    # Left arm
    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    LEFT_PINKY = 17
    LEFT_INDEX = 19
    LEFT_THUMB = 21

    # Right arm
    RIGHT_ELBOW = 14
    RIGHT_WRIST = 16
    RIGHT_PINKY = 18
    RIGHT_INDEX = 20
    RIGHT_THUMB = 22

    # Left leg
    LEFT_KNEE = 25
    LEFT_ANKLE = 27
    LEFT_HEEL = 29
    LEFT_FOOT_INDEX = 31

    # Right leg
    RIGHT_KNEE = 26
    RIGHT_ANKLE = 28
    RIGHT_HEEL = 30
    RIGHT_FOOT_INDEX = 32


# Landmark connections for visualization (skeleton drawing)
POSE_CONNECTIONS = [
    # Face
    (LandmarkType.LEFT_EYE, LandmarkType.RIGHT_EYE),
    (LandmarkType.LEFT_EYE, LandmarkType.NOSE),
    (LandmarkType.RIGHT_EYE, LandmarkType.NOSE),
    (LandmarkType.LEFT_EYE, LandmarkType.LEFT_EAR),
    (LandmarkType.RIGHT_EYE, LandmarkType.RIGHT_EAR),
    (LandmarkType.MOUTH_LEFT, LandmarkType.MOUTH_RIGHT),
    # Torso
    (LandmarkType.LEFT_SHOULDER, LandmarkType.RIGHT_SHOULDER),
    (LandmarkType.LEFT_SHOULDER, LandmarkType.LEFT_HIP),
    (LandmarkType.RIGHT_SHOULDER, LandmarkType.RIGHT_HIP),
    (LandmarkType.LEFT_HIP, LandmarkType.RIGHT_HIP),
    # Left arm
    (LandmarkType.LEFT_SHOULDER, LandmarkType.LEFT_ELBOW),
    (LandmarkType.LEFT_ELBOW, LandmarkType.LEFT_WRIST),
    (LandmarkType.LEFT_WRIST, LandmarkType.LEFT_THUMB),
    (LandmarkType.LEFT_WRIST, LandmarkType.LEFT_INDEX),
    (LandmarkType.LEFT_WRIST, LandmarkType.LEFT_PINKY),
    (LandmarkType.LEFT_INDEX, LandmarkType.LEFT_PINKY),
    # Right arm
    (LandmarkType.RIGHT_SHOULDER, LandmarkType.RIGHT_ELBOW),
    (LandmarkType.RIGHT_ELBOW, LandmarkType.RIGHT_WRIST),
    (LandmarkType.RIGHT_WRIST, LandmarkType.RIGHT_THUMB),
    (LandmarkType.RIGHT_WRIST, LandmarkType.RIGHT_INDEX),
    (LandmarkType.RIGHT_WRIST, LandmarkType.RIGHT_PINKY),
    (LandmarkType.RIGHT_INDEX, LandmarkType.RIGHT_PINKY),
    # Left leg
    (LandmarkType.LEFT_HIP, LandmarkType.LEFT_KNEE),
    (LandmarkType.LEFT_KNEE, LandmarkType.LEFT_ANKLE),
    (LandmarkType.LEFT_ANKLE, LandmarkType.LEFT_HEEL),
    (LandmarkType.LEFT_ANKLE, LandmarkType.LEFT_FOOT_INDEX),
    (LandmarkType.LEFT_HEEL, LandmarkType.LEFT_FOOT_INDEX),
    # Right leg
    (LandmarkType.RIGHT_HIP, LandmarkType.RIGHT_KNEE),
    (LandmarkType.RIGHT_KNEE, LandmarkType.RIGHT_ANKLE),
    (LandmarkType.RIGHT_ANKLE, LandmarkType.RIGHT_HEEL),
    (LandmarkType.RIGHT_ANKLE, LandmarkType.RIGHT_FOOT_INDEX),
    (LandmarkType.RIGHT_HEEL, LandmarkType.RIGHT_FOOT_INDEX),
]


# Groupings for easy access
FACE_LANDMARKS = [
    LandmarkType.NOSE,
    LandmarkType.LEFT_EYE_INNER,
    LandmarkType.LEFT_EYE,
    LandmarkType.LEFT_EYE_OUTER,
    LandmarkType.RIGHT_EYE_INNER,
    LandmarkType.RIGHT_EYE,
    LandmarkType.RIGHT_EYE_OUTER,
    LandmarkType.LEFT_EAR,
    LandmarkType.RIGHT_EAR,
    LandmarkType.MOUTH_LEFT,
    LandmarkType.MOUTH_RIGHT,
]

TORSO_LANDMARKS = [
    LandmarkType.LEFT_SHOULDER,
    LandmarkType.RIGHT_SHOULDER,
    LandmarkType.LEFT_HIP,
    LandmarkType.RIGHT_HIP,
]

LEFT_ARM_LANDMARKS = [
    LandmarkType.LEFT_SHOULDER,
    LandmarkType.LEFT_ELBOW,
    LandmarkType.LEFT_WRIST,
    LandmarkType.LEFT_PINKY,
    LandmarkType.LEFT_INDEX,
    LandmarkType.LEFT_THUMB,
]

RIGHT_ARM_LANDMARKS = [
    LandmarkType.RIGHT_SHOULDER,
    LandmarkType.RIGHT_ELBOW,
    LandmarkType.RIGHT_WRIST,
    LandmarkType.RIGHT_PINKY,
    LandmarkType.RIGHT_INDEX,
    LandmarkType.RIGHT_THUMB,
]

LEFT_LEG_LANDMARKS = [
    LandmarkType.LEFT_HIP,
    LandmarkType.LEFT_KNEE,
    LandmarkType.LEFT_ANKLE,
    LandmarkType.LEFT_HEEL,
    LandmarkType.LEFT_FOOT_INDEX,
]

RIGHT_LEG_LANDMARKS = [
    LandmarkType.RIGHT_HIP,
    LandmarkType.RIGHT_KNEE,
    LandmarkType.RIGHT_ANKLE,
    LandmarkType.RIGHT_HEEL,
    LandmarkType.RIGHT_FOOT_INDEX,
]
