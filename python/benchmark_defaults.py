"""Shared desktop and public benchmark settings, checked against the Android decoder."""

INPUT_SIZE = 320
STRIDES = (8, 16, 32)
SCORE_THRESHOLD = 0.9
NMS_THRESHOLD = 0.3
IOU_THRESHOLD = 0.5

# WIDER integrates scores above a low cutoff. Open Images uses the detector default.
WIDER_SCORE_THRESHOLD = 0.02
MATRIX_SIZES = (INPUT_SIZE, 384, 480, 640)
