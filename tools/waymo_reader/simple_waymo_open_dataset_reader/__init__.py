"""
Stub package for the Waymo Open Dataset simple reader.

The real reader is installed separately via:
    pip install waymo-open-dataset-tf-2-6-0
or by cloning https://github.com/gdlg/simple-waymo-open-dataset-reader
and installing it into the project.  This stub allows all student modules to
import successfully for syntax/logic checking without the actual data files.
"""

# Expose the same names that production code would import from this package.
# During import checking these are placeholder objects; they will be replaced
# by the real implementations when the actual reader is installed.


class _ProtoStub:
    """Generic proto stub that silently accepts any attribute access."""
    def __getattr__(self, name):
        return _ProtoStub()

    def __call__(self, *args, **kwargs):
        return _ProtoStub()

    def __iter__(self):
        return iter([])

    def __bool__(self):
        return False


class _DatasetPb2:
    """Stub for dataset_pb2 — provides LaserName and CameraName enumerations."""
    class LaserName:
        TOP   = 1
        FRONT = 2
        SIDE_LEFT  = 3
        SIDE_RIGHT = 4
        REAR  = 5

    class CameraName:
        FRONT            = 1
        FRONT_LEFT       = 2
        FRONT_RIGHT      = 3
        SIDE_LEFT        = 4
        SIDE_RIGHT       = 5


class _LabelPb2:
    """Stub for label_pb2 — provides Label type enumeration."""
    class Label:
        class Type:
            TYPE_UNKNOWN    = 0
            TYPE_VEHICLE    = 1
            TYPE_PEDESTRIAN = 2
            TYPE_SIGN       = 3
            TYPE_CYCLIST    = 4


class _Utils:
    """Stub for the waymo_utils helper functions."""

    @staticmethod
    def get(repeated_field, name):
        return _ProtoStub()

    @staticmethod
    def parse_range_image_and_camera_projection(lidar):
        import numpy as np
        # Return dummy (H, W, 2) float32 range image, empty projs, empty pose.
        return np.zeros((64, 2650, 2), dtype=np.float32), None, None

    @staticmethod
    def decode_image(camera):
        import numpy as np
        return np.zeros((1280, 1920, 3), dtype=np.uint8)

    @staticmethod
    def get_box_transformation_matrix(box):
        import numpy as np
        return np.eye(4)

    @staticmethod
    def get_image_transform(calibration):
        import numpy as np
        return np.eye(4)

    @staticmethod
    def draw_3d_box(image, vehicle_to_image, label, colour=(0, 255, 0)):
        pass   # no-op in stub mode


class WaymoDataFileReader:
    """Stub for the Waymo dataset file reader."""
    def __init__(self, filename):
        self.filename = filename

    def __iter__(self):
        return iter([])


dataset_pb2 = _DatasetPb2()
label_pb2   = _LabelPb2()
utils       = _Utils()
