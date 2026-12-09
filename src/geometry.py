"""Small rotation helpers (pure numpy, MuJoCo quaternion order w, x, y, z)."""
import numpy as np


def quat_to_mat(q):
    """Rotation matrix from quaternion(s) [..., 4] (w, x, y, z)."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def mat_to_quat(R):
    """Quaternion (w, x, y, z) from a 3x3 rotation matrix."""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    if q[0] < 0:
        q = -q
    return q / np.linalg.norm(q)


def quat_axis_z(q):
    """World direction of the body z-axis (the cylinder axis) for quaternion(s) [..., 4]."""
    q = np.asarray(q, dtype=float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)


def yaw_about_z(q):
    """Rotation angle about world z of the body x-axis (wraps at +-pi)."""
    R = quat_to_mat(q)
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def quat_about_z(angle):
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def palm_down_rotation(normal_local, finger_local):
    """Rotation R (palm frame -> world) that makes the palm face down.

    normal_local: direction the palm faces, in the palm body frame.
    finger_local: direction the fingers point, in the palm body frame.
    Result: R @ normal_local = -z (palm down), R @ finger_local' = +x.
    """
    n = np.asarray(normal_local, float)
    n = n / np.linalg.norm(n)
    f = np.asarray(finger_local, float)
    f = f - np.dot(f, n) * n
    f = f / np.linalg.norm(f)
    b_src = np.column_stack([f, n, np.cross(f, n)])
    ex, ez = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    b_tgt = np.column_stack([ex, -ez, np.cross(ex, -ez)])
    return b_tgt @ b_src.T


def distance_to_axis(points, center, axis):
    """Distance from points [..., P, 3] to the line through center [..., 3] along unit axis [..., 3]."""
    d = points - center[..., None, :]
    a = axis[..., None, :]
    along = np.sum(d * a, axis=-1, keepdims=True)
    return np.linalg.norm(d - along * a, axis=-1)
