"""Orbit camera for OpenGL 3D scene, Z-up coordinate system."""

import numpy as np


class Camera:
    def __init__(self):
        # Z-up: the character stands on the XY plane
        self.target = np.array([0.0, 0.0, 80.0], dtype=np.float32)
        self.distance = 400.0
        self.azimuth = np.radians(0)     # horizontal angle around Z (0=front view)
        self.elevation = np.radians(20)  # vertical angle from XY plane
        self.fov = 45.0
        self.near = 1.0
        self.far = 5000.0
        self._dirty = True
        self._view = np.eye(4, dtype=np.float32)
        self._proj = np.eye(4, dtype=np.float32)
        self._aspect = 1.0

    def orbit(self, dx: float, dy: float):
        sensitivity = 0.005
        self.azimuth -= dx * sensitivity
        self.elevation += dy * sensitivity
        self.elevation = np.clip(self.elevation, np.radians(-89), np.radians(89))
        self._dirty = True

    def zoom(self, delta: float):
        self.distance *= (1.0 - delta * 0.1)
        self.distance = np.clip(self.distance, 20, 2000)
        self._dirty = True

    def pan(self, dx: float, dy: float):
        sensitivity = 0.5
        right = self._right()
        up = self._up()
        self.target -= right * dx * sensitivity
        self.target -= up * dy * sensitivity
        self._dirty = True

    def _right(self) -> np.ndarray:
        # Right vector in Z-up system
        az = self.azimuth
        return np.array([-np.sin(az), np.cos(az), 0.0], dtype=np.float32)

    def _up(self) -> np.ndarray:
        az = self.azimuth
        el = self.elevation
        return np.array([
            -np.cos(az) * np.sin(el),
            -np.sin(az) * np.sin(el),
            np.cos(el),
        ], dtype=np.float32)

    def _eye(self) -> np.ndarray:
        az = self.azimuth
        el = self.elevation
        d = self.distance
        return self.target + d * np.array([
            np.cos(az) * np.cos(el),
            np.sin(az) * np.cos(el),
            np.sin(el),
        ], dtype=np.float32)

    def resize(self, width: int, height: int):
        self._aspect = width / max(height, 1)
        self._dirty = True

    @property
    def view_matrix(self) -> np.ndarray:
        if self._dirty:
            self._rebuild()
        return self._view

    @property
    def projection_matrix(self) -> np.ndarray:
        if self._dirty:
            self._rebuild()
        return self._proj

    @property
    def vp_matrix(self) -> np.ndarray:
        """Combined projection * view, computed once per frame."""
        if self._dirty or not hasattr(self, '_vp'):
            self._vp = self.view_matrix @ self.projection_matrix
        return self._vp

    def _rebuild(self):
        eye = self._eye()
        # Z-up lookAt
        z_axis = eye - self.target
        z_axis = z_axis / np.linalg.norm(z_axis)
        x_axis = np.cross(np.array([0, 0, 1], dtype=np.float32), z_axis)
        x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-10)
        y_axis = np.cross(z_axis, x_axis)

        # Build view matrix in column-major layout for moderngl.
        # GLSL columns: col0=Xaxis, col1=Yaxis, col2=Zaxis, col3=translation.
        tx = -np.dot(x_axis, eye)
        ty = -np.dot(y_axis, eye)
        tz = -np.dot(z_axis, eye)

        self._view = np.array([
            [x_axis[0], y_axis[0], z_axis[0], 0.0],
            [x_axis[1], y_axis[1], z_axis[1], 0.0],
            [x_axis[2], y_axis[2], z_axis[2], 0.0],
            [tx, ty, tz, 1.0],
        ], dtype=np.float32)

        # Perspective projection
        f = 1.0 / np.tan(np.radians(self.fov) / 2)
        self._proj = np.array([
            [f / self._aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (self.far + self.near) / (self.near - self.far), -1],
            [0, 0, (2 * self.far * self.near) / (self.near - self.far), 0],
        ], dtype=np.float32)

        self._dirty = False
