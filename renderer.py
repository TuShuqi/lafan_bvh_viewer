"""OpenGL renderer for BVH skeleton animation using moderngl."""

import numpy as np
import moderngl as mgl

from bvh_parser import BVHParser


_VERTEX_SHADER = """
#version 330 core

uniform mat4 mvp;

in vec3 in_position;
in vec3 in_color;

out vec3 v_color;

void main() {
    gl_Position = mvp * vec4(in_position, 1.0);
    v_color = in_color;
}
"""

_FRAGMENT_SHADER = """
#version 330 core

uniform float brightness;

in vec3 v_color;

out vec4 out_color;

void main() {
    out_color = vec4(v_color * brightness, 1.0);
}
"""

_GROUND_VERTEX = """
#version 330 core

uniform mat4 mvp;

in vec3 in_position;

void main() {
    gl_Position = mvp * vec4(in_position, 1.0);
}
"""

_GROUND_FRAGMENT = """
#version 330 core

out vec4 out_color;

void main() {
    out_color = vec4(0.35, 0.35, 0.40, 0.18);
}
"""


class Renderer:
    def __init__(self, ctx: mgl.Context, parser: BVHParser):
        self.ctx = ctx
        self.parser = parser

        cache = parser.pos_cache
        if cache is None:
            raise RuntimeError("Call parser.precompute() before creating Renderer")

        # cache shape: (num_frames, num_positions, 3)
        self._cache = cache
        self._name_to_idx = parser._pos_name_to_idx
        self._pos_names = parser._pos_names
        self._bone_names = parser.get_bones_by_name()
        self._joint_names = parser.joint_names

        # Build fast index mappings for bones and joints
        self._bone_src_idx = np.array([
            [self._name_to_idx[p], self._name_to_idx[c]]
            for p, c in self._bone_names
        ], dtype=np.int32)  # shape: (num_bones, 2)

        self._joint_src_idx = np.array([
            self._name_to_idx[n] for n in self._joint_names
        ], dtype=np.int32)  # shape: (num_joints,)

        self._num_bone_verts = len(self._bone_names) * 2
        self._bone_buf = np.zeros((self._num_bone_verts, 3), dtype=np.float32)
        self._joint_buf = np.zeros((len(self._joint_names), 3), dtype=np.float32)

        self._compile_shaders()
        self._build_bone_geometry()
        self._build_joint_geometry()
        self._build_ground()

    @staticmethod
    def _swap_yz(arr):
        """BVH Y-up -> Z-up: swap Y and Z columns (arr is Nx3)."""
        out = arr.copy()
        out[:, [1, 2]] = out[:, [2, 1]]
        return out

    # ---- Shaders ----

    def _compile_shaders(self):
        self._prog_main = self.ctx.program(
            vertex_shader=_VERTEX_SHADER,
            fragment_shader=_FRAGMENT_SHADER,
        )
        self._prog_ground = self.ctx.program(
            vertex_shader=_GROUND_VERTEX,
            fragment_shader=_GROUND_FRAGMENT,
        )

    # ---- Bone geometry ----

    def _build_bone_geometry(self):
        colors = []
        for parent, child in self._bone_names:
            c = self._bone_color(parent, child)
            colors.extend([c, c])
        bone_col = np.array(colors, dtype=np.float32)

        self._bone_vbo_pos = self.ctx.buffer(reserve=self._num_bone_verts * 12)
        self._bone_vbo_col = self.ctx.buffer(bone_col.tobytes())
        self._bone_vao = self.ctx.vertex_array(
            self._prog_main,
            [
                (self._bone_vbo_pos, "3f", "in_position"),
                (self._bone_vbo_col, "3f", "in_color"),
            ],
        )

    @staticmethod
    def _bone_color(parent: str, child: str) -> np.ndarray:
        p = parent.lower()
        c = child.lower()
        if "spin" in p or "neck" in p:
            return np.array([0.91, 0.27, 0.35], dtype=np.float32)
        if "head" in p or "head" in c:
            return np.array([0.91, 0.27, 0.35], dtype=np.float32)
        if "left" in p or "left" in c:
            if any(x in p or x in c for x in ("leg", "foot", "toe")):
                return np.array([0.06, 0.20, 0.38], dtype=np.float32)
            return np.array([0.33, 0.20, 0.51], dtype=np.float32)
        if "right" in p or "right" in c:
            if any(x in p or x in c for x in ("leg", "foot", "toe")):
                return np.array([0.06, 0.20, 0.38], dtype=np.float32)
            return np.array([0.33, 0.20, 0.51], dtype=np.float32)
        return np.array([0.6, 0.6, 0.6], dtype=np.float32)

    # ---- Joint geometry ----

    def _build_joint_geometry(self):
        self._joint_vbo = self.ctx.buffer(reserve=len(self._joint_names) * 12)
        # Bright yellow joints for high visibility
        joint_col = np.tile([1.0, 0.9, 0.1], (len(self._joint_names), 1)).astype(np.float32)
        self._joint_col_vbo = self.ctx.buffer(joint_col.tobytes())
        self._joint_vao = self.ctx.vertex_array(
            self._prog_main,
            [
                (self._joint_vbo, "3f", "in_position"),
                (self._joint_col_vbo, "3f", "in_color"),
            ],
        )

    # ---- Ground grid ----

    def _build_ground(self):
        # Use first frame to compute ground position
        p0 = self._swap_yz(self._cache[0])
        cx = (p0[:, 0].min() + p0[:, 0].max()) / 2
        cy = (p0[:, 1].min() + p0[:, 1].max()) / 2
        z_floor = p0[:, 2].min() - 5

        half, step = 200, 50
        verts = []
        for v in np.arange(-half, half + 1, step):
            verts.append([cx + v, cy - half, z_floor])
            verts.append([cx + v, cy + half, z_floor])
            verts.append([cx - half, cy + v, z_floor])
            verts.append([cx + half, cy + v, z_floor])

        grid_data = np.array(verts, dtype=np.float32)
        self._grid_vbo = self.ctx.buffer(grid_data.tobytes())
        self._grid_vao = self.ctx.vertex_array(
            self._prog_ground,
            [(self._grid_vbo, "3f", "in_position")],
        )
        self._grid_count = len(verts)

    # ---- Public API ----

    def update_frame(self, frame_idx: int):
        """Fast update using precomputed position cache (numpy vectorized)."""
        frame_data = self._cache[frame_idx]  # (num_pos, 3)

        # Bones: vectorized gather + YZ swap
        src = frame_data[self._bone_src_idx]  # (num_bones, 2, 3)
        self._bone_buf[0::2] = src[:, 0, :]
        self._bone_buf[1::2] = src[:, 1, :]
        self._bone_buf[:, [1, 2]] = self._bone_buf[:, [2, 1]]  # swap YZ in-place
        self._bone_vbo_pos.write(self._bone_buf.tobytes())

        # Joints: vectorized gather + YZ swap
        self._joint_buf[:] = frame_data[self._joint_src_idx]
        self._joint_buf[:, [1, 2]] = self._joint_buf[:, [2, 1]]
        self._joint_vbo.write(self._joint_buf.tobytes())

    def render(self, camera):
        self.ctx.clear(0.08, 0.08, 0.13, 1.0)
        self.ctx.enable(mgl.DEPTH_TEST)
        self.ctx.enable(mgl.BLEND)
        self.ctx.blend_func = (mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA)

        vp = camera.vp_matrix

        # Ground
        self._prog_ground["mvp"].write(vp.tobytes())
        self._grid_vao.render(mgl.LINES)
        self.ctx.disable(mgl.BLEND)

        # Bones
        self._prog_main["mvp"].write(vp.tobytes())
        self._prog_main["brightness"].value = 0.85
        self._bone_vao.render(mgl.LINES)

        # Joints (bright dots)
        self.ctx.point_size = 8.0
        self._joint_vao.render(mgl.POINTS)
