"""
BVH (Biovision Hierarchy) file parser for motion capture data.
Supports standard BVH files with hierarchical skeleton and motion data.
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class Joint:
    name: str
    offset: np.ndarray
    channels: list = field(default_factory=list)
    children: list = field(default_factory=list)
    end_site: np.ndarray | None = None
    channel_start: int = 0
    channel_num: int = 0


class BVHParser:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.root: Joint | None = None
        self.frames: np.ndarray | None = None
        self.frame_time: float = 0.0
        self.num_frames: int = 0
        self._total_channels: int = 0
        self._parse()

    def _parse(self):
        with open(self.filepath) as f:
            content = f.read()

        lines = [l.strip() for l in content.splitlines() if l.strip()]

        hier_idx = lines.index("HIERARCHY")
        motion_idx = lines.index("MOTION")

        self.root, _ = self._parse_hierarchy(lines, hier_idx + 1)
        self._assign_channels(self.root, 0)
        self._parse_motion(lines, motion_idx + 1)

    def _parse_hierarchy(self, lines: list, idx: int):
        parts = lines[idx].split()
        keyword, name = parts[0], parts[1]

        joint = Joint(name=name, offset=np.zeros(3))
        idx += 2  # skip ROOT/JOINT name line and '{' line

        while idx < len(lines) and lines[idx] != "}":
            line = lines[idx]

            if line.startswith("OFFSET"):
                vals = line.split()[1:]
                joint.offset = np.array([float(v) for v in vals])

            elif line.startswith("CHANNELS"):
                parts = line.split()
                joint.channel_num = int(parts[1])
                joint.channels = parts[2:]

            elif line.startswith("JOINT"):
                child, idx = self._parse_hierarchy(lines, idx)
                joint.children.append(child)
                continue

            elif line.startswith("End"):
                idx += 2  # skip 'End Site' and '{'
                if lines[idx].startswith("OFFSET"):
                    vals = lines[idx].split()[1:]
                    joint.end_site = np.array([float(v) for v in vals])
                idx += 1  # skip offset line
                if lines[idx] == "}":
                    idx += 1  # skip end site's '}'
                continue

            idx += 1

        return joint, idx + 1  # +1 to skip '}'

    def _assign_channels(self, joint: Joint, start: int) -> int:
        joint.channel_start = start
        current = start + joint.channel_num
        for child in joint.children:
            current = self._assign_channels(child, current)
        if joint == self.root:
            self._total_channels = current
        return current

    def _parse_motion(self, lines: list, idx: int):
        self.num_frames = int(lines[idx].split(":")[1].strip())
        self.frame_time = float(lines[idx + 1].split(":")[1].strip())

        data_lines = lines[idx + 2 : idx + 2 + self.num_frames]
        data = []
        for line in data_lines:
            data.append([float(x) for x in line.split()])
        self.frames = np.array(data, dtype=np.float64)

    # ---- Rotation helpers ----

    @staticmethod
    def _rx(deg):
        a = np.radians(deg)
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    @staticmethod
    def _ry(deg):
        a = np.radians(deg)
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    @staticmethod
    def _rz(deg):
        a = np.radians(deg)
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def _build_rotation(self, values: np.ndarray, channel_names: list) -> np.ndarray:
        R = np.eye(3)
        for v, ch in zip(values, channel_names):
            if ch == "Xrotation":
                R = R @ self._rx(v)
            elif ch == "Yrotation":
                R = R @ self._ry(v)
            elif ch == "Zrotation":
                R = R @ self._rz(v)
        return R

    # ---- Position computation ----

    def _compute_frame(self, joint: Joint, frame: np.ndarray,
                       p_rot: np.ndarray, p_pos: np.ndarray,
                       positions: dict):
        start = joint.channel_start
        n = joint.channel_num

        if n == 6:
            pos = frame[start : start + 3].copy()
            rot_vals = frame[start + 3 : start + 6]
            rot = self._build_rotation(rot_vals, joint.channels[3:])
            w_pos = pos
            w_rot = rot
        elif n == 3:
            rot_vals = frame[start : start + 3]
            rot = self._build_rotation(rot_vals, joint.channels)
            w_pos = p_pos + p_rot @ joint.offset
            w_rot = p_rot @ rot
        else:
            w_pos = p_pos + p_rot @ joint.offset
            w_rot = p_rot

        positions[joint.name] = w_pos

        if joint.end_site is not None:
            positions[joint.name + "_end"] = w_pos + w_rot @ joint.end_site

        for child in joint.children:
            self._compute_frame(child, frame, w_rot, w_pos, positions)

    def precompute(self) -> np.ndarray:
        """Pre-compute all frame positions into a numpy array.
        Returns array of shape (num_frames, num_positions, 3) and a name->idx map.
        """
        # First frame to discover all position keys
        first = self.get_positions_raw(0)
        pos_names = list(first.keys())
        self._pos_name_to_idx = {n: i for i, n in enumerate(pos_names)}
        self._pos_names = pos_names

        data = np.zeros((self.num_frames, len(pos_names), 3), dtype=np.float32)
        data[0] = np.array([first[n] for n in pos_names])

        for f in range(1, self.num_frames):
            p = self.get_positions_raw(f)
            for n in pos_names:
                data[f, self._pos_name_to_idx[n]] = p[n]

        self._pos_cache = data
        return data

    def get_positions_raw(self, frame_idx: int) -> dict:
        """Compute positions (no cache check, used by precompute)."""
        frame = self.frames[frame_idx]
        positions = {}
        self._compute_frame(self.root, frame, np.eye(3), np.zeros(3), positions)
        return positions

    def get_positions(self, frame_idx: int) -> dict:
        """Compute world-space positions, using cache if available."""
        if hasattr(self, '_pos_cache'):
            return {n: self._pos_cache[frame_idx, self._pos_name_to_idx[n]]
                    for n in self._pos_names}
        return self.get_positions_raw(frame_idx)

    @property
    def pos_cache(self) -> np.ndarray | None:
        """Access the raw position cache array (num_frames, num_pos, 3)."""
        return getattr(self, '_pos_cache', None)

    def get_bones(self, frame_idx: int) -> list:
        """Return bone segments as (start_pos, end_pos) pairs for a frame."""
        positions = self.get_positions(frame_idx)
        bones = []
        self._collect_bones(self.root, positions, bones)
        return bones

    def _collect_bones(self, joint: Joint, positions: dict, bones: list):
        for child in joint.children:
            bones.append((positions[joint.name], positions[child.name]))
            self._collect_bones(child, positions, bones)
        end_key = joint.name + "_end"
        if end_key in positions:
            bones.append((positions[joint.name], positions[end_key]))

    @property
    def joint_names(self) -> list:
        names = []
        def collect(j):
            names.append(j.name)
            for c in j.children:
                collect(c)
        collect(self.root)
        return names

    def get_bones_by_name(self) -> list:
        """Return bone segment definitions as (parent_name, child_name) pairs."""
        pairs = []
        def collect(j):
            for c in j.children:
                pairs.append((j.name, c.name))
                collect(c)
            if j.end_site is not None:
                pairs.append((j.name, j.name + "_end"))
        collect(self.root)
        return pairs
