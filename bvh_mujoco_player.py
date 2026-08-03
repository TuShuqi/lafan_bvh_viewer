#!/usr/bin/env python3
"""Play a BVH skeleton directly in MuJoCo."""

from __future__ import annotations

import argparse
import html
import importlib
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np


Y_UP_TO_Z_UP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=float,
)


@dataclass
class BvhNode:
    name: str
    offset: np.ndarray
    xml_name: str = ""
    channels: list[str] = field(default_factory=list)
    children: list["BvhNode"] = field(default_factory=list)
    is_end_site: bool = False
    position_reference: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=float)
    )


@dataclass
class BvhMotion:
    root: BvhNode
    nodes: list[BvhNode]
    frames: np.ndarray
    frame_time: float


class BvhParser:
    def __init__(self, text: str) -> None:
        self.tokens = re.findall(r"[{}]|[^\s{}]+", text)
        self.i = 0
        self.nodes: list[BvhNode] = []
        self.name_counts: dict[str, int] = {}

    def _xml_name(self, name: str) -> str:
        safe_name = re.sub(r"[^0-9A-Za-z_]+", "_", name).strip("_") or "node"
        if safe_name[0].isdigit():
            safe_name = f"n_{safe_name}"
        count = self.name_counts.get(safe_name, 0)
        self.name_counts[safe_name] = count + 1
        return safe_name if count == 0 else f"{safe_name}_{count}"

    def parse(self) -> BvhMotion:
        self._expect("HIERARCHY")
        root = self._parse_joint(is_root=True)
        self._expect("MOTION")
        self._expect("Frames:")
        frame_count = int(self._next())
        self._expect("Frame")
        self._expect("Time:")
        frame_time = float(self._next())
        channel_count = sum(len(node.channels) for node in self.nodes)
        values = [float(tok) for tok in self.tokens[self.i :]]
        expected = frame_count * channel_count
        if len(values) != expected:
            raise ValueError(
                f"Expected {expected} motion values "
                f"({frame_count} frames x {channel_count} channels), got {len(values)}"
            )
        frames = np.asarray(values, dtype=float).reshape(frame_count, channel_count)
        infer_position_references(root, self.nodes, frames)
        return BvhMotion(root=root, nodes=self.nodes, frames=frames, frame_time=frame_time)

    def _parse_joint(self, is_root: bool = False) -> BvhNode:
        kind = self._next()
        if is_root and kind != "ROOT":
            raise ValueError(f"Expected ROOT, got {kind}")
        if not is_root and kind != "JOINT":
            raise ValueError(f"Expected JOINT, got {kind}")

        name = self._next()
        node = BvhNode(name=name, xml_name=self._xml_name(name), offset=np.zeros(3, dtype=float))
        self.nodes.append(node)
        self._expect("{")
        while self._peek() != "}":
            token = self._next()
            if token == "OFFSET":
                node.offset = np.array([float(self._next()), float(self._next()), float(self._next())])
            elif token == "CHANNELS":
                count = int(self._next())
                node.channels = [self._next() for _ in range(count)]
            elif token == "JOINT":
                self.i -= 1
                node.children.append(self._parse_joint())
            elif token == "End":
                self._expect("Site")
                node.children.append(self._parse_end_site(f"{node.name}_End"))
            else:
                raise ValueError(f"Unexpected token in hierarchy: {token}")
        self._expect("}")
        return node

    def _parse_end_site(self, name: str) -> BvhNode:
        node = BvhNode(name=name, xml_name=self._xml_name(name), offset=np.zeros(3, dtype=float), is_end_site=True)
        self._expect("{")
        self._expect("OFFSET")
        node.offset = np.array([float(self._next()), float(self._next()), float(self._next())])
        self._expect("}")
        return node

    def _peek(self) -> str:
        return self.tokens[self.i]

    def _next(self) -> str:
        token = self.tokens[self.i]
        self.i += 1
        return token

    def _expect(self, expected: str) -> None:
        got = self._next()
        if got != expected:
            raise ValueError(f"Expected {expected}, got {got}")


def load_bvh(path: Path) -> BvhMotion:
    return BvhParser(path.read_text(encoding="utf-8", errors="replace")).parse()


def infer_position_references(
    root: BvhNode,
    nodes: list[BvhNode],
    frames: np.ndarray,
) -> None:
    """Detect exporters that store a joint's OFFSET in its position channels.

    Standard BVH position channels are additive. Some exporters instead repeat a
    non-root joint's static OFFSET in every frame. Treat those repeated values as
    the channel reference so OFFSET is not applied twice.
    """
    cursor = 0
    for node in nodes:
        position_channels = [
            (index, channel)
            for index, channel in enumerate(node.channels)
            if channel.endswith("position")
        ]
        if node is not root and position_channels and len(frames):
            columns = [cursor + index for index, _ in position_channels]
            samples = frames[:, columns]
            offsets = np.array(
                [node.offset["XYZ".index(channel[0])] for _, channel in position_channels],
                dtype=float,
            )
            offset_error = float(np.sqrt(np.mean((samples - offsets) ** 2)))
            zero_error = float(np.sqrt(np.mean(samples**2)))

            # Requiring a 100x improvement makes the inference conservative while
            # comfortably detecting quantized OFFSET copies such as MotionCode.
            if offset_error <= max(1e-6, zero_error * 0.01):
                for offset, (_, channel) in zip(offsets, position_channels):
                    node.position_reference["XYZ".index(channel[0])] = offset
        cursor += len(node.channels)


def convert_vec(v: np.ndarray, scale: float, y_up: bool) -> np.ndarray:
    v = np.asarray(v, dtype=float) * scale
    return Y_UP_TO_Z_UP @ v if y_up else v



def channel_axis(channel: str, y_up: bool) -> np.ndarray:
    axis = np.zeros(3, dtype=float)
    axis["XYZ".index(channel[0])] = 1.0
    return Y_UP_TO_Z_UP @ axis if y_up else axis


def local_translation(node: BvhNode, values: dict[str, float], scale: float, y_up: bool) -> np.ndarray:
    translation = np.array(
        [
            values.get("Xposition", 0.0),
            values.get("Yposition", 0.0),
            values.get("Zposition", 0.0),
        ],
        dtype=float,
    ) - node.position_reference
    return convert_vec(translation, scale, y_up)

def axis_rotation(axis: str, degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    if axis == "Z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    raise ValueError(f"Unknown rotation axis: {axis}")


def local_rotation_matrix(node: BvhNode, values: dict[str, float], y_up: bool) -> np.ndarray:
    rot = np.eye(3)
    for channel in node.channels:
        if channel.endswith("rotation"):
            rot = rot @ axis_rotation(channel[0], values[channel])
    return Y_UP_TO_Z_UP @ rot @ Y_UP_TO_Z_UP.T if y_up else rot


def matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    quat = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(quat, rot.reshape(9))
    if quat[0] < 0:
        quat *= -1.0
    return quat


def iter_real_children(node: BvhNode) -> Iterable[BvhNode]:
    return (child for child in node.children if not child.is_end_site)


def build_mjcf(motion: BvhMotion, scale: float, y_up: bool) -> str:
    def fmt(values: Iterable[float]) -> str:
        return " ".join(f"{v:.8g}" for v in values)

    def safe(name: str) -> str:
        return html.escape(name, quote=True)

    def marker_xml(name: str, indent: str, size: float = 0.034) -> str:
        return (
            f'{indent}<geom name="{safe(name)}_marker" type="sphere" size="{size:.5g}" '
            'rgba="1.0 0.42 0.12 1" contype="0" conaffinity="0"/>\n'
        )

    def endpoint_marker_xml(child: BvhNode, indent: str) -> str:
        off = convert_vec(child.offset, scale, y_up)
        return (
            f'{indent}<geom name="{safe(child.xml_name)}_endpoint_marker" type="sphere" '
            f'pos="{fmt(off)}" size="0.032" rgba="1.0 0.42 0.12 1" '
            'contype="0" conaffinity="0"/>\n'
        )

    def capsule_xml(child: BvhNode, indent: str) -> str:
        off = convert_vec(child.offset, scale, y_up)
        length = float(np.linalg.norm(off))
        if length < 1e-6:
            return ""
        radius = min(0.026, max(0.006, length * 0.045))
        return (
            f'{indent}<geom name="{safe(child.xml_name)}_bone" type="capsule" '
            f'fromto="0 0 0 {fmt(off)}" size="{radius:.5g}" '
            'rgba="0.50 0.62 0.76 0.82" contype="0" conaffinity="0"/>\n'
        )

    def body_xml(node: BvhNode, indent: str) -> str:
        out = []
        for child in node.children:
            out.append(capsule_xml(child, indent))
            out.append(endpoint_marker_xml(child, indent))

        for child in node.children:
            pos = convert_vec(child.offset, scale, y_up)
            out.append(f'{indent}<body name="{safe(child.xml_name)}" pos="{fmt(pos)}">\n')
            if child.is_end_site:
                out.append(marker_xml(child.xml_name, indent + "  ", size=0.03))
                out.append(f"{indent}</body>\n")
                continue

            for channel in child.channels:
                if channel.endswith("position"):
                    axis = channel_axis(channel, y_up)
                    out.append(
                        f'{indent}  <joint name="{safe(child.xml_name)}_{channel}" type="slide" '
                        f'axis="{fmt(axis)}" limited="false" damping="0"/>\n'
                    )
            out.append(
                f'{indent}  <joint name="{safe(child.xml_name)}" type="ball" '
                'limited="false" damping="0"/>\n'
            )
            out.append(marker_xml(child.xml_name, indent + "  "))
            out.append(body_xml(child, indent + "  "))
            out.append(f"{indent}</body>\n")
        return "".join(out)

    root_name = html.escape(motion.root.xml_name, quote=True)
    root_marker = marker_xml(motion.root.xml_name, "      ")
    return f"""<mujoco model="bvh_player">
  <compiler autolimits="true"/>
  <option timestep="{motion.frame_time:.8g}" gravity="0 0 0"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.18 0.18 0.18" rgb2="0.24 0.24 0.24"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.15"/>
  </asset>
  <worldbody>
    <light pos="0 -3 5" dir="0 1 -1" diffuse="0.8 0.8 0.8"/>
    <camera name="track" pos="0 -4 2.1" xyaxes="1 0 0 0 0.45 0.89"/>
    <geom name="floor" type="plane" size="20 20 0.1" material="grid"/>
    <body name="{root_name}" pos="0 0 0">
      <freejoint name="{root_name}_free"/>
{root_marker}{body_xml(motion.root, "      ")}    </body>
  </worldbody>
</mujoco>
"""

def frame_channel_values(motion: BvhMotion, frame: np.ndarray) -> dict[str, dict[str, float]]:
    cursor = 0
    values: dict[str, dict[str, float]] = {}
    for node in motion.nodes:
        node_values = {}
        for channel in node.channels:
            node_values[channel] = float(frame[cursor])
            cursor += 1
        values[node.xml_name] = node_values
    return values


def iter_all_nodes(root: BvhNode) -> Iterable[BvhNode]:
    yield root
    for child in root.children:
        yield from iter_all_nodes(child)


def frame_world_positions(
    motion: BvhMotion,
    frame: np.ndarray,
    scale: float,
    y_up: bool,
) -> list[np.ndarray]:
    frame_values = frame_channel_values(motion, frame)
    root_values = frame_values[motion.root.xml_name]
    root_pos = np.array(
        [
            root_values.get("Xposition", 0.0),
            root_values.get("Yposition", 0.0),
            root_values.get("Zposition", 0.0),
        ],
        dtype=float,
    )
    root_pos = convert_vec(root_pos, scale, y_up)
    root_rot = local_rotation_matrix(motion.root, root_values, y_up)
    positions = [root_pos]

    def visit(node: BvhNode, parent_pos: np.ndarray, parent_rot: np.ndarray) -> None:
        for child in node.children:
            child_values = frame_values.get(child.xml_name, {})
            child_pos = parent_pos + parent_rot @ (
                convert_vec(child.offset, scale, y_up)
                + local_translation(child, child_values, scale, y_up)
            )
            positions.append(child_pos)
            if not child.is_end_site:
                child_rot = parent_rot @ local_rotation_matrix(
                    child, child_values, y_up
                )
                visit(child, child_pos, child_rot)

    visit(motion.root, root_pos, root_rot)
    return positions


def compute_ground_offset(
    motion: BvhMotion,
    scale: float,
    y_up: bool,
    start: int,
    max_frames: int,
) -> float:
    stop = min(start + max_frames, len(motion.frames))
    min_z = min(
        float(pos[2])
        for frame in motion.frames[start:stop]
        for pos in frame_world_positions(motion, frame, scale, y_up)
    )
    return -min_z


def write_frame_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    motion: BvhMotion,
    frame_index: int,
    scale: float,
    y_up: bool,
    ground_offset: float = 0.0,
) -> None:
    frame_values = frame_channel_values(motion, motion.frames[frame_index])
    root_values = frame_values[motion.root.xml_name]

    free_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{motion.root.xml_name}_free")
    free_adr = model.jnt_qposadr[free_id]
    root_pos = np.array(
        [
            root_values.get("Xposition", 0.0),
            root_values.get("Yposition", 0.0),
            root_values.get("Zposition", 0.0),
        ],
        dtype=float,
    )
    data.qpos[free_adr : free_adr + 3] = convert_vec(root_pos, scale, y_up) + np.array([0.0, 0.0, ground_offset])
    data.qpos[free_adr + 3 : free_adr + 7] = matrix_to_quat_wxyz(
        local_rotation_matrix(motion.root, root_values, y_up)
    )

    for node in motion.nodes[1:]:
        node_values = frame_values[node.xml_name]
        for channel in node.channels:
            if channel.endswith("position"):
                slide_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, f"{node.xml_name}_{channel}"
                )
                if slide_id >= 0:
                    axis_index = "XYZ".index(channel[0])
                    data.qpos[model.jnt_qposadr[slide_id]] = (
                        node_values[channel] - node.position_reference[axis_index]
                    ) * scale

        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, node.xml_name)
        if joint_id < 0:
            continue
        adr = model.jnt_qposadr[joint_id]
        quat = matrix_to_quat_wxyz(local_rotation_matrix(node, node_values, y_up))
        data.qpos[adr : adr + 4] = quat

    data.time = frame_index * motion.frame_time
    mujoco.mj_forward(model, data)


def play(args: argparse.Namespace) -> None:
    motion = load_bvh(args.bvh)
    xml = build_mjcf(motion, scale=args.scale, y_up=not args.no_y_up)
    if args.xml_out:
        args.xml_out.write_text(xml, encoding="utf-8")

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    max_frames = args.max_frames or len(motion.frames)
    ground_offset = 0.0 if args.no_ground else compute_ground_offset(
        motion, args.scale, not args.no_y_up, args.start, max_frames
    )

    if args.headless:
        for frame_index in range(args.start, min(args.start + max_frames, len(motion.frames))):
            write_frame_qpos(
                model, data, motion, frame_index, args.scale, not args.no_y_up, ground_offset
            )
        print(
            f"Loaded {args.bvh} with {len(motion.nodes)} joints, "
            f"{len(motion.frames)} frames, dt={motion.frame_time:.6f}s"
        )
        print(f"MuJoCo model: nq={model.nq}, nv={model.nv}, nbody={model.nbody}")
        print(f"Ground offset: {ground_offset:.6f} m")
        return

    viewer_module = importlib.import_module("mujoco.viewer")

    frame_index = args.start
    with viewer_module.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.distance = 4.0
        viewer.cam.elevation = -15
        viewer.cam.azimuth = 135
        next_tick = time.perf_counter()
        while viewer.is_running():
            write_frame_qpos(
                model, data, motion, frame_index, args.scale, not args.no_y_up, ground_offset
            )
            viewer.sync()

            frame_index += 1
            if frame_index >= min(args.start + max_frames, len(motion.frames)):
                if not args.loop:
                    break
                frame_index = args.start

            next_tick += motion.frame_time / args.speed
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play a BVH file as a MuJoCo skeleton.")
    parser.add_argument("bvh", type=Path, help="Path to the BVH file.")
    parser.add_argument("--scale", type=float, default=0.01, help="Scale from BVH units to meters.")
    parser.add_argument("--no-y-up", action="store_true", help="Disable BVH Y-up to MuJoCo Z-up conversion.")
    parser.add_argument("--no-ground", action="store_true", help="Disable automatic lowest-point ground alignment.")
    parser.add_argument("--headless", action="store_true", help="Validate without opening the MuJoCo viewer.")
    parser.add_argument("--loop", action="store_true", help="Loop playback in the viewer.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--start", type=int, default=0, help="Start frame index.")
    parser.add_argument("--max-frames", type=int, default=0, help="Maximum number of frames to play/check.")
    parser.add_argument("--xml-out", type=Path, help="Optional path to write the generated MJCF XML.")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be positive")
    return args


if __name__ == "__main__":
    play(parse_args())
