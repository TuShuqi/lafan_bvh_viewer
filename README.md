# MuJoCo BVH Player

This project parses a BVH motion file, builds a matching MuJoCo kinematic skeleton, and plays the BVH frames by writing joint `qpos` values directly into the MuJoCo model.

## Quick Start

```bash
python3 bvh_mujoco_player.py dance1_subject2.bvh
```

Useful options:

```bash
# Validate parsing and MuJoCo model creation without opening a viewer.
python3 bvh_mujoco_player.py dance1_subject2.bvh --headless --max-frames 120

# Export the generated MJCF for inspection.
python3 bvh_mujoco_player.py dance1_subject2.bvh --xml-out generated_bvh_skeleton.xml --headless

# Adjust BVH scale if the source units are not centimeters.
python3 bvh_mujoco_player.py dance1_subject2.bvh --scale 0.01

# Preserve the original BVH global height instead of aligning the lowest point to z=0.
python3 bvh_mujoco_player.py dance1_subject2.bvh --no-ground
```

## Notes

- The provided BVH appears to be in centimeters, so the default scale is `0.01`.
- BVH is usually Y-up. MuJoCo is Z-up. The default conversion maps BVH `(x, y, z)` to MuJoCo `(x, -z, y)`.
- The generated model follows the BVH hierarchy directly. It is not hard-coded to the provided test skeleton.
- Joint and End Site names are made unique before being written to MJCF, so duplicated BVH names are handled.
- Non-root position channels are normally treated as additive BVH translations. Files such as MotionCode that repeat each joint's static `OFFSET` in those channels are detected automatically, preventing the offset from being applied twice.
- Every BVH node gets an orange sphere marker. Parent bodies also draw an endpoint marker so joints remain visible even when capsule endpoints overlap them.
- The player aligns the lowest BVH node over the selected playback range to MuJoCo ground `z=0` by default. Use `--no-ground` to keep original global height.
- This is a direct BVH skeleton playback tool, not a humanoid retarget solver. Non-root BVH translation channels are mapped to MuJoCo slide joints; this still remains skeleton playback, not a physical robot retarget solver with contacts, joint limits, or foot locking.
