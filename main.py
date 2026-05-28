#!/usr/bin/env python3
"""
BVH Dataset Visualizer — OpenGL Edition.
High-performance 3D motion capture viewer using moderngl + pygame.

Usage:
  python main.py <bvh_file>

Controls:
  Left drag     Orbit camera
  Scroll        Zoom in / out
  Middle drag   Pan
  Space         Play / Pause
  Left / Right  Step frame
  Up / Down     Speed up / down (2x steps)
  R             Reset view
  1 / 2 / 3     Front / Side / Top view
  ESC           Quit
"""

import argparse
import os
import sys
import time

import numpy as np
import pygame as pg
import moderngl as mgl

from bvh_parser import BVHParser
from camera import Camera
from renderer import Renderer


def main():
    ap = argparse.ArgumentParser(description="BVH Viewer — OpenGL Edition")
    ap.add_argument("path", help="Path to a .bvh file")
    args = ap.parse_args()

    if not os.path.isfile(args.path):
        print(f"Error: {args.path} not found")
        sys.exit(1)

    # ---- Load & precompute ----
    print(f"Loading {args.path} ...")
    bvh = BVHParser(args.path)
    print(f"  {bvh.num_frames} frames, {bvh.frame_time*1000:.1f}ms/frame, "
          f"{len(bvh.joint_names)} joints")

    print("Precomputing positions ...")
    t0 = time.time()
    bvh.precompute()
    print(f"  Done in {time.time() - t0:.2f}s")

    # ---- Pygame + OpenGL ----
    pg.init()
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 3)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 3)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)

    W, H = 1400, 900
    screen = pg.display.set_mode((W, H), pg.OPENGL | pg.DOUBLEBUF | pg.RESIZABLE)

    ctx = mgl.create_context()
    ctx.viewport = (0, 0, W, H)

    # ---- Camera (center on character) ----
    p0 = bvh.pos_cache[0]
    disp0 = Renderer._swap_yz(p0)
    center = (disp0.min(axis=0) + disp0.max(axis=0)) / 2

    camera = Camera()
    camera.target = center.astype(np.float32)
    camera.resize(W, H)

    # ---- Renderer ----
    renderer = Renderer(ctx, bvh)
    renderer.update_frame(0)

    # ---- State ----
    playing = True  # auto-play on startup
    frame = 0
    speed = 1.0
    frame_accum = 0.0
    display_fps = 60.0

    clock = pg.time.Clock()
    running = True
    mouse_down = {1: False, 2: False, 3: False}
    last_mouse = (0, 0)
    last_fps_update = time.time()
    fps_samples = []

    _update_caption(bvh, frame, speed, playing, display_fps)

    # ---- Main loop ----
    while running:
        dt = min(clock.tick(0) / 1000.0, 0.1)  # cap dt to avoid spiral on lag

        # FPS tracking
        fps_samples.append(1.0 / max(dt, 0.001))
        now = time.time()
        if now - last_fps_update > 0.5:
            display_fps = sum(fps_samples) / len(fps_samples)
            fps_samples.clear()
            last_fps_update = now
            _update_caption(bvh, frame, speed, playing, display_fps)

        # ---- Events ----
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False

            elif event.type == pg.KEYDOWN:
                if event.key == pg.K_ESCAPE:
                    running = False
                elif event.key == pg.K_SPACE:
                    playing = not playing
                    frame_accum = float(frame)
                    _update_caption(bvh, frame, speed, playing, display_fps)
                elif event.key == pg.K_RIGHT:
                    frame = (frame + 1) % bvh.num_frames
                    frame_accum = float(frame)
                    renderer.update_frame(frame)
                    _update_caption(bvh, frame, speed, playing, display_fps)
                elif event.key == pg.K_LEFT:
                    frame = (frame - 1) % bvh.num_frames
                    frame_accum = float(frame)
                    renderer.update_frame(frame)
                    _update_caption(bvh, frame, speed, playing, display_fps)
                elif event.key == pg.K_UP:
                    speed = min(8.0, speed * 2.0)
                    _update_caption(bvh, frame, speed, playing, display_fps)
                elif event.key == pg.K_DOWN:
                    speed = max(0.125, speed / 2.0)
                    _update_caption(bvh, frame, speed, playing, display_fps)
                elif event.key == pg.K_r:
                    camera = Camera()
                    camera.target = center.astype(np.float32)
                    camera.resize(W, H)
                elif event.key == pg.K_1:
                    camera.azimuth = np.radians(90)
                    camera.elevation = 0.0
                    camera._dirty = True
                elif event.key == pg.K_2:
                    camera.azimuth = 0.0
                    camera.elevation = 0.0
                    camera._dirty = True
                elif event.key == pg.K_3:
                    camera.azimuth = 0.0
                    camera.elevation = np.radians(85)
                    camera._dirty = True

            elif event.type == pg.MOUSEBUTTONDOWN:
                mouse_down[event.button] = True
                last_mouse = event.pos

            elif event.type == pg.MOUSEBUTTONUP:
                mouse_down[event.button] = False

            elif event.type == pg.MOUSEMOTION:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                last_mouse = event.pos

                if mouse_down[1] or mouse_down[3]:
                    camera.orbit(dx, dy)
                elif mouse_down[2]:
                    camera.pan(dx, dy)

            elif event.type == pg.MOUSEWHEEL:
                camera.zoom(event.y)

            elif event.type == pg.VIDEORESIZE:
                W, H = event.w, event.h
                ctx.viewport = (0, 0, W, H)
                camera.resize(W, H)

        # ---- Update animation ----
        if playing:
            frame_accum += speed * dt / bvh.frame_time
            while frame_accum >= 1.0:
                frame = (frame + 1) % bvh.num_frames
                frame_accum -= 1.0
            renderer.update_frame(frame)

        # ---- Render ----
        renderer.render(camera)
        pg.display.flip()

    pg.quit()
    sys.exit(0)


def _update_caption(bvh, frame, speed, playing, fps):
    state = "PLAYING" if playing else "PAUSED"
    pg.display.set_caption(
        f"BVH Viewer  |  {os.path.basename(bvh.filepath)}  |  "
        f"{state}  Frame {frame+1}/{bvh.num_frames}  |  "
        f"{speed:.2f}x  |  {fps:.0f} FPS"
    )


if __name__ == "__main__":
    main()
