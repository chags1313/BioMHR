"""Create an offscreen context even when MuJoCo was imported before rendering."""

from contextlib import contextmanager
from importlib import import_module
import os
import sys
from types import SimpleNamespace

import numpy as np


def _headless_backend():
    if sys.platform != "linux":
        return None
    backend = os.environ.get("MUJOCO_GL", "").strip().lower()
    if backend in ("egl", "osmesa"):
        return backend
    if (
        backend in ("", "1", "on", "true", "enable", "enabled")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        return "osmesa" if os.environ.get("PYOPENGL_PLATFORM") == "osmesa" else "egl"
    return None


@contextmanager
def offscreen_viewer(mj, model, *, width, height, max_geom):
    backend = _headless_backend()
    if backend is None:
        with mj.Renderer(model, width=width, height=height, max_geom=max_geom) as viewer:
            yield viewer
        return

    # MuJoCo's Python Renderer selects its context class at import time.
    # Use its public low-level API to give this render its own headless context.
    gl_context = render_context = None
    try:
        try:
            context_class = import_module(f"mujoco.{backend}").GLContext
            gl_context = context_class(width, height)
            gl_context.make_current()
            render_context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN.value, render_context)
        except (ImportError, OSError, AttributeError, RuntimeError, ValueError, mj.FatalError) as exc:
            libraries = "libegl1 libegl-mesa0 libgl1-mesa-dri" if backend == "egl" else "libosmesa6"
            raise RuntimeError(
                f"Could not initialize MuJoCo's {backend.upper()} offscreen renderer. "
                f"Check the OpenGL libraries ({libraries} on Debian or Ubuntu). "
                f"If another OpenGL backend is already loaded, save the trial and restart "
                f"Python with MUJOCO_GL={backend} set before importing MuJoCo."
            ) from exc

        scene = mj.MjvScene(model, maxgeom=max_geom)
        rect = mj.MjrRect(0, 0, width, height)
        pixels = np.empty((height, width, 3), dtype=np.uint8)

        def update_scene(data, *, camera, scene_option):
            mj.mjv_updateScene(
                model, data, scene_option, None, camera, mj.mjtCatBit.mjCAT_ALL.value, scene,
            )

        def render():
            gl_context.make_current()
            mj.mjr_render(rect, scene, render_context)
            mj.mjr_readPixels(pixels, None, rect, render_context)
            return pixels[::-1]

        yield SimpleNamespace(scene=scene, update_scene=update_scene, render=render)
    finally:
        try:
            if render_context is not None:
                render_context.free()
        finally:
            if gl_context is not None:
                gl_context.free()
