"""Exact skin queries with a portable fallback."""

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
import weakref

import numpy as np

from ..config import settings


THREADS = min(4, os.cpu_count() or 1)


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_name("msk_skin_clip.cpp")
    version = hashlib.sha256(
        source.read_bytes() + source.with_name("mhr_proximity.cpp").read_bytes()
    ).hexdigest()[:16]
    system = platform.system()
    suffix = {"Windows": ".dll", "Darwin": ".dylib"}.get(system, ".so")
    cache = Path(
        os.environ.get("BIOMHR_GEOMETRY_CACHE", str(settings.cache_dir / "geometry"))
    )
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    target = cache / ("skin_" + version + "_" + platform.machine() + suffix)
    if not target.is_file():
        with TemporaryDirectory(dir=cache) as temp:
            result = Path(temp) / target.name
            if system == "Windows":
                symbols = [
                    "/EXPORT:" + n
                    for n in ("mhr_build", "mhr_free", "mhr_query", "msk_skin_clip")
                ]
                command = [
                    "cl",
                    "/nologo",
                    "/O2",
                    "/std:c++17",
                    "/EHsc",
                    "/LD",
                    str(source),
                    "/link",
                    "/OUT:" + str(result),
                    *symbols,
                ]
            else:
                flags = ["-fopenmp"] if system == "Linux" else []
                command = [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    *flags,
                    str(source),
                    "-o",
                    str(result),
                ]
            try:
                subprocess.run(
                    command, cwd=temp, check=True, capture_output=True, timeout=60
                )
                result.replace(target)
            except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                return None
    try:
        lib = ctypes.CDLL(str(target))
    except OSError:
        return None
    ptr, count, integer = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    lib.mhr_build.argtypes, lib.mhr_build.restype = [ptr, count, ptr, count], ptr
    lib.mhr_free.argtypes, lib.mhr_free.restype = [ptr], None
    lib.mhr_query.argtypes = [ptr, ptr, count, ptr, ptr, ptr, ptr, integer, integer]
    lib.mhr_query.restype = integer
    lib.msk_skin_clip.argtypes = [ptr, ptr, count, integer, ptr, ptr, integer]
    lib.msk_skin_clip.restype = None
    return lib


class ExactSkinBVH:
    def __init__(self, vertices, faces):
        self.lib = library()
        v = np.ascontiguousarray(vertices, dtype=np.float64)
        f = np.ascontiguousarray(faces, dtype=np.int64)
        if self.lib is None:
            import trimesh

            self.mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
            return
        self.handle = self.lib.mhr_build(v.ctypes.data, len(v), f.ctypes.data, len(f))
        if not self.handle:
            raise MemoryError("Unable to allocate the skin index.")
        self._close = weakref.finalize(self, self.lib.mhr_free, self.handle)

    def query(self, points, mode=2):
        p = np.ascontiguousarray(points, dtype=np.float64)
        if self.lib is None:
            nearest, distance, face = self.mesh.nearest.on_surface(p)
            return nearest, distance, face, self.mesh.contains(p) | (distance < 1e-8)
        near, distance = np.empty_like(p), np.empty(len(p))
        face, inside = np.empty(len(p), np.int64), np.empty(len(p), np.uint8)
        status = self.lib.mhr_query(
            self.handle,
            p.ctypes.data,
            len(p),
            near.ctypes.data,
            distance.ctypes.data,
            face.ctypes.data,
            inside.ctypes.data,
            THREADS,
            mode,
        )
        if status:
            raise RuntimeError("Skin proximity query failed.")
        return near, distance, face, inside.astype(bool)
