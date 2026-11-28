import os
import numpy as np
import cv2


def make_settings(**over):
    from fakeguard.config import get_settings
    import dataclasses
    s = get_settings()
    base = dict(backend="local", hf_token=None, sightengine_user=None, sightengine_secret=None,
                sapling_key=None, external_video_frames=0, text_models=("__missing__/t1", "__missing__/t2"),
                image_models=("__missing__/i1", "__missing__/i2"))
    base.update(over)
    return dataclasses.replace(s, **base)


def noise_image_bytes(seed=0, size=256):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def smooth_image_bytes(size=256):
    g = np.tile(np.linspace(0, 255, size, dtype=np.uint8), (size, 1))
    img = np.dstack([g, g, g])
    return cv2.imencode(".png", img)[1].tobytes()


def make_video(path, frames=30, size=(160, 120)):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, size)
    rng = np.random.default_rng(1)
    for i in range(frames):
        f = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
        vw.write(f)
    vw.release()
