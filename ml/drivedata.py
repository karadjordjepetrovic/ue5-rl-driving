"""Reading the Phase 5A camera dataset, and exact motion vectors from depth + poses.

Numpy only (no torch), so it can be tested anywhere. Layout and fields: docs/dataset_format.md.

Conventions
- Unreal camera space: X forward, Y right, Z up, centimetres.
- Pixel coordinates: x right, y down, pixel i covers [i, i+1), its centre is i + 0.5.
- Depth and motion vectors are on the UNJITTERED input grid (the depth capture has no jitter),
  like engine motion vectors. The input image itself is shifted by the jitter:
  input pixel centre c shows the scene at unjittered position c - jitter.
- Motion vector mv at pixel p: the same surface point was at p + mv in the previous frame
  (so "sample the previous frame at p + mv").
"""
import glob
import json
import math
import os

import numpy as np
from PIL import Image

SKY_DEPTH_CM = 60000.0
SEG_CLASSES = ["background", "road", "car", "obstacle"]  # values in fNN_seg.png and the LiDAR class column  # depth is clamped to 65000 cm; treat anything beyond this as sky


# ---------------------------------------------------------------- math

def quat_to_mat(q):
    """Unreal quaternion [x, y, z, w] -> 3x3 matrix that rotates column vectors (FQuat::RotateVector)."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def pitch_to_mat(pitch_deg):
    """Unreal FRotator(pitch, 0, 0): positive pitch turns X (forward) towards Z (up)."""
    p = math.radians(pitch_deg)
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float64)


# ---------------------------------------------------------------- dataset structure

class Frame:
    def __init__(self, base):
        self.base = base  # .../seq_00012/f03
        with open(base + "_meta.json", "r") as f:
            self.meta = json.load(f)
        cam = self.meta["camera"]
        self.input_size = tuple(cam["input_size"])    # (w, h)
        self.target_size = tuple(cam["target_size"])  # (W, H)
        self.focal_input = float(cam["focal_px_input"])
        self.jitter = np.array(cam["jitter_px_input"], dtype=np.float64)  # input pixels, +x right, +y down
        self.R = quat_to_mat(cam["rotation_quat_xyzw"])                  # camera -> world rotation
        self.T = np.array(cam["location_cm"], dtype=np.float64)
        self.teleported = bool(self.meta["teleported"])
        self.speed_kmh = float(self.meta["ego"]["speed_kmh"])
        self.cars = {c["id"]: c for c in self.meta.get("cars", [])}

    def input(self):
        """uint8 HxWx3, jittered, no anti-aliasing."""
        return np.asarray(Image.open(self.base + "_input.png").convert("RGB"))

    def target(self):
        """uint8 HxWx3, supersampled reference."""
        return np.asarray(Image.open(self.base + "_target.png").convert("RGB"))

    def depth(self):
        """float32 h x w, cm along the camera's forward axis, unjittered."""
        w, h = self.input_size
        return np.fromfile(self.base + "_depth.f16", dtype=np.float16).reshape(h, w).astype(np.float32)

    # ---- Phase 6A labels

    def has_seg(self):
        return os.path.exists(self.base + "_seg.png")

    def seg(self):
        """uint8 H x W class ids (SEG_CLASSES) at target resolution, aligned with the target image."""
        return np.asarray(Image.open(self.base + "_seg.png"))

    def has_lidar(self):
        return os.path.exists(self.base + "_lidar.f32")

    def lidar(self):
        """LiDAR hits: points (N,3) float64 in the LiDAR frame (X forward, Y right, Z up, cm),
        cls (N,) int class ids, obj (N,) int car id (-1 = not a car)."""
        a = np.fromfile(self.base + "_lidar.f32", dtype=np.float32).reshape(-1, 5)
        return a[:, :3].astype(np.float64), a[:, 3].astype(np.int64), a[:, 4].astype(np.int64)

    def lidar_to_camera(self, pts):
        """LiDAR-frame points (N,3) -> camera space (N,3), via both world poses."""
        L = self.meta["lidar"]
        world = pts @ quat_to_mat(L["rotation_quat_xyzw"]).T + np.array(L["location_cm"], dtype=np.float64)
        return (world - self.T) @ self.R

    def project_target(self, cam_pts):
        """Camera-space points -> target pixel coords (u, v) and a mask of points in front of the camera and inside the image."""
        W, H = self.target_size
        f = float(self.meta["camera"]["focal_px_target"])
        X = np.maximum(cam_pts[:, 0], 1e-3)
        u = W / 2 + f * cam_pts[:, 1] / X
        v = H / 2 - f * cam_pts[:, 2] / X
        ok = (cam_pts[:, 0] > 10.0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        return u, v, ok


class Sequence:
    def __init__(self, folder):
        self.folder = folder
        self.frames = [Frame(p[:-len("_meta.json")]) for p in sorted(glob.glob(os.path.join(folder, "f*_meta.json")))]
        self.camera_folder = os.path.basename(os.path.dirname(folder))  # e.g. front_car0
        self.index = int(os.path.basename(folder).split("_")[1])

    def __len__(self):
        return len(self.frames)

    def is_valid(self, min_speed_kmh=5.0):
        """Usable for temporal training: no respawn inside, and the car actually moves."""
        if len(self.frames) < 2 or any(f.teleported for f in self.frames[1:]):
            return False
        return np.mean([f.speed_kmh for f in self.frames]) >= min_speed_kmh


def split_of(seq_index):
    """Split by blocks of 10 sequences (one lighting setting each), so splits never share a block:
    block % 10 == 8 -> val, == 9 -> test, else train (80 / 10 / 10)."""
    block = (seq_index // 10) % 10
    return "val" if block == 8 else "test" if block == 9 else "train"


def load_dataset_info(root):
    with open(os.path.join(root, "dataset.json"), "r") as f:
        return json.load(f)


def list_sequences(root, split=None, min_speed_kmh=5.0):
    """All valid sequences of a dataset folder, optionally one split ('train' / 'val' / 'test')."""
    out = []
    for cam_dir in sorted(glob.glob(os.path.join(root, "*_car*"))):
        for seq_dir in sorted(glob.glob(os.path.join(cam_dir, "seq_*"))):
            idx = int(os.path.basename(seq_dir).split("_")[1])
            if split is not None and split_of(idx) != split:
                continue
            seq = Sequence(seq_dir)
            if seq.is_valid(min_speed_kmh):
                out.append(seq)
    return out


# ---------------------------------------------------------------- motion vectors

def own_car_box(info, camera_name="front"):
    """Rig offset / rotation of a camera from dataset.json (car space)."""
    for cam in info["cameras"]:
        if cam["name"] == camera_name:
            return np.array(cam["offset_cm"], dtype=np.float64), pitch_to_mat(cam["rotation_pyr_deg"][0])
    raise KeyError(camera_name)


def _inside_car(local, half, margin=30.0):
    """Points (N,3) in a car's local frame that belong to the car. The box is generous downwards
    and upwards because the actor origin may sit at the floor or at the centre of the body."""
    return ((np.abs(local[..., 0]) <= half[0] + margin) &
            (np.abs(local[..., 1]) <= half[1] + margin) &
            (local[..., 2] >= -half[2] - 40.0) &
            (local[..., 2] <= 2.0 * half[2] + 40.0))


def motion_vectors(prev, cur, rig_offset=None, rig_rot=None, car_half=(230.0, 95.0, 70.0),
                   depth_cur=None, depth_prev=None, occlusion_tol=0.05):
    """Exact backward motion on the input grid.

    Returns mv (h, w, 2) float32 in input pixels and valid (h, w) bool. valid is False where the
    point was outside the previous frame or hidden there (disocclusion), and for sky pixels whose
    previous position isn't sky.
    """
    w, h = cur.input_size
    f = cur.focal_input
    d = cur.depth() if depth_cur is None else depth_cur
    dp = prev.depth() if depth_prev is None else depth_prev

    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    P = np.stack([d, (u - w / 2) * d / f, -(v - h / 2) * d / f], axis=-1).astype(np.float64)  # camera space, current

    # Static world: current camera -> world -> previous camera.
    world = P @ cur.R.T + cur.T
    Pp = (world - prev.T) @ prev.R

    # Other cars move: carry their points along with the car (poses are given in camera space).
    half = np.array(car_half, dtype=np.float64)
    for cid, c in cur.cars.items():
        if cid not in prev.cars:
            continue
        p = prev.cars[cid]
        Lc, Rc = np.array(c["location_cam_cm"]), quat_to_mat(c["rotation_cam_quat_xyzw"])
        Lp, Rp = np.array(p["location_cam_cm"]), quat_to_mat(p["rotation_cam_quat_xyzw"])
        if Lc[0] < -1000.0:  # behind the camera, can't be visible
            continue
        local = (P - Lc) @ Rc
        inside = _inside_car(local, np.array(c.get("half_extent_cm", car_half)))
        if inside.any():
            Pp[inside] = local[inside] @ Rp.T + Lp

    # Our own car (bonnet) moves with the camera: zero motion.
    if rig_offset is not None:
        local_own = P @ rig_rot.T + rig_offset  # camera -> car space
        own = _inside_car(local_own, half)
        Pp[own] = P[own]

    Xp = np.maximum(Pp[..., 0], 1e-3)
    up = w / 2 + f * Pp[..., 1] / Xp
    vp = h / 2 - f * Pp[..., 2] / Xp
    mv = np.stack([up - u, vp - v], axis=-1).astype(np.float32)

    valid = (Pp[..., 0] > 1.0) & (up >= 0) & (up < w) & (vp >= 0) & (vp < h)
    # Disocclusion: the previous frame must see the same surface at that spot.
    xi = np.clip(up.astype(np.int64), 0, w - 1)
    yi = np.clip(vp.astype(np.int64), 0, h - 1)
    seen = dp[yi, xi].astype(np.float64)
    sky = d >= SKY_DEPTH_CM
    same_surface = np.abs(seen - Pp[..., 0]) <= occlusion_tol * Pp[..., 0] + 20.0
    valid &= np.where(sky, seen >= SKY_DEPTH_CM, same_surface)
    return mv, valid


# ---------------------------------------------------------------- warping (numpy, for checks)

def upscale_motion(mv, factor):
    """Input-grid motion -> target-grid motion (nearest, pixels scaled)."""
    return np.repeat(np.repeat(mv, factor, axis=0), factor, axis=1) * factor


def warp_bilinear(img, mv):
    """Sample img (H, W, C) at p + mv for every pixel p (same grid size)."""
    H, W = img.shape[:2]
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = np.clip(u + mv[..., 0] - 0.5, 0, W - 1)
    y = np.clip(v + mv[..., 1] - 0.5, 0, H - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    ax, ay = (x - x0)[..., None], (y - y0)[..., None]
    im = img.astype(np.float32)
    top = im[y0, x0] * (1 - ax) + im[y0, x1] * ax
    bot = im[y1, x0] * (1 - ax) + im[y1, x1] * ax
    return top * (1 - ay) + bot * ay


def psnr(a, b, mask=None):
    diff = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        diff = diff[mask]
    mse = diff.mean()
    return 99.0 if mse <= 1e-10 else 10.0 * math.log10(255.0 ** 2 / mse)
