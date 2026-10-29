"""
Autonomous agent for the Visual Navigation Challenge: it drives the robot to the goal by
itself and checks in. No keyboard needed (Esc in the viewer window still quits).

    uv run source/my_agent.py --local 7      # practice on the local simulator (any seed)
    uv run source/my_agent.py --local 12     # a maze the agent has never seen
    uv run source/my_agent.py                # a real attempt (challenge id in .env)

Nothing here is specific to one maze: the map is built when the agent starts, from the
exploration data the SDK hands out for the challenge being played, and the goal comes from
the four goal photos. Classical, CPU only, nothing beyond the kit's own packages.

  1. A laser scanner from one camera image: floor and sky are flat colours, the camera is
     level at a fixed height, so in every image column the row where the floor meets the
     nearest wall gives that wall's distance. Lengths are in camera heights.
  2. A graph of the exploration frames: consecutive frames linked by scan matching, look-alike
     frames linked when SIFT + RANSAC agree and the rest of the graph does not contradict them.
  3. The goal: the goal photos matched against the frames; at least two frames must agree.
  4. Live: each camera frame is scan-matched against the walls around the nearest exploration
     frame (that frame and its neighbours on the same drive), predicted from the move just
     sent; SIFT re-anchoring and global re-localisation when the view stops fitting.
  5. Control: Dijkstra over the graph, a committed route, pure pursuit; the move goes out as a
     short burst (Action, n). A supervisor notices spinning (turning without getting
     anywhere) and escapes toward open space; when lost it turns to look, then moves on and
     looks again. CHECK IN only after the goal photos confirm the spot and heading.

The first run on a maze builds the graph and caches it in cache/nav-<challenge> (it can take
a while; later runs start in seconds).
"""

from __future__ import annotations

import json
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from tqdm import tqdm
from vis_nav_sdk import Action, Agent, Observation, SessionInfo, run

try:
    import cli
except ImportError:  # only needed when run as a script
    cli = None

# -- the robot and the camera (slides: 0.03 m and 3.44 deg per tick, f = 92 px, 320 x 240)
TICK_M = 0.03
TICK_DEG = 3.44
DEFAULT_K = np.array([[92.0, 0.0, 160.0], [0.0, 92.0, 120.0], [0.0, 0.0, 1.0]])
WIDTH = 320

MOVES = ("FORWARD", "BACKWARD", "LEFT", "RIGHT")
OPPOSITE = {"FORWARD": "BACKWARD", "BACKWARD": "FORWARD", "LEFT": "RIGHT", "RIGHT": "LEFT"}
VIEW_NAMES = ("front", "left", "back", "right")

# -- features
N_FEATURES = 800
UPSAMPLE = 2.0
SIFT_CONTRAST = 0.01
SIFT_EDGE = 20
N_WORDS = 64
PCA_DIMS = 256

# -- the map (lengths in camera heights, "h")
MAX_RANGE = 5.0  # scan points farther than this are too coarse to use
GRID_RES = 0.04
LOOP_CANDIDATES = 8  # VLAD neighbours checked per frame
LOOP_MIN_INLIERS = 15
LOOP_MIN_SPREAD = 1.0  # camera heights (10-90 % extent): more than one wall panel
TEMPORAL_EXCLUDE = 6
MATCH_GOOD = 0.05  # mean clipped scan-to-map distance of a good alignment (h)
MATCH_BAD = 0.075
FIELD_SPAN = 10  # neighbouring exploration frames whose walls join a reference frame's
STAGE_VERSIONS = {"frames": 7, "columns": 1, "odometry": 9, "loops": 9, "graph": 5, "consistent": 4}

# -- guidance
LOOKAHEAD = 1.2  # camera heights
LOOKAHEAD_MAX = 4.0  # aim this far along the route when the straight line there is clear
LOOKAHEADS = (4.0, 3.2, 2.5, 2.0, 1.5, 1.1, 0.8, 0.5)
# Half-width of the lane the robot needs (camera heights): the same for "can I drive straight
# to that point" and "is the wall ahead too close", or the two disagree and undo each other.
CLEAR_RADIUS = 0.32
GRID_EXT = 3.6  # the local plan covers this far around the robot (camera heights)
GRID_CELL = 0.08
GOAL_MIN_FRAMES = 2  # exploration frames that must agree on where the goal is
ROUTE_COMMIT = True  # keep the chosen route unless another is clearly better for a while

GREEN = (76, 209, 132)
ORANGE = (245, 177, 76)
BLUE = (108, 180, 255)
PURPLE = (178, 140, 255)
RED = (240, 90, 90)



# ---------------------------------------------------------------------------- helpers


def norm_action(names) -> str | None:
    """A set of move names as one canonical string ("FORWARD+LEFT"), opposites cancelled."""
    s = {n for n in names if n in MOVES}
    for a, b in (("FORWARD", "BACKWARD"), ("LEFT", "RIGHT")):
        if a in s and b in s:
            s -= {a, b}
    return "+".join(m for m in MOVES if m in s) or None


def reverse_action(action: str | None) -> str | None:
    return None if action is None else norm_action(OPPOSITE[a] for a in action.split("+"))


def to_sdk(action: str) -> Action:
    bits = Action.IDLE
    for name in action.split("+"):
        bits |= getattr(Action, name)
    return bits


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def find_intrinsics(camera) -> np.ndarray | None:
    """info.camera's 3x3 matrix, whatever the attribute is called."""
    for name in ("intrinsic_matrix", "K", "intrinsics", "matrix", "k", "camera_matrix", "intrinsic"):
        value = getattr(camera, name, None)
        if value is not None:
            arr = np.asarray(value, dtype=np.float64)
            if arr.shape == (3, 3):
                return arr
    for value in vars(camera).values() if hasattr(camera, "__dict__") else []:
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if arr.shape == (3, 3):
            return arr
    return None


# ---------------------------------------------------------------------------- vision


@dataclass
class Feat:
    pts: np.ndarray  # (n, 2) float32 pixel coordinates
    des: np.ndarray  # (n, 128) float32 RootSIFT


@dataclass
class Rel:
    """How view B sits relative to view A (both on the robot's plane, same camera height)."""

    n: int  # geometric inliers
    yaw: float  # deg; turn this far LEFT (+) from A's heading to face B's heading
    offset: float  # |A-B distance| / distance of the shared points (0: same spot)
    depth: float  # D_A / D_B over shared points (>1: A is farther from them); nan if unknown
    to_b: np.ndarray  # unit direction from A's camera to B's, A's frame (x right, z forward)
    span: float  # horizontal extent of the inliers, fraction of image width


class Vision:
    """Matching and two-view geometry specialised to this robot: it only yaws and slides on
    the floor, and its camera height never changes. That makes the essential matrix planar
    (4 entries, 3-point RANSAC) and makes tan(elevation) a per-point depth ratio, which
    pins down yaw and travel direction where the general 5-point solver is degenerate."""

    def __init__(self, K: np.ndarray = DEFAULT_K, width: int = WIDTH) -> None:
        self.sift = cv2.SIFT_create(nfeatures=N_FEATURES, contrastThreshold=SIFT_CONTRAST,
                                    edgeThreshold=SIFT_EDGE)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.rng = np.random.default_rng(0)
        self.set_camera(K, width)

    def set_camera(self, K: np.ndarray, width: int = WIDTH) -> None:
        self.K = np.asarray(K, np.float64)
        self.K_inv = np.linalg.inv(self.K)
        self.fx, self.fy = self.K[0, 0], self.K[1, 1]
        self.cx, self.cy = self.K[0, 2], self.K[1, 2]
        self.width = width

    def features(self, image: np.ndarray) -> Feat:
        """RootSIFT on a 2x upsampled image with a low contrast threshold: the maze textures
        are smooth and dark, and default SIFT finds too few repeatable points on them."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        big = cv2.resize(gray, None, fx=UPSAMPLE, fy=UPSAMPLE, interpolation=cv2.INTER_LINEAR)
        kps, des = self.sift.detectAndCompute(big, None)
        if des is None or len(kps) == 0:
            return Feat(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32))
        pts = np.array([k.pt for k in kps], np.float32)
        pts = (pts + 0.5) / UPSAMPLE - 0.5
        # SIFT repeats a keypoint once per dominant orientation: keep one per location
        _, keep = np.unique(np.round(pts, 1), axis=0, return_index=True)
        keep = np.sort(keep)
        des = np.sqrt(des / (des.sum(axis=1, keepdims=True) + 1e-7)).astype(np.float32)
        return Feat(pts[keep], des[keep])

    def angles(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Azimuth (rad, + right) and tan(elevation) (+ down) of each pixel's ray. A yaw shifts
        every azimuth by the same angle and leaves elevations alone; for a point at height Y
        and horizontal distance D, tan(elevation) = Y / D."""
        x = (pts[:, 0] - self.cx) / self.fx
        y = (pts[:, 1] - self.cy) / self.fy
        return np.arctan(x), y / np.sqrt(1.0 + x * x)

    def match(self, a: Feat, b: Feat, ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
        """Mutual nearest neighbours that also pass Lowe's ratio test."""
        if len(a.des) < 2 or len(b.des) < 2:
            return np.zeros(0, int), np.zeros(0, int)
        back = {m[0].queryIdx: m[0].trainIdx
                for m in self.matcher.knnMatch(b.des, a.des, k=1) if m}
        ia, ib = [], []
        for pair in self.matcher.knnMatch(a.des, b.des, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance and \
                    back.get(pair[0].trainIdx) == pair[0].queryIdx:
                ia.append(pair[0].queryIdx)
                ib.append(pair[0].trainIdx)
        return np.array(ia, int), np.array(ib, int)

    def _rays(self, pts: np.ndarray) -> np.ndarray:
        return np.c_[pts.astype(np.float64), np.ones(len(pts))] @ self.K_inv.T

    def _planar_ransac(self, p: np.ndarray, q: np.ndarray, iters: int = 200,
                       thresh_px: float = 2.0) -> np.ndarray:
        """Inliers of a planar essential matrix E = [[0,a,0],[b,0,d],[0,e,0]]."""
        n = len(p)
        M = np.stack([q[:, 0] * p[:, 1], q[:, 1] * p[:, 0], q[:, 1] * p[:, 2],
                      q[:, 2] * p[:, 1]], 1)

        def sampson(h):
            a, b, d, e = (h[:, i:i + 1] for i in range(4))
            den = ((a * p[:, 1]) ** 2 + (b * p[:, 0] + d * p[:, 2]) ** 2
                   + (b * q[:, 1]) ** 2 + (a * q[:, 0] + e * q[:, 2]) ** 2 + 1e-12)
            return (h @ M.T) ** 2 / den * self.fx * self.fx

        samples = np.stack([self.rng.choice(n, 3, replace=False) for _ in range(iters)])
        hyps = np.linalg.svd(M[samples])[2][:, -1, :]
        score = np.minimum(sampson(hyps), thresh_px**2).sum(1)
        best = hyps[int(np.argmin(score))]
        inl = sampson(best[None])[0] < thresh_px**2
        for _ in range(2):
            if inl.sum() < 4:
                break
            best = np.linalg.svd(M[inl])[2][-1]
            inl = sampson(best[None])[0] < thresh_px**2
        return inl

    def _planar_pose(self, az_a, te_a, az_b, te_b):
        """Yaw, travel direction and relative offset from the height constraint: with
        r = te_a / te_b = D_b / D_a, every point satisfies D_a (r u_b - R(yaw) u_a) = t, so the
        right yaw makes all vectors w = r u_b - R u_a parallel to one t (and same-signed)."""
        use = (np.abs(te_a) > 0.05) & (np.abs(te_b) > 0.05) & (np.sign(te_a) == np.sign(te_b))
        if use.sum() < 6:
            return None
        r = te_a[use] / te_b[use]
        ua = np.stack([np.sin(az_a[use]), np.cos(az_a[use])], 1)
        ub = np.stack([np.sin(az_b[use]), np.cos(az_b[use])], 1)
        s_px = 0.7 / self.fx
        sig = np.sqrt(s_px**2 + (r * s_px / np.abs(te_b[use])) ** 2
                      + (r * s_px / np.abs(te_a[use])) ** 2)

        def evaluate(alphas):
            c, s = np.cos(alphas)[:, None], np.sin(alphas)[:, None]
            wx = r * ub[:, 0] - (c * ua[:, 0] + s * ua[:, 1])
            wz = r * ub[:, 1] - (-s * ua[:, 0] + c * ua[:, 1])
            wt = np.broadcast_to(1.0 / sig**2, wx.shape).copy()
            for _ in range(4):  # robust principal direction (Cauchy-weighted)
                sxx = (wt * wx * wx).sum(1)
                szz = (wt * wz * wz).sum(1)
                sxz = (wt * wx * wz).sum(1)
                theta = 0.5 * np.arctan2(2 * sxz, sxx - szz)
                tx, tz = np.cos(theta)[:, None], np.sin(theta)[:, None]
                perp = (wx * tz - wz * tx) / sig
                wt = 1.0 / sig**2 / (1.0 + (perp / 2.0) ** 2)
            along = wx * tx + wz * tz
            sgn = np.sign(along) * (np.abs(along) > 3 * sig)
            major = np.sign(sgn.sum(1, keepdims=True) + 1e-9)
            cost = np.minimum(perp**2, 9.0).sum(1) + 9.0 * (sgn * major < 0).sum(1)
            return cost, perp, along, major[:, 0], tx[:, 0], tz[:, 0]

        coarse = np.radians(np.arange(-180.0, 180.0, 0.5))
        a0 = coarse[int(np.argmin(evaluate(coarse)[0]))]
        fine = a0 + np.radians(np.arange(-0.6, 0.61, 0.02))
        cost, perp, along, major, tx, tz = evaluate(fine)
        k = int(np.argmin(cost))
        yaw = float(fine[k])
        good = (np.abs(perp[k]) < 3.0) & ~((np.sign(along[k]) != major[k])
                                           & (np.abs(along[k]) > 3 * sig))
        offset = float(np.median(np.abs(along[k][good]))) if good.any() else 0.0
        t = np.array([tx[k], tz[k]]) * major[k]  # A's centre in B's frame (x, z)
        c, s = math.cos(yaw), math.sin(yaw)
        to_b = np.array([-(c * t[0] - s * t[1]), 0.0, -(s * t[0] + c * t[1])])
        if offset < 0.01:  # no measurable travel: the direction means nothing
            to_b = np.zeros(3)
        return yaw, to_b, offset

    def relate(self, a: Feat, b: Feat, min_inliers: int = 12, pose: bool = True) -> Rel | None:
        ia, ib = self.match(a, b)
        if len(ia) < max(8, min_inliers):
            return None
        inl = self._planar_ransac(self._rays(a.pts[ia]), self._rays(b.pts[ib]))
        n = int(inl.sum())
        if n < min_inliers:
            return None
        pa, pb = a.pts[ia[inl]], b.pts[ib[inl]]
        span = float(min(np.ptp(pa[:, 0]), np.ptp(pb[:, 0])) / self.width)
        if not pose:
            return Rel(n, 0.0, 0.0, float("nan"), np.zeros(3), span)
        az_a, te_a = self.angles(pa)
        az_b, te_b = self.angles(pb)
        ok = (np.abs(te_a) > 0.06) & (np.abs(te_b) > 0.06) & (np.sign(te_a) == np.sign(te_b))
        depth = float(np.median(te_b[ok] / te_a[ok])) if ok.sum() >= 6 else float("nan")
        solved = self._planar_pose(az_a, te_a, az_b, te_b)
        if solved is None:  # nearly everything on the horizon: treat as a pure turn
            shift = az_b - az_a
            yaw = float(np.median(shift))
            offset = float(np.median(np.abs(shift - yaw)))
            to_b = np.zeros(3)
        else:
            yaw, to_b, offset = solved
        return Rel(n, math.degrees(yaw), offset, depth, to_b, span)




class GlobalDescriptor:
    """RootSIFT -> VLAD (intra-normalised, power-normalised) -> PCA whitening -> L2."""

    def __init__(self, n_words: int = N_WORDS, dims: int = PCA_DIMS) -> None:
        self.n_words = n_words
        self.dims = dims
        self.centers: np.ndarray | None = None
        self.pca: PCA | None = None

    def fit(self, descriptors: list[np.ndarray]) -> np.ndarray:
        rng = np.random.default_rng(0)
        stacked = np.vstack([d for d in descriptors if len(d)])
        if len(stacked) > 300_000:
            stacked = stacked[rng.choice(len(stacked), 300_000, replace=False)]
        print(f"codebook: k-means (k={self.n_words}) on {len(stacked)} descriptors")
        km = MiniBatchKMeans(self.n_words, batch_size=10_000, n_init=3, random_state=0)
        self.centers = km.fit(stacked).cluster_centers_.astype(np.float32)
        raw = np.stack([self._vlad(d) for d in tqdm(descriptors, desc="VLAD")])
        dims = int(min(self.dims, len(raw) - 1, raw.shape[1]))
        self.pca = PCA(n_components=dims, whiten=True, random_state=0).fit(raw)
        return self._project(raw)

    def describe(self, des: np.ndarray) -> np.ndarray:
        return self._project(self._vlad(des)[None])[0]

    def _vlad(self, des: np.ndarray) -> np.ndarray:
        assert self.centers is not None
        out = np.zeros((self.n_words, 128), np.float32)
        if len(des):
            d2 = (des**2).sum(1)[:, None] - 2 * des @ self.centers.T + (self.centers**2).sum(1)
            words = np.argmin(d2, axis=1)
            np.add.at(out, words, des - self.centers[words])
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out /= np.maximum(norms, 1e-12)
        flat = out.ravel()
        flat = np.sign(flat) * np.sqrt(np.abs(flat))
        return flat / max(float(np.linalg.norm(flat)), 1e-12)

    def _project(self, raw: np.ndarray) -> np.ndarray:
        assert self.pca is not None
        z = self.pca.transform(raw).astype(np.float32)
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------- the index


@dataclass
class DBFrame:
    path: Path
    action: str | None  # the move recorded with this frame
    traj: int


def load_frames(data_dir: Path) -> list[DBFrame]:
    trajectories = sorted(
        (d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("traj_")),
        key=lambda d: int(d.name.split("_")[1]),
    )
    if not trajectories:
        raise FileNotFoundError(f"no traj_*/ directories under {data_dir}")
    frames: list[DBFrame] = []
    for index, directory in enumerate(trajectories):
        for record in json.loads((directory / "data_info.json").read_text()):
            action = record.get("action", [])
            if isinstance(action, str):
                action = [action]
            if [a for a in action if a not in ("IDLE", "WAIT")] or not action:
                # an IDLE record repeats the previous view: it adds a node and nothing else
                frames.append(DBFrame(directory / record["image"], norm_action(action), index))
    ticks = ticks_per_frame(frames)
    if ticks is not None and round(ticks) <= 2:
        stride = max(1, round(FRAME_TICKS / max(1, round(ticks))))
        thinned = thin_frames(frames, stride)
        print(f"exploration data: ~{ticks:.1f} ticks per frame; keeping every {stride}th frame "
              f"({len(thinned)} of {len(frames)})")
        frames = thinned
    return frames


# The map's windows count exploration frames (TEMPORAL_EXCLUDE, FIELD_SPAN, the route and
# watchdog windows, the loop-closure bundles), and they were tuned on drives recorded at five
# ticks per frame. A drive recorded at one tick per frame makes each of them cover a fifth of
# the ground: such data is thinned back to about this spacing.
FRAME_TICKS = 5


def ticks_per_frame(frames: list[DBFrame], f: float = DEFAULT_K[0, 0], max_pairs: int = 150):
    """Ticks between consecutive exploration frames, from the drive's own turns: a pure turn
    slides the view sideways by about f * tan(angle), and one tick turns TICK_DEG."""
    pairs = [(a, b) for a, b in zip(frames, frames[1:])
             if a.traj == b.traj and a.action == b.action and b.action in ("LEFT", "RIGHT")]
    if len(pairs) < 20:
        return None
    deg = []
    for a, b in pairs[::max(1, len(pairs) // max_pairs)]:
        ia = cv2.imread(str(a.path), cv2.IMREAD_GRAYSCALE)
        ib = cv2.imread(str(b.path), cv2.IMREAD_GRAYSCALE)
        if ia is None or ib is None or ia.shape != ib.shape:
            continue
        win = cv2.createHanningWindow(ia.shape[::-1], cv2.CV_32F)
        (dx, _), _ = cv2.phaseCorrelate(ia.astype(np.float32), ib.astype(np.float32), win)
        deg.append(math.degrees(math.atan(abs(dx) / f)))
    return float(np.median(deg)) / TICK_DEG if deg else None


def thin_frames(frames: list[DBFrame], stride: int) -> list[DBFrame]:
    """Every stride-th frame of each drive (and its last). A kept frame's move is the move of
    every frame since the previous kept one, or None where the drive changed moves in between,
    so the checks that read moves (pure turns, straight drives) only see pure ones."""
    out: list[DBFrame] = []
    start = 0
    while start < len(frames):
        end = start
        while end + 1 < len(frames) and frames[end + 1].traj == frames[start].traj:
            end += 1
        keep = list(range(start, end + 1, stride))
        if keep[-1] != end:
            keep.append(end)
        out.append(frames[start])
        for a, b in zip(keep, keep[1:]):
            moves = {frames[k].action for k in range(a + 1, b + 1)}
            out.append(DBFrame(frames[b].path, moves.pop() if len(moves) == 1 else None,
                               frames[b].traj))
        start = end + 1
    return out






# ---------------------------------------------------------------------------- the range scanner


def wrap_rad(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def axes(th: float) -> tuple[np.ndarray, np.ndarray]:
    """World directions of the robot's right and forward axes at heading th (rad, + left)."""
    return np.array([math.sin(th), -math.cos(th)]), np.array([math.cos(th), math.sin(th)])


def to_world(pose, pts: np.ndarray) -> np.ndarray:
    r, f = axes(pose[2])
    return np.asarray(pose[:2]) + pts[:, :1] * r + pts[:, 1:2] * f


def compose(pose, rel):
    """rel = (right, forward, dtheta) in pose's frame -> world pose."""
    r, f = axes(pose[2])
    p = np.asarray(pose[:2]) + rel[0] * r + rel[1] * f
    return (float(p[0]), float(p[1]), float(pose[2] + rel[2]))


def relative(p, q):
    r, f = axes(p[2])
    d = np.asarray(q[:2]) - np.asarray(p[:2])
    return np.array([d @ r, d @ f, wrap_rad(q[2] - p[2])])


def in_frame(pts: np.ndarray, dx: float, dz: float, dth: float) -> np.ndarray:
    """Scan points of a robot at (dx right, dz forward, turned dth left) in this frame."""
    c, s = math.cos(dth), math.sin(dth)
    x = dx + pts[:, 0] * c - pts[:, 1] * s
    z = dz + pts[:, 0] * s + pts[:, 1] * c
    return np.stack([x, z], 1)


class Scanner:
    """A range scan from one image. The floor is drawn in a couple of flat colours and the sky
    in white; the camera is level at a fixed height h. In each column the lowest non-floor
    pixel is the foot of the nearest wall: its depth is f*h/(row - cy). When the foot is below
    the image, the wall's top edge gives it instead: (H_wall - h)*f/(cy - row)."""

    def __init__(self, K: np.ndarray = DEFAULT_K) -> None:
        self.floor = np.array([[219, 181, 157], [232, 232, 232]], np.int16)
        self.top_ratio = 0.425  # (wall height - camera height) / camera height
        self.set_camera(K)
        self.cy = float(self.K[1, 2]) - 0.5

    def set_camera(self, K: np.ndarray) -> None:
        self.K = np.asarray(K, np.float64)
        self.f = float(self.K[0, 0])
        self.cx = float(self.K[0, 2])
        self.cy = float(self.K[1, 2]) - 0.5

    def calibrate(self, images: list[np.ndarray]) -> dict:
        """Floor colours, the horizon row and the wall-height ratio, from the data itself."""
        rows = np.vstack([im[-12:].reshape(-1, 3) for im in images]).astype(np.int32)
        q = (rows // 8)
        keys, counts = np.unique(q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2], return_counts=True)
        colours = []
        for k in keys[np.argsort(-counts)][:4]:
            sel = (q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]) == k
            if sel.mean() > 0.08:
                colours.append(np.median(rows[sel], axis=0))
        if colours:
            self.floor = np.array(colours, np.int16)
        B, T = [], []
        for im in images:
            b, t = self.rows(im)
            ok = (b > self.cy + 6) & (b < im.shape[0] - 2) & (t > 2) & (t < self.cy - 6)
            B.append(b[ok]); T.append(t[ok])
        B = np.concatenate(B).astype(float); T = np.concatenate(T).astype(float)
        if len(B) > 500:
            A = np.c_[B, np.ones_like(B)]
            keep = np.ones(len(B), bool)
            for _ in range(4):
                c = np.linalg.lstsq(A[keep], T[keep], rcond=None)[0]
                r = T - A @ c
                s = 1.5 * np.median(np.abs(r[keep])) + 0.5
                keep = np.abs(r) < 3 * s
            k = -c[0]
            if 0.05 < k < 3.0:
                self.top_ratio = float(k)
                cy = c[1] / (1 + k)
                if abs(cy - self.cy) < 6:
                    self.cy = float(cy)
        info = {"floor": self.floor.tolist(), "cy": self.cy, "top_ratio": self.top_ratio}
        print(f"scanner: floor colours {info['floor']}, horizon row {self.cy:.1f}, "
              f"wall/camera height {1 + self.top_ratio:.2f}")
        return info

    def load(self, info: dict) -> None:
        self.floor = np.array(info["floor"], np.int16)
        self.cy = float(info["cy"])
        self.top_ratio = float(info["top_ratio"])

    def rows(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H = img.shape[0]
        im = img.astype(np.int16)
        floor = np.zeros(img.shape[:2], bool)
        for c in self.floor:
            floor |= np.abs(im - c).max(2) <= 16
        nf = ~floor
        # seams between floor tiles are blended colours: a wall is >= 5 non-floor rows
        nf = cv2.erode(nf.astype(np.uint8), np.ones((5, 1), np.uint8), anchor=(0, 4),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        nf[: int(self.cy) + 1] = True
        bottom = H - 1 - np.argmax(nf[::-1], axis=0)
        ns = im.min(2) < 247
        ns[int(self.cy):] = True
        top = np.argmax(ns, axis=0)
        return bottom, top

    def camera_height(self, img: np.ndarray) -> float | None:
        """The height of the camera that took img, in the robot camera's heights. In a column
        that shows both the wall's foot and top, (cy - top) / (foot - cy) = (H_wall - h) / h,
        whatever the wall's distance; the median over the columns gives h. The goal photos
        are not always taken at the robot's camera height."""
        H = img.shape[0]
        b, t = self.rows(img)
        b = b.astype(np.float64)
        t = t.astype(np.float64)
        ok = (b > self.cy + 4) & (b < H - 2) & (t > 1) & (t < self.cy - 4)
        if ok.sum() < 20:
            return None
        q = float(np.median((self.cy - t[ok]) / (b[ok] - self.cy)))
        return (1.0 + self.top_ratio) / (1.0 + q)

    def relevel(self, img: np.ndarray, s: float) -> np.ndarray:
        """img as the robot's camera would see it from the same spot, when img was taken at s
        robot-camera heights. The walls are vertical planes, so a change of camera height only
        slides each column's wall up or down, by (1 - s) / s * (foot row - cy) pixels."""
        H, W = img.shape[:2]
        b, t = self.rows(img)
        b = b.astype(np.float64)
        t = t.astype(np.float64)
        shift = np.full(W, np.nan)
        okb = (b > self.cy + 2) & (b < H - 1)
        shift[okb] = (1.0 - s) / s * (b[okb] - self.cy)
        okt = ~okb & (t > 0) & (t < self.cy - 2)
        shift[okt] = (1.0 - s) * (self.cy - t[okt]) / (1.0 + self.top_ratio - s)
        v = np.flatnonzero(np.isfinite(shift))
        shift = np.interp(np.arange(W), v, shift[v]) if len(v) else np.zeros(W)
        my = (np.arange(H, dtype=np.float32)[:, None] - shift[None, :].astype(np.float32))
        mx = np.broadcast_to(np.arange(W, dtype=np.float32)[None, :], (H, W)).copy()
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def columns(self, img: np.ndarray) -> dict:
        """Per image column: depth z of the visible wall (inf if none), its 1-pixel error, and
        the wall's top and bottom rows (a feature between them lies on that wall)."""
        H, W = img.shape[:2]
        b, t = self.rows(img)
        zb = np.where(b > self.cy + 2, self.f / np.maximum(b - self.cy, 1e-3), np.inf)
        zt = np.where(t < self.cy - 2, self.top_ratio * self.f / np.maximum(self.cy - t, 1e-3),
                      np.inf)
        clipped = b >= H - 1
        z = np.where(clipped, zt, zb)
        sig = np.where(clipped, z * z / (self.top_ratio * self.f), z * z / self.f) + 0.01
        ok = np.isfinite(z) & (z < MAX_RANGE) & (z > 0.05)
        zz = np.where(np.isfinite(z), z, 1e3)
        jump = np.abs(np.diff(zz, prepend=zz[0])) + np.abs(np.diff(zz, append=zz[-1]))
        ok &= jump < 0.15 * zz + 0.05  # columns at a depth edge are ambiguous
        z = np.where(ok, z, np.inf)
        return {"z": z.astype(np.float32), "sig": sig.astype(np.float32),
                "top": t.astype(np.int16), "bottom": b.astype(np.int16)}

    def points(self, cols: dict, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        z = cols["z"].astype(np.float64)
        u = np.arange(len(z), dtype=np.float64)
        ok = np.isfinite(z)
        if step > 1:
            ok &= (np.arange(len(z)) % step) == 0
        z, u = z[ok], u[ok]
        pts = np.stack([(u - self.cx) / self.f * z, z], 1)
        return pts.astype(np.float32), cols["sig"][ok].astype(np.float32)

    def scan(self, img: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """(n, 2) points (x right, z forward) in camera heights, and their 1-pixel depth error."""
        if img is None or img.ndim != 3:
            return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
        return self.points(self.columns(img), step)

    def feature_points(self, pts: np.ndarray, cols: dict) -> tuple[np.ndarray, np.ndarray]:
        """Floor-plane position of image features from the depth of their column's wall."""
        u = np.clip(np.round(pts[:, 0]).astype(int), 0, len(cols["z"]) - 1)
        v = pts[:, 1]
        z = cols["z"][u].astype(np.float64)
        ok = np.isfinite(z) & (v >= cols["top"][u] - 1) & (v <= cols["bottom"][u] + 1)
        z = np.where(ok, z, 0.0)
        P = np.stack([(pts[:, 0] - self.cx) / self.f * z, z], 1)
        return P, ok


def rigid_2d(A: np.ndarray, B: np.ndarray, w: np.ndarray | None = None):
    """R, t minimising sum w |A - (R B + t)|^2 (2-D)."""
    w = np.ones(len(A)) if w is None else w
    ma = (A * w[:, None]).sum(0) / w.sum()
    mb = (B * w[:, None]).sum(0) / w.sum()
    H = ((B - mb) * w[:, None]).T @ (A - ma)
    th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s], [s, c]])
    return th, ma - R @ mb


def relate_metric(vision, fa, ca: dict, fb, cb: dict, scanner, min_inliers: int = 10,
                  rng=None):
    """Where frame B's robot stands in frame A's (dx right, dz forward, dth left): matched
    RootSIFT features placed on the floor plane by their column's wall depth, then a 2-point
    RANSAC rigid fit. Texture identity makes it immune to the maze's repetitive geometry.
    Returns (n_inliers, (dx, dz, dth), rms) or None."""
    ia, ib = vision.match(fa, fb)
    if len(ia) < min_inliers:
        return None
    Pa, oka = scanner.feature_points(fa.pts[ia], ca)
    Pb, okb = scanner.feature_points(fb.pts[ib], cb)
    ok = oka & okb
    Pa, Pb = Pa[ok], Pb[ok]
    n = len(Pa)
    if n < min_inliers:
        return None
    tol = 0.06 + 0.04 * np.maximum(Pa[:, 1], Pb[:, 1])
    rng = rng or np.random.default_rng(0)
    best_inl, best = None, -1
    pairs = rng.integers(0, n, (300, 2))
    for i, j in pairs:
        if i == j or np.linalg.norm(Pb[i] - Pb[j]) < 0.3:
            continue
        th, t = rigid_2d(Pa[[i, j]], Pb[[i, j]])
        c, s = math.cos(th), math.sin(th)
        pred = Pb @ np.array([[c, s], [-s, c]]) + t
        inl = np.linalg.norm(Pa - pred, axis=1) < tol
        k = int(inl.sum())
        if k > best:
            best, best_inl = k, inl
    if best < min_inliers:
        return None
    inl = best_inl
    for _ in range(3):
        w = 1.0 / (0.02 + 0.02 * Pa[inl, 1] ** 2)
        th, t = rigid_2d(Pa[inl], Pb[inl], w)
        c, s = math.cos(th), math.sin(th)
        res = np.linalg.norm(Pa - (Pb @ np.array([[c, s], [-s, c]]) + t), axis=1)
        inl = res < tol
        if inl.sum() < min_inliers:
            return None
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))
    # how far the matched features reach along the walls (10th..90th percentile on the main
    # axis): one repeated wall panel cannot fake a wide spread
    P = Pa[inl]
    if len(P) > 3:
        c = P - P.mean(0)
        axis = np.linalg.eigh(c.T @ c)[1][:, -1]
        proj = c @ axis
        span = float(np.percentile(proj, 90) - np.percentile(proj, 10))
    else:
        span = 0.0
    return int(inl.sum()), (float(t[0]), float(t[1]), float(th)), rms, span


class LocalField:
    """Distance field of one scan in its own frame, for scan-to-scan alignment."""

    RES = 0.02
    EXT = 6.0

    def __init__(self, pts: np.ndarray, cap: float = 0.3) -> None:
        n = int(2 * self.EXT / self.RES)
        free = np.ones((n, n), bool)
        ij = np.floor((pts + self.EXT) / self.RES).astype(int)
        ok = (ij >= 0).all(1) & (ij < n).all(1)
        free[ij[ok, 1], ij[ok, 0]] = False
        self.d = np.minimum(ndimage.distance_transform_edt(free) * self.RES, cap).astype(np.float32)

    def lookup(self, P: np.ndarray) -> np.ndarray:
        n = self.d.shape[0]
        ij = np.clip(np.floor((P + self.EXT) / self.RES).astype(int), 0, n - 1)
        return self.d[ij[..., 1], ij[..., 0]]


def correlate(lookup, pts, sig, pose0, yaws_deg, trans, step, cap=0.15, frame=False,
              refine=True, prior=(0.0, 0.0)):
    """Correlative scan matching: the pose near pose0 whose transformed scan sits closest to
    the walls in `lookup`. frame=True: pose0/pose are (dx, dz, dth) in the reference scan's
    frame; otherwise world poses (x, y, th). prior = (per h^2, per rad^2) pulls the result
    towards pose0 where the walls leave it free (a straight corridor says nothing about how
    far along it you are). Returns (cost, pose), cost without the prior."""
    if len(pts) < 15:
        return (np.inf, pose0)
    w = 1.0 / (sig + 0.02)
    ws = float(w.sum())
    best = [np.inf, pose0, np.inf]
    p0 = np.array(pose0[:2], float)
    th_0 = float(pose0[2])

    def place(th, center, offsets):
        if frame:
            q = in_frame(pts, 0.0, 0.0, th)
        else:
            r, f = axes(th)
            q = pts[:, :1] * r + pts[:, 1:2] * f
        return (center + q)[None] + offsets[:, None, :]

    def search(center, th0, yaw_list, g):
        GX, GY = np.meshgrid(g, g)
        offsets = np.stack([GX.ravel(), GY.ravel()], 1)
        pen_t = prior[0] * (((center + offsets) - p0) ** 2).sum(1) if prior[0] else 0.0
        for yd in yaw_list:
            th = th0 + math.radians(yd)
            cost = (np.minimum(lookup(place(th, center, offsets)), cap) * w).sum(1) / ws
            total = cost + pen_t + prior[1] * (th - th_0) ** 2
            k = int(np.argmin(total))
            if total[k] < best[2]:
                best[0] = float(cost[k])
                best[2] = float(total[k])
                best[1] = (float(center[0] + offsets[k, 0]), float(center[1] + offsets[k, 1]), th)

    c0 = np.array(pose0[:2], float)
    search(c0, pose0[2], yaws_deg, np.arange(-trans, trans + 1e-9, step))
    if refine:
        ystep = float(np.median(np.diff(yaws_deg))) if len(yaws_deg) > 1 else 1.0
        for st, ys in ((step / 3, ystep / 2), (step / 9, ystep / 5)):
            p = best[1]
            search(np.array(p[:2]), p[2], np.arange(-2, 3) * ys, np.arange(-4, 5) * st)
    return best[0], best[1]


def align_scans(pa, pb, sig_b, yaw_deg=None, yaw_win=4.0, trans=1.0, step=0.04, field=None):
    """Pose of scan b's robot in scan a's frame: (cost, (dx, dz, dth_rad))."""
    field = field or LocalField(pa)
    yaws = (np.arange(-50.0, 50.1, 2.0) if yaw_deg is None
            else yaw_deg + np.arange(-yaw_win, yaw_win + 1e-9, 1.0))
    return correlate(field.lookup, pb, sig_b, (0.0, 0.0, 0.0), yaws, trans, step, frame=True)


def fcompose(a, b):
    """Frame-relative poses (dx right, dz forward, dth left): b given in a's frame, a in some
    frame F -> b in F."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def finv(a):
    """The inverse frame-relative pose: where F sits in a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-(c * a[0] + s * a[1]), -(-s * a[0] + c * a[1]), -a[2])




class Index:
    """Everything built from the exploration data, cached stage by stage."""

    def __init__(self, data_dir: Path, vision: Vision, scanner: Scanner, cache_dir: Path) -> None:
        self.frames = load_frames(data_dir)
        n = len(self.frames)
        self.n = n
        cache_dir.mkdir(parents=True, exist_ok=True)
        paths = [str(f.path) for f in self.frames]
        self.traj = np.array([f.traj for f in self.frames])

        def cached(stage, build):
            file = cache_dir / f"{stage}_v{STAGE_VERSIONS[stage]}_{n}.pkl"
            if file.exists():
                try:
                    state = pickle.loads(file.read_bytes())
                    if state.get("paths") == paths:
                        self.__dict__.update(state["data"])
                        return
                except Exception:
                    pass
            t0 = time.time()
            data = build()
            self.__dict__.update(data)
            file.write_bytes(pickle.dumps({"paths": paths, "data": data}))
            print(f"  ({stage}: {time.time() - t0:.0f} s, cached)")

        cached("frames", lambda: self._extract(vision, scanner))
        scanner.load(self.scanner_info)
        cached("columns", lambda: self._columns(scanner))
        cached("odometry", lambda: self._odometry(vision, scanner))
        cached("loops", lambda: self._loops(vision, scanner))
        cached("graph", lambda: self._build_graph(vision, scanner))
        cached("consistent", self._consistent_loops)

    # -- per frame

    def _extract(self, vision: Vision, scanner: Scanner) -> dict:
        sample = [cv2.imread(str(self.frames[i].path))
                  for i in np.linspace(0, self.n - 1, min(self.n, 120)).astype(int)]
        info = scanner.calibrate([im for im in sample if im is not None])
        feats, scans, sigs, manh = [], [], [], []
        for f in tqdm(self.frames, desc="features + scans"):
            image = cv2.imread(str(f.path))
            if image is None:
                feats.append(Feat(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)))
                scans.append(np.zeros((0, 2), np.float32)); sigs.append(np.zeros(0, np.float32))
                manh.append(None)
                continue
            feats.append(vision.features(image))
            pts, sig = scanner.scan(image)
            scans.append(pts); sigs.append(sig)
        gdesc = GlobalDescriptor()
        G = gdesc.fit([f.des for f in feats])
        return {"pts": [f.pts for f in feats],
                "des": [np.round(f.des * 255).astype(np.uint8) for f in feats],
                "gdesc": gdesc, "G": G, "scans": scans, "sigs": sigs, "manh": manh,
                "scanner_info": info}

    def feat(self, i: int) -> Feat:
        return Feat(self.pts[i], self.des[i].astype(np.float32) / 255.0)

    def _columns(self, scanner: Scanner) -> dict:
        cols = []
        for f in tqdm(self.frames, desc="wall depths"):
            image = cv2.imread(str(f.path))
            cols.append(scanner.columns(image) if image is not None else
                        {"z": np.full(WIDTH, np.inf, np.float32), "sig": np.ones(WIDTH, np.float32),
                         "top": np.zeros(WIDTH, np.int16), "bottom": np.zeros(WIDTH, np.int16)})
        return {"cols": cols}

    # -- frame to frame

    def _odometry(self, vision: Vision, scanner: Scanner) -> dict:
        odo: dict[int, list] = {}  # i -> candidates (cost, (dx, dz, dth), kind, n) for i -> i+1
        for i in tqdm(range(self.n - 1), desc="odometry"):
            if self.traj[i] != self.traj[i + 1]:
                continue
            odo[i] = self._relate(vision, scanner, i, i + 1, free=True)
        return {"odo": odo}

    def _relate(self, vision: Vision, scanner: Scanner, i: int, j: int, free: bool,
                min_inliers: int = 10) -> list:
        """Where frame j's robot stands in frame i's: SIFT features placed on the floor by their
        wall's depth give a metric 2-point RANSAC fit, polished by scan alignment. Without
        enough features (and if free=True), a free scan alignment is the fallback."""
        pa, pb, sb = self.scans[i], self.scans[j], self.sigs[j]
        cands = []
        if len(pa) < 15 or len(pb) < 15:
            return cands
        field = LocalField(pa)
        m = relate_metric(vision, self.feat(i), self.cols[i], self.feat(j), self.cols[j],
                          scanner, min_inliers=min_inliers)
        if m is not None:
            n_inl, rel, rms, spread = m
            cost, pose = correlate(field.lookup, pb, sb, rel, np.arange(-2.0, 2.01, 1.0), 0.12,
                                   0.03, frame=True)
            moved = math.hypot(pose[0] - rel[0], pose[1] - rel[1])
            if moved > 0.1 or abs(pose[2] - rel[2]) > math.radians(2.5):
                pose = rel  # the polish slid along an ambiguous wall: keep the feature fit
            cands.append((cost, tuple(pose), "metric", n_inl))
        if free and (m is None or cands[0][0] > MATCH_GOOD):
            cost, pose = align_scans(pa, pb, sb, None, trans=1.0, step=0.08, field=field)
            cands.append((cost, tuple(pose), "free", 0))
        return cands

    @staticmethod
    def pick(cands: list):
        """The feature fit, unless it is weak and a free scan alignment fits clearly better."""
        if not cands:
            return None
        metric = [c for c in cands if c[2] == "metric"]
        free = [c for c in cands if c[2] == "free"]
        if metric and (not free or metric[0][3] >= 20 or metric[0][0] <= 1.3 * free[0][0]):
            return metric[0]
        return free[0]

    # -- loop closures

    def _loops(self, vision: Vision, scanner: Scanner) -> dict:
        n = self.n
        sim = self.G @ self.G.T
        idx = np.arange(n)
        pairs = set()
        k = min(LOOP_CANDIDATES, n - 1)
        for i in range(n):
            row = sim[i].copy()
            row[(self.traj == self.traj[i]) & (np.abs(idx - i) <= TEMPORAL_EXCLUDE)] = -np.inf
            for j in np.argpartition(-row, k)[:k]:
                if np.isfinite(row[j]):
                    pairs.add((min(i, int(j)), max(i, int(j))))
        # every drive starts from the same place: link the first frames
        firsts = [int(np.flatnonzero(self.traj == t)[0]) for t in np.unique(self.traj)]
        for a in firsts[1:]:
            pairs.add((firsts[0], a))
        loops = []
        for i, j in tqdm(sorted(pairs), desc="loop closures"):
            cands = self._relate(vision, scanner, i, j, free=False, min_inliers=LOOP_MIN_INLIERS)
            if cands and cands[0][0] < MATCH_GOOD:
                cost, m, kind, n_inl = cands[0]
                loops.append((i, j, m, cost, n_inl))
        print(f"loop closures: {len(loops)} of {len(pairs)} candidate pairs")
        return {"loops": loops}

    # -- the map

    def _consistent_loops(self, window: int = 15, min_bundle: int = 3) -> dict:
        """Drop loop closures the rest of the graph contradicts. Look-alike walls can fool
        several neighbouring frames at once, so closures are first grouped into bundles (nearby
        frames on both drives, consistent with each other through odometry). For each bundle,
        the best other way through the graph between its two ends must land where the bundle
        says, within 1 h + 10 % of that way's length. The worst offender goes first, then
        the rest are checked again: one wrong bundle can make a right one look wrong. Bundles
        of fewer than three closures are dropped when the graph joins their ends anyway."""
        E = dict(self.edges)
        n = self.n
        loops = [(u, v, T) for (u, v), (T, c, kind) in E.items() if kind == "loop" and u < v]

        def chain(i, j):
            T, step = (0.0, 0.0, 0.0), (1 if j >= i else -1)
            for k in range(i, j, step):
                e = E.get((k, k + step))
                if e is None or e[2] != "drive":
                    return None
                T = fcompose(T, e[0])
            return T

        parent = list(range(len(loops)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        by_u: dict[int, list[int]] = {}
        for k, (u, v, T) in enumerate(loops):
            by_u.setdefault(u, []).append(k)
        for k, (u, v, T) in enumerate(loops):
            for du in range(window + 1):
                for k2 in by_u.get(u + du, []):
                    u2, v2, T2 = loops[k2]
                    if k2 == k or abs(v2 - v) > window:
                        continue
                    a, b = chain(u, u2), chain(v, v2)
                    if a is None or b is None:
                        continue
                    p = fcompose(fcompose(finv(a), T), b)
                    if math.hypot(p[0] - T2[0], p[1] - T2[1]) < 0.3:
                        parent[find(k)] = find(k2)
        bundles: dict[int, list[int]] = {}
        for k in range(len(loops)):
            bundles.setdefault(find(k), []).append(k)

        dropped_bundles, dropped, dropped_small = 0, 0, 0

        def graph_without(members):
            keys = list(E)
            pos = {key: i for i, key in enumerate(keys)}
            w = np.array([math.hypot(E[k][0][0], E[k][0][1]) + 0.3
                          + (3.0 if E[k][2] == "drive?" else 0.0) for k in keys])
            mask = np.ones(len(keys), bool)
            for k in members:
                u, v, _ = loops[k]
                mask[pos[(u, v)]] = mask[pos[(v, u)]] = False
            rows = np.array([k[0] for k in keys])[mask]
            cols = np.array([k[1] for k in keys])[mask]
            return sparse.csr_matrix((w[mask], (rows, cols)), shape=(n, n))

        def drop(b):
            for k in bundles.pop(b):
                u, v, _ = loops[k]
                E.pop((u, v), None)
                E.pop((v, u), None)

        # 1. lone closures the graph does not need: a true revisit is seen from many frames in
        #    a row, a look-alike often from one or two
        for b in [b for b, m in bundles.items() if len(m) < min_bundle]:
            u, v, _ = loops[bundles[b][0]]
            dist = dijkstra(graph_without(bundles[b]), indices=u, limit=np.inf)
            if np.isfinite(dist[v]):
                dropped_small += len(bundles[b])
                drop(b)
        # 2. bundles the rest of the graph contradicts, worst first
        for _ in range(50):
            worst = None
            for b, members in bundles.items():
                u, v, T = loops[members[len(members) // 2]]
                dist, pred = dijkstra(graph_without(members), indices=u, return_predecessors=True)
                if not np.isfinite(dist[v]):
                    continue  # nothing else joins these places: cannot check, keep
                A, length, x = (0.0, 0.0, 0.0), 0.0, v
                path = [v]
                while x != u:
                    x = int(pred[x])
                    path.append(x)
                for p, q in zip(path[::-1], path[-2::-1]):
                    A = fcompose(A, E[(p, q)][0])
                    length += math.hypot(E[(p, q)][0][0], E[(p, q)][0][1])
                ratio = math.hypot(A[0] - T[0], A[1] - T[1]) / (1.0 + 0.1 * length)
                if ratio > 1.0 and (worst is None or ratio > worst[0]):
                    worst = (ratio, b)
            if worst is None:
                break
            dropped += len(bundles[worst[1]])
            drop(worst[1])
            dropped_bundles += 1
        print(f"graph: dropped {dropped_small} lone loop closure(s) and {dropped} in "
              f"{dropped_bundles} group(s) the rest of the graph contradicts "
              f"({len(bundles)} groups kept)")
        return {"edges": E, "n_dropped": dropped + dropped_small}

    def _build_graph(self, vision: Vision, scanner: Scanner) -> dict:
        """Edges between frames, each carrying where the next frame stands in this one's frame.
        Only local geometry is trusted: no global map is needed to drive by these."""
        n = self.n
        edges: dict[tuple[int, int], tuple] = {}

        def add(u, v, T, kind):
            cost = math.hypot(T[0], T[1]) / 0.11 + 0.5 * abs(math.degrees(wrap_rad(T[2]))) / TICK_DEG
            if (u, v) not in edges or cost < edges[(u, v)][1]:
                edges[(u, v)] = (T, cost, kind)
                Ti = finv(T)
                edges[(v, u)] = (Ti, cost, kind)

        straight, turning = [], []
        for i, cands in self.odo.items():
            best = self.pick(cands)
            if best is None or not np.isfinite(best[0]) or best[0] > 2 * MATCH_BAD:
                # consecutive frames are a few ticks apart whatever the fit says: keep the
                # drive connected, priced as uncertain
                add(i, i + 1, (0.0, 0.0, 0.0), "drive?")
                continue
            add(i, i + 1, best[1], "drive")
            if best[0] < MATCH_GOOD:
                d = math.hypot(best[1][0], best[1][1])
                deg = abs(math.degrees(best[1][2]))
                label = self.frames[i + 1].action or ""
                if label == "FORWARD" and deg < 5:
                    straight.append(d)
                elif label in ("LEFT", "RIGHT") and d < 0.08:
                    turning.append(deg)
        # Loop closures are where look-alikes hide: the same wall texture can appear twice in
        # the maze. A true closure (1) has its matched features spread over more than one wall
        # panel, and (2) still holds from where the robot stood a little earlier and later on
        # either drive (moved >= 0.6 h or turned >= 35 deg, so it sees other walls): fits from
        # there must land where odometry + closure predict, at least twice.
        def far_neighbours(i):
            out = []
            for d in (1, -1):
                p, k = (0.0, 0.0, 0.0), i
                for _ in range(15):
                    e = edges.get((k, k + d))
                    if e is None or edges[(k, k + d)][2] == "drive?":
                        break
                    p = fcompose(p, e[0])
                    k += d
                    if math.hypot(p[0], p[1]) >= 0.6 or abs(p[2]) >= math.radians(35):
                        out.append((k, p))
                        break
            return out

        def agrees(r, pred):
            return r is not None and math.hypot(r[1][0] - pred[0], r[1][1] - pred[1]) < 0.2 \
                and abs(wrap_rad(r[1][2] - pred[2])) < math.radians(5)

        kept = 0
        for i, j, m, cost, n_inl in tqdm(self.loops, desc="check loop closures"):
            r0 = relate_metric(vision, self.feat(i), self.cols[i], self.feat(j), self.cols[j],
                               scanner, min_inliers=LOOP_MIN_INLIERS)
            if r0 is None or r0[3] < LOOP_MIN_SPREAD:
                continue
            m = r0[1]
            votes = 0
            for a, pa in far_neighbours(i):
                r = relate_metric(vision, self.feat(a), self.cols[a], self.feat(j), self.cols[j],
                                  scanner, min_inliers=10)
                votes += agrees(r, fcompose(finv(pa), m))
            for b, pb in far_neighbours(j):
                if votes >= 2:
                    break
                r = relate_metric(vision, self.feat(i), self.cols[i], self.feat(b), self.cols[b],
                                  scanner, min_inliers=10)
                votes += agrees(r, fcompose(m, pb))
            if votes >= 2:
                add(i, j, m, "loop")
                kept += 1
        if len(straight) > 10 and len(turning) > 10:
            ticks_per_record = max(1.0, float(np.median(turning)) / TICK_DEG)
            d_tick = float(np.median(straight)) / ticks_per_record
        else:
            d_tick = 0.11
        d_tick = float(np.clip(d_tick, 0.03, 0.4))
        # re-price the edges with the measured tick length
        for key, (T, c, kind) in list(edges.items()):
            cost = math.hypot(T[0], T[1]) / d_tick + 0.5 * abs(math.degrees(wrap_rad(T[2]))) / TICK_DEG
            edges[key] = (T, cost + (8.0 if kind == "drive?" else 0.0), kind)
        print(f"graph: {n} frames, {len(edges) // 2} edges, {kept} of {len(self.loops)} loop "
              f"closures pass the neighbour check; {d_tick:.3f} h per forward tick")
        return {"edges": edges, "d_tick": d_tick, "n_loops": kept}




# ---------------------------------------------------------------------------- the agent


class NavCore(Agent):
    def __init__(self, data_dir: Path, cache_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.vision = Vision()
        self.scanner = Scanner()
        cache_dir = cache_dir or Path("cache") / f"nav-{self.data_dir.name}"
        self.index = Index(self.data_dir, self.vision, self.scanner, cache_dir)
        idx = self.index
        self.n = idx.n
        self.d_tick0 = idx.d_tick
        self.firsts = [int(np.flatnonzero(idx.traj == t)[0]) for t in np.unique(idx.traj)]
        self._repair_map()
        self.adj: list[list[int]] = [[] for _ in range(self.n)]
        for (u, v) in idx.edges:
            self.adj[u].append(v)
        self._fields: dict[int, LocalField] = {}
        self._walls_cache: dict[int, np.ndarray] = {}
        self._reset_session()

    def _repair_map(self) -> None:
        """Two fixes to the map from the drives' own records (in memory; the cache is kept).

        1. Turns on the spot: where a drive was turning the same way before and after a frame,
           the link between them is a pure turn of the usual size. Scan matching sometimes
           fits such a pair with a made-up move and a turn the wrong way; tracking across that
           link then loses the heading.
        2. Out and back: a drive that goes into a dead end and comes back passes the same spot
           twice facing opposite ways. Those views do not match, so nothing joins them, and
           the cheapest route drives the dead end in and out. Odometry along one drive is
           accurate over a few dozen frames: join the two passes where it says they meet."""
        idx = self.index
        E = idx.edges
        label = [f.action for f in idx.frames]

        def pure(i, name):  # the drive did `name` before frame i and before frame i+1
            return label[i] == name and label[i + 1] == name and idx.traj[i] == idx.traj[i + 1]

        turns = [abs(E[(i, i + 1)][0][2]) for i in range(self.n - 1)
                 if (i, i + 1) in E and E[(i, i + 1)][2] == "drive"
                 and (pure(i, "LEFT") or pure(i, "RIGHT"))
                 and math.hypot(*E[(i, i + 1)][0][:2]) < 0.08]
        fixed = 0
        if len(turns) >= 10:
            med = float(np.median(turns))
            for i in range(self.n - 1):
                e = E.get((i, i + 1))
                if e is None or not (pure(i, "LEFT") or pure(i, "RIGHT")):
                    continue
                sign = 1.0 if label[i + 1] == "LEFT" else -1.0
                T = e[0]
                # only a clear turn the wrong way: such a pair turns 10-28 deg, always the way
                # it was driven, and now and then also moves, so a shorter or longer turn or
                # a move may be real
                if sign * T[2] < -0.5 * med:
                    good = (0.0, 0.0, sign * med)
                    E[(i, i + 1)] = (good, e[1], "drive")
                    E[(i + 1, i)] = (finv(good), e[1], "drive")
                    fixed += 1
        added = 0
        for i in range(self.n - 1):
            p, run, best = (0.0, 0.0, 0.0), 0.0, None
            for j in range(i + 1, min(self.n, i + 60)):
                e = E.get((j - 1, j))
                if e is None or e[2] != "drive":
                    break
                p = fcompose(p, e[0])
                run += math.hypot(e[0][0], e[0][1])
                d = math.hypot(p[0], p[1])
                if run >= 1.0 and d < 0.5 and (best is None or d < best[0]):
                    best = (d, j, p)
            if best is not None and (i, best[1]) not in E:
                _, j, T = best
                E[(i, j)] = (T, 0.0, "short")
                E[(j, i)] = (finv(T), 0.0, "short")
                added += 1
        if fixed or added:
            print(f"map: {fixed} turn-on-the-spot link(s) corrected, {added} out-and-back "
                  f"shortcut(s) added")

    # -- Agent hooks

    def setup(self, info: SessionInfo) -> None:
        self._reset_session()
        K = find_intrinsics(info.camera)
        if K is not None and np.abs(K - self.vision.K).max() > 0.5:
            self.vision.set_camera(K, int(getattr(info.camera, "width", WIDTH) or WIDTH))
            self.scanner.set_camera(K)
            print(f"camera: using intrinsics from the server, f = {K[0, 0]:.1f}")
        self.targets = [np.asarray(t) for t in info.targets]
        try:
            self._locate_goal()
        except Exception as exc:  # a failed goal fix must not stop the session
            print(f"goal: could not be located ({type(exc).__name__}: {exc})")

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        if obs.step != self._last_step:
            ticks = 0 if self._last_step < 0 else max(0, obs.step - self._last_step)
            try:
                self._perceive(obs.image, ticks)
                self._error = ""
            except Exception as exc:  # perception must never cost the run
                self._error = f"{type(exc).__name__}: {exc}"[:70]
            self._last_step = obs.step
        action = super().act(obs)
        self._note_move(action)
        return action

    def finish(self, result) -> None:
        if result is None:
            print("session ended without a score")
        else:
            print(f"result: {getattr(result, 'points', '?')} points, "
                  f"SPL {getattr(result, 'spl', '?')}, steps {getattr(result, 'nav_steps', '?')}")

    def hud(self) -> list[str]:
        lines = ["arrows: move   space: check in   esc: quit"]
        s = self.suggestion
        if s is not None:
            lines.append(f">>> {s['text']}")
            lines.extend(s.get("detail", []))
        if self._error:
            lines.append(f"(perception error: {self._error})")
        return lines

    def panel(self) -> list:
        return self._panel

    # -- session state

    def _reset_session(self) -> None:
        self.targets: list[np.ndarray] = []
        self.target_feats: list = []
        self.target_cols: list = []
        self.sink: dict[int, tuple] = {}  # node -> goal pose in that node's frame
        self.dist = np.full(self.n + 1, np.inf)
        self.next = np.full(self.n + 1, -9999)
        self.ref: int | None = None  # the exploration frame we track against
        self.T = (0.0, 0.0, 0.0)  # robot pose in the reference frame's frame
        self.fit = np.inf
        self._bad = 0
        self._since_anchor = 99
        self._pending: list[tuple[int, int]] = []
        self.d_tick = self.d_tick0
        self._fwd_obs: list[float] = []
        self.goal_direct = None  # goal pose in the robot frame, measured from the photos
        self._goal_pending = None  # a photo match waiting for confirmation
        self._goal_anchor = None  # (frame, goal pose in its frame) from the last confirmed match
        self._anchor_memo = None
        self.target_level: list = []
        self._goal_age = 99
        self._since_goal_look = 99
        self._blocked = 0
        self._last_moved = 0.0
        self._path_robot = None
        self._target = None
        self.suggestion: dict | None = None
        self._panel: list = []
        self._last_step = -1
        self._error = ""
        self._scan = (np.zeros((0, 2), np.float32), np.zeros(0, np.float32))
        self._tick = 0
        self._anchor_fail = 0
        self._route_memo = None
        self._route_node = None
        self._on_spot = False
        self._confirm_wait = 0
        self._P = None
        self._cum = None
        self._k = 0
        self._alt_count = 0
        self.route_commits = 0
        self.live_edges: dict[tuple[int, int], tuple] = {}
        self.live_adj: dict[int, list[int]] = {}
        self._need_plan = False
        self._best_cost = np.inf
        self._turn_key = None
        self._turn_tick = -99
        self._aim_prev = None
        self._aim_ref = None
        self._stick = 0
        self._aim_walls = np.zeros((0, 2), np.float32)
        self._aim_err = 0.0
        self._jump_seen = False
        self._motion_last = None
        self._recent: dict[int, tuple] = {}
        self._best_tick = 0
        self._crossed: list[tuple[int, int, int]] = []
        self._banned: set[tuple[int, int]] = set()
        self._goal_view = ("", 0)


    def _note_move(self, action) -> None:
        if isinstance(action, tuple):
            try:
                bits, ticks = action
                self._pending.append((int(bits), int(ticks)))
            except (TypeError, ValueError):
                pass

    # -- the goal

    def _locate_goal(self) -> None:
        idx = self.index
        # The goal photos may come from a camera at another height than the robot's: wall
        # depths read from the floor line would all be off by that ratio, and the views would
        # not match the exploration frames. Measure each photo's camera height and re-level it.
        level = []
        heights = []
        for t in self.targets[:4]:
            s = self.scanner.camera_height(t)
            heights.append(s)
            level.append(self.scanner.relevel(t, s) if s is not None and abs(s - 1.0) > 0.03
                          and 0.4 < s < 2.5 else t)
        print("goal photos: camera height " + ", ".join(
            "?" if s is None else f"{s:.2f}" for s in heights) + " x the robot's"
              + (" -- re-levelled to the robot's camera" if any(
                  s is not None and abs(s - 1.0) > 0.03 for s in heights) else ""))
        self.target_level = level
        self.target_feats = [self.vision.features(t) for t in level]
        self.target_cols = [self.scanner.columns(t) for t in level]
        sink: dict[int, tuple] = {}
        support: dict[int, int] = {}
        best_per_view = [0, 0, 0, 0]
        tried: set[tuple[int, int]] = set()

        def try_frame(k, j):
            if (k, j) in tried:
                return
            tried.add((k, j))
            tf, tc = self.target_feats[k], self.target_cols[k]
            m = relate_metric(self.vision, idx.feat(j), idx.cols[j], tf, tc, self.scanner,
                              min_inliers=12)
            if m is None or m[3] < 0.7:  # one repeated panel is not a place
                return
            best_per_view[k] = max(best_per_view[k], m[0])
            goal = (m[1][0], m[1][1], m[1][2] - math.radians(90.0 * k))
            if m[0] > support.get(j, 0):
                sink[j], support[j] = goal, m[0]

        for k, tf in enumerate(self.target_feats):
            sims = idx.G @ idx.gdesc.describe(tf.des)
            for j in np.argsort(-sims)[:40]:
                try_frame(k, int(j))
        # The appearance shortlist misses frames that see the goal from close by but at
        # another angle: try the drive neighbours of every frame that matched.
        for j in sorted(sink, key=lambda j: -support[j])[:10]:
            for d in range(-8, 9):
                v = j + d
                if 0 <= v < self.n and idx.traj[v] == idx.traj[j] and v != j:
                    for k in range(len(self.target_feats)):
                        try_frame(k, v)
        print("goal photos vs exploration frames, best feature fits: "
              + ", ".join(f"{VIEW_NAMES[k]} {best_per_view[k]}" for k in range(4)))
        # The frames must agree on one goal: keep the largest group that agrees (positions
        # through the graph). One match nobody confirms is not trusted: repeated wall textures
        # make look-alikes, and a wrong goal sends you somewhere confidently wrong.
        best_group: dict[int, tuple] = {}
        for anchor in sorted(sink, key=lambda j: -support[j])[:12]:
            group = {anchor: sink[anchor]}
            for j, g in sink.items():
                if j == anchor:
                    continue
                T = self._relative_pose(anchor, j, max_hops=60)
                if T is None:
                    continue
                g_anchor = fcompose(T, g)
                ga = sink[anchor]
                if math.hypot(g_anchor[0] - ga[0], g_anchor[1] - ga[1]) < 0.5:
                    group[j] = g
            if len(group) > len(best_group):
                best_group = group
        self.sink = self._consensus_goal(best_group, support) \
            if len(best_group) >= GOAL_MIN_FRAMES else {}
        if sink and not self.sink:
            print(f"goal: {len(sink)} photo match(es), but no two agree -- not trusted")
        self._plan()
        start = self.firsts[0]
        if np.isfinite(self.dist[start]):
            print(f"goal: seen from {len(self.sink)} exploration frames; route from the start "
                  f"~{self.dist[start]:.0f} ticks")
        else:
            print("goal: NOT found in the exploration data -- drive by the goal photos")

    def _consensus_goal(self, group: dict[int, tuple], support: dict[int, int],
                        radius: float = 3.0, max_hops: int = 25) -> dict[int, tuple]:
        """One goal from the frames that agree, then handed to the frames around it.

        Each matching frame measures the goal on its own, with an error that grows with its
        distance from the goal; averaging them (closer and better-supported frames weigh
        more) gives one estimate instead of one per frame. Frames near that goal that did
        not see it (passing at another angle) get it through the graph, so a route can end
        on the exploration frame closest to the goal, not on one that saw it from afar."""
        anchor = max(group, key=lambda j: support.get(j, 0))
        xs, ys, cs, ss, ws = [], [], [], [], []
        for j, g in group.items():
            T = (0.0, 0.0, 0.0) if j == anchor else self._relative_pose(anchor, j, max_hops=60)
            if T is None:
                continue
            ga = fcompose(T, g)
            w = support.get(j, 12) / (1.0 + (math.hypot(g[0], g[1]) / 2.0) ** 2)
            xs.append(ga[0]); ys.append(ga[1]); cs.append(math.cos(ga[2])); ss.append(math.sin(ga[2]))
            ws.append(w)
        w = np.array(ws)
        goal_a = (float(np.dot(w, xs) / w.sum()), float(np.dot(w, ys) / w.sum()),
                  math.atan2(float(np.dot(w, ss)), float(np.dot(w, cs))))
        # breadth-first through the static map from the anchor
        out: dict[int, tuple] = {}
        seen = {anchor: (0.0, 0.0, 0.0)}
        frontier = [anchor]
        for _ in range(max_hops):
            nxt = []
            for u in frontier:
                for v in self.adj[u]:
                    if v not in seen and self.index.edges[(u, v)][2] != "short":
                        seen[v] = fcompose(seen[u], self.index.edges[(u, v)][0])
                        nxt.append(v)
            frontier = nxt
        for v, Tv in seen.items():
            g = fcompose(finv(Tv), goal_a)
            if v in group:
                out[v] = g
            elif math.hypot(g[0], g[1]) < radius and self._sees_through(v, g):
                # near the goal and nothing in between: a wall would make the straight
                # last link a shortcut the robot cannot drive
                out[v] = g
        return out

    def _sees_through(self, v: int, g, radius: float = 0.3) -> bool:
        """No wall known around frame v (its walls and its drive neighbours') lies on the
        straight line from v to the point g."""
        pts = self._local_walls(v)
        L = math.hypot(g[0], g[1])
        if L < 1e-6 or not len(pts):
            return True
        u = np.array([g[0], g[1]]) / L
        along = pts @ u
        perp = np.abs(pts[:, 0] * u[1] - pts[:, 1] * u[0])
        return not bool(((along > 0) & (along < L) & (perp < radius)).any())

    def _edge(self, u: int, v: int):
        e = self.index.edges.get((u, v))
        return e if e is not None else self.live_edges.get((u, v))

    def _nbrs(self, u: int) -> list[int]:
        extra = self.live_adj.get(u)
        if not extra:
            return self.adj[u]
        return self.adj[u] + [v for v in extra if (u, v) in self.live_edges]

    def _add_live_edge(self, u: int, v: int, T) -> None:
        """A link measured while driving between two exploration frames the map did not join
        (seen from the same spot): routes from both now meet."""
        if u == v or self._edge(u, v) is not None:
            return
        self.live_edges[(u, v)] = (T, 0.0, "live")
        self.live_edges[(v, u)] = (finv(T), 0.0, "live")
        self.live_adj.setdefault(u, []).append(v)
        self.live_adj.setdefault(v, []).append(u)
        self._need_plan = True

    def _relative_pose(self, a: int, b: int, max_hops: int = 40):
        """Pose of frame b in frame a's frame through the graph (breadth-first, few hops)."""
        if a == b:
            return (0.0, 0.0, 0.0)
        seen = {a: (0.0, 0.0, 0.0)}
        frontier = [a]
        for _ in range(max_hops):
            nxt = []
            for u in frontier:
                for v in self._nbrs(u):
                    if v in seen or self._edge(u, v)[2] == "short":
                        continue
                    seen[v] = fcompose(seen[u], self._edge(u, v)[0])
                    if v == b:
                        return seen[v]
                    nxt.append(v)
            frontier = nxt
            if not frontier:
                break
        return None

    def _plan(self) -> None:
        n = self.n
        idx = self.index
        keys = [k for k in idx.edges if k not in self._banned] + list(self.live_edges)
        rows = [u for (u, v) in keys]
        cols = [v for (u, v) in keys]
        price = self._price
        data = [max(0.01, price(self._edge(*k)[0], self._edge(*k)[2])) for k in keys]
        for j, g in self.sink.items():
            rows.append(j)
            cols.append(n)
            data.append(max(0.01, price(g, "sink")))
        G = sparse.csr_matrix((data, (rows, cols)), shape=(n + 1, n + 1))
        dist, pred = dijkstra(G.T.tocsr(), directed=True, indices=n, return_predecessors=True)
        self.dist, self.next = dist, pred

    def _price(self, T, kind) -> float:
        """Route cost in ticks: distance only, plus a tie-breaking hint of turning. The robot
        turns freely, and costs that depend on which way an exploration frame happened to face
        would make the best route flip while you turn on the spot."""
        return (math.hypot(T[0], T[1]) / self.d_tick
                + 0.1 * abs(math.degrees(wrap_rad(T[2]))) / TICK_DEG
                + (8.0 if kind == "drive?" else 0.0))

    # -- where am I

    def _field(self, u: int) -> LocalField:
        f = self._fields.get(u)
        if f is None:
            if len(self._fields) > 48:
                self._fields.clear()
            f = LocalField(self._local_walls(u))
            self._fields[u] = f
        return f

    def _local_walls(self, u: int) -> np.ndarray:
        """The walls around frame u, in its frame: its own scan plus the scans of the frames
        just before and after it on the same drive (FIELD_SPAN each way). One frame sees only
        what lies ahead of it; driving the other way down the same corridor you see walls that
        only its neighbours saw, and tracking against it alone would fail."""
        scans = self.index.scans
        parts = [scans[u]]
        for step in (1, -1):
            T, k = (0.0, 0.0, 0.0), u
            for _ in range(FIELD_SPAN):
                e = self.index.edges.get((k, k + step))
                if e is None or e[2] != "drive":
                    break
                T = fcompose(T, e[0])
                k += step
                if math.hypot(T[0], T[1]) > 2.5:
                    break
                if len(scans[k]):
                    parts.append(in_frame(scans[k], *T))
        return np.concatenate(parts, 0) if len(parts) > 1 else parts[0]

    def _motion(self):
        """What the keys pressed since the last frame did, in the robot's old frame."""
        p = (0.0, 0.0, 0.0)
        fwd = turn = 0
        for bits, ticks in self._pending:
            f = (1 if bits & Action.FORWARD else 0) - (1 if bits & Action.BACKWARD else 0)
            t = (1 if bits & Action.LEFT else 0) - (1 if bits & Action.RIGHT else 0)
            for _ in range(max(0, ticks)):
                p = fcompose(p, (0.0, 0.0, math.radians(TICK_DEG) * t * 0.5))
                p = fcompose(p, (0.0, f * self.d_tick, 0.0))
                p = fcompose(p, (0.0, 0.0, math.radians(TICK_DEG) * t * 0.5))
                fwd += abs(f)
                turn += abs(t)
        only_forward = bool(self._pending) and all(
            (b & (Action.FORWARD | Action.BACKWARD)) and not (b & (Action.LEFT | Action.RIGHT))
            for b, _ in self._pending)
        return p, fwd, turn, only_forward

    def _perceive(self, image: np.ndarray, ticks: int) -> None:
        pts, sig = self.scanner.scan(image, step=2)
        self._scan = (pts, sig)
        motion, fwd, turn, only_forward = self._motion()
        self._motion_last = motion
        self._recent = {r: (fcompose(Tr, motion), t) for r, (Tr, t) in self._recent.items()
                        if self._tick - t < 100}
        self._pending = []
        self._since_anchor += 1
        self._since_goal_look += 1
        self._tick += 1
        if self.goal_direct is not None:
            self.goal_direct = fcompose(finv(motion), self.goal_direct)
            self._goal_age += 1
        if self._goal_pending is not None:
            self._goal_pending = fcompose(finv(motion), self._goal_pending)
        status = ""
        feat = None
        if self.ref is not None:
            pred = fcompose(self.T, motion)
            win = 2.0 + 1.5 * min(turn, 6) + 0.15 * max(0, turn - 6)  # deg; noise grows with the turn
            trans = 0.05 + 0.3 * fwd * self.d_tick
            cost, T = correlate(self._field(self.ref).lookup, pts, sig, pred,
                                np.arange(-win, win + 1e-9, 1.0), trans, 0.02, frame=True,
                                prior=(1.0, 4.0))
            if cost >= MATCH_GOOD and (fwd or turn):
                # Against a wall the robot does not move or turn as commanded: look for the
                # pose anywhere between "nothing happened" and the full move.
                half = fcompose(self.T, (0.0, 0.5 * motion[1], 0.5 * motion[2]))
                win2 = 0.6 * abs(math.degrees(motion[2])) + 3.0
                cost2, T2 = correlate(self._field(self.ref).lookup, pts, sig, half,
                                      np.arange(-win2, win2 + 1e-9, 1.0),
                                      min(0.4, 0.05 + 0.6 * math.hypot(motion[0], motion[1])),
                                      0.03, frame=True, prior=(0.5, 1.0))
                if cost2 < cost - 0.005:
                    cost, T = cost2, T2
            if cost < MATCH_BAD:
                if fwd:
                    moved = math.hypot(*np.subtract(T[:2], self.T[:2]))
                    self._blocked = self._blocked + 1 if (only_forward and moved < 0.25 * fwd * self.d_tick) else 0
                    if only_forward and cost < MATCH_GOOD and moved > 0.5 * fwd * self.d_tick:
                        self._fwd_obs = (self._fwd_obs + [moved / fwd])[-30:]
                        if len(self._fwd_obs) >= 6:
                            est = float(np.median(self._fwd_obs))
                            self.d_tick = float(np.clip(est, 0.6 * self.d_tick0, 1.6 * self.d_tick0))
                self.T, self.fit, self._bad = T, cost, 0
            else:
                self.T, self.fit = pred, cost
                self._bad += 1
                status = "the view does not fit the map here: dead reckoning"
            self._switch_reference()
        need_anchor = self.ref is None or self._bad >= 2 or self._since_anchor >= 12
        goal_near = self._goal_estimate() is not None and \
            math.hypot(*self._goal_estimate()[:2]) < 3.0
        need_goal = self.target_feats and (goal_near or not self.sink) and self._since_goal_look >= 6
        if need_anchor or need_goal:
            feat = self.vision.features(image)
            cols = self.scanner.columns(image)
            if need_anchor:
                self._anchor(feat, cols, pts, sig,
                             lost=self.ref is None or self._bad >= 4 or self._anchor_fail >= 2)
            if need_goal:
                self._look_for_goal(feat, cols)
        if self.ref is not None and self.fit < MATCH_BAD:
            self._recent[self.ref] = (self.T, self._tick)
            if len(self._recent) > 40:
                oldest = min(self._recent, key=lambda r: self._recent[r][1])
                self._recent.pop(oldest)
        self.suggestion = self._decide(status)
        self._panel = self._render_panel()

    def _switch_reference(self) -> None:
        """Track against whichever nearby exploration frame stands closest to the robot and
        faces the same way (its scan overlaps ours the most)."""
        u = self.ref
        # Prefer frames of the route being followed: where several drives cross, hopping to
        # another drive's frame can lose the place on the route and re-plan from there.
        on_route = set(self._P[max(0, self._k - 3):self._k + 25]) if self._P else set()
        best = (self._ref_score(self.T) - (0.1 if u in on_route else 0.0), u, self.T)
        for v in self._nbrs(u):
            if self._edge(u, v)[2] == "short":
                continue  # chained odometry: good for routes, too coarse to track across
            Tv = fcompose(finv(self._edge(u, v)[0]), self.T)
            s = self._ref_score(Tv) - (0.1 if v in on_route else 0.0)
            if s < best[0] - 0.08:
                best = (s, v, Tv)
        if best[1] != u:
            if self._edge(u, best[1])[2] == "loop":
                self._crossed.append((self._tick, u, best[1]))
            self.ref, self.T = best[1], best[2]

    @staticmethod
    def _ref_score(T) -> float:
        return math.hypot(T[0], T[1]) + 0.6 * abs(wrap_rad(T[2]))

    def _anchor(self, feat, cols, pts, sig, lost: bool) -> None:
        """Re-measure the pose with features: the reference frame and its neighbours, or the
        best appearance matches when lost."""
        idx = self.index
        if self.ref is not None and not lost:
            cands = [self.ref] + sorted(self._nbrs(self.ref), key=lambda v: self._ref_score(
                fcompose(finv(self._edge(self.ref, v)[0]), self.T)))[:2]
            ahead = [v for v, _ in self._path_nodes(self.ref, 6) if v != "goal"]
            cands += [v for v in ahead[2::2] if v not in cands]
            local = set(cands)
            sims = idx.G @ idx.gdesc.describe(feat.des)
            cands += [int(j) for j in np.argsort(-sims)[:3] if int(j) not in cands]
        else:
            sims = idx.G @ idx.gdesc.describe(feat.des)
            cands = [int(j) for j in np.argsort(-sims)[:8]]
            if self.ref is None:
                cands += [f for f in self.firsts if f not in cands]
            local = set(cands)
        best = None
        good = []  # frames the view fits well: all seen from where the robot stands
        for j in cands:
            m = relate_metric(self.vision, idx.feat(j), idx.cols[j], feat, cols, self.scanner,
                              min_inliers=12)
            if m is None or (lost and (m[3] < LOOP_MIN_SPREAD or m[0] < 18)):
                continue
            cost, T = correlate(self._field(j).lookup, pts, sig, m[1], np.arange(-2.0, 2.01, 1.0),
                                0.06, 0.02, frame=True)
            if math.hypot(T[0] - m[1][0], T[1] - m[1][1]) > 0.1:
                T = m[1]
            score = cost - 0.0005 * m[0]
            if self.ref is not None and not lost and j != self.ref and self.fit < MATCH_GOOD \
                    and cost < MATCH_GOOD and m[0] >= 20 and m[3] >= LOOP_MIN_SPREAD \
                    and self._edge(self.ref, j) is None:
                self._add_live_edge(self.ref, j, fcompose(self.T, finv(T)))
            if cost < MATCH_GOOD and m[0] >= 20 and m[3] >= LOOP_MIN_SPREAD:
                good.append((j, T))
            if j in local and cost < MATCH_BAD and (best is None or score < best[0]):
                best = (score, j, T, cost)
        if best is not None and (lost or self.ref is None):
            # Several exploration frames fit the view: they were all taken here, though the
            # map may not have joined them (two drives passing the same spot facing different
            # ways). Join them now, so the route can start from whichever is best.
            for g, Tg in good:
                if g != best[1] and self._relative_pose(best[1], g, 3) is None:
                    self._add_live_edge(best[1], g, fcompose(best[2], finv(Tg)))
        if self._need_plan:
            self._plan()
            self._need_plan = False
        self._anchor_fail = 0 if best is not None else self._anchor_fail + 1
        if best is not None:
            _, j, T, cost = best
            if lost and self.ref is not None and self._lost_here_contradicts(j, T):
                # we were lost after following the route, and the map puts the place we found
                # far from where we believed we were: a loop closure we crossed recently was
                # probably a look-alike. Do not route through it again.
                recent = [(u, v) for t, u, v in self._crossed if self._tick - t < 120]
                if recent:
                    for u, v in recent:
                        self._banned.add((u, v))
                        self._banned.add((v, u))
                    self._crossed = []
                    print(f"route: dropped {len(recent)} doubtful loop closure(s), re-planning")
                    self._plan()
                    self._P = None
            if self.ref is not None and not lost:
                # a small jump only: anchoring must not teleport us onto a look-alike
                here = fcompose(finv(self._pose_of(j)), self.T) if self._pose_of(j) else None
                if here is not None and math.hypot(here[0] - T[0], here[1] - T[1]) > 0.6:
                    self._anchor_fail += 1  # two such disagreements in a row: relocalise
                    return
            self.ref, self.T, self.fit, self._bad = j, T, cost, 0
            self._since_anchor = 0
            self._switch_reference()

    def _lost_here_contradicts(self, j: int, T) -> bool:
        """Re-localised at frame j (robot at T in it) after being lost: does the map put j far
        from where we believed we were? Only then is a look-alike link to blame; being lost
        for a few frames in the right place (a turn the camera could not follow) is not."""
        rp = self._relative_pose(self.ref, j, max_hops=40)
        if rp is None:
            return True  # a jump the map cannot explain
        believed = fcompose(finv(rp), self.T)
        return math.hypot(believed[0] - T[0], believed[1] - T[1]) > 3.0

    def _pose_of(self, j: int):
        """Pose of frame j in the current reference frame (j a neighbour or the frame itself)."""
        if j == self.ref:
            return (0.0, 0.0, 0.0)
        e = self._edge(self.ref, j)
        return None if e is None else e[0]

    def _look_for_goal(self, feat, cols) -> None:
        """Compare the view with the goal photos. A match is believed only if it agrees with
        where the graph puts the goal, or, when the graph has no goal, with the previous match
        (carried along with your motion): look-alike walls make single matches unreliable."""
        best = None
        for k, (tf, tc) in enumerate(zip(self.target_feats, self.target_cols)):
            m = relate_metric(self.vision, feat, cols, tf, tc, self.scanner, min_inliers=15)
            # one repeated panel is not a place -- unless the match is strong: right at the
            # goal the photo may look at one wall from close by, and its features then span
            # little floor distance however many there are
            if m is None or (m[3] < 0.7 and not (m[0] >= 25 and m[3] >= 0.25)):
                continue
            goal = (m[1][0], m[1][1], m[1][2] - math.radians(90.0 * k))
            if best is None or m[0] > best[0]:
                best = (m[0], goal, k)
        self._since_goal_look = 0
        if best is None:
            self._goal_pending = None
            return
        cand = best[1]
        if self.goal_direct is not None and self._goal_age <= 30:
            ref_goal = self.goal_direct  # an earlier confirmed match, carried along
        else:
            ref_goal = self._anchored_goal() or self._graph_goal()
        pending, self._goal_pending = self._goal_pending, cand
        agrees = ref_goal is not None and \
            math.hypot(cand[0] - ref_goal[0], cand[1] - ref_goal[1]) < 1.0
        # the map's goal can be off by more than a camera height; two photo matches in a row
        # that agree with each other (after the move between them) outvote it
        repeated = pending is not None and \
            math.hypot(cand[0] - pending[0], cand[1] - pending[1]) < 0.5
        if agrees or repeated:
            self.goal_direct = cand
            self._goal_age = 0
            self._goal_view = (VIEW_NAMES[best[2]], best[0])
            if self.ref is not None and self.fit < MATCH_BAD:
                # tie the fix to the map, so it outlives this view
                self._goal_anchor = (self.ref, fcompose(self.T, cand))

    def _anchored_goal(self):
        """The last photo-confirmed goal, carried through the map from the frame it was seen
        from (accurate over a few frames, unlike dead reckoning over many moves)."""
        if self._goal_anchor is None or self.ref is None:
            return None
        a, g = self._goal_anchor
        if self._anchor_memo is not None and self._anchor_memo[0] == (self.ref, a):
            T = self._anchor_memo[1]
        else:
            T = self._relative_pose(self.ref, a, max_hops=30)
            self._anchor_memo = ((self.ref, a), T)
        if T is None:
            return None
        return fcompose(finv(self.T), fcompose(T, g))

    def _goal_estimate(self):
        """The goal pose in the robot frame: measured from the photos when fresh, else through
        the graph from the reference frame."""
        if self.goal_direct is not None and (self._goal_age <= 6
                                             or (self._on_spot and self._goal_age <= 40)):
            return self.goal_direct  # turning on the spot carries it along accurately
        return self._anchored_goal() or self._graph_goal()

    def _graph_goal(self):
        if self.ref is None:
            return None
        u, Tu = self._route_start()
        path = self._path_nodes(u, 400)
        if path and path[-1][0] == "goal":
            return fcompose(finv(Tu), path[-1][1])
        return None

    def _route_start(self):
        """Where the robot stands on the route it follows: (frame, robot pose in that frame).
        Route commitment: once a route is chosen it is kept, and the robot's place along it is
        tracked, until another route is clearly cheaper for several frames in a row, the route
        can no longer be found near the robot, or the no-progress check drops it. Re-choosing
        the cheapest route every frame makes the hint flip at junctions."""
        if self._route_memo is not None and self._route_memo[0] == (self.ref, self._tick):
            return self._route_memo[1]
        c_best, v_best, T_best = self._best_route()
        here = self._locate_on_route() if (ROUTE_COMMIT and self._P) else None
        if here is not None:
            k, T_k = here
            c_here = self._cum[k] + math.hypot(T_k[0], T_k[1]) / self.d_tick
            # only a view that fits the map well may argue for another route: a poor fit
            # puts the robot in the wrong place and makes a wrong route look cheap
            if np.isfinite(c_best) and c_best < c_here - max(10.0, 0.15 * c_here) \
                    and self.fit < MATCH_GOOD:
                self._alt_count += 1
            else:
                self._alt_count = 0
            if self._alt_count < 5:
                self._k = k
                out = (self._P[k], T_k)
                self._route_memo = ((self.ref, self._tick), out)
                return out
        # (re)commit to the cheapest route from here
        self._commit(v_best)
        out = (v_best, T_best)
        self._route_memo = ((self.ref, self._tick), out)
        return out

    def _to_go(self, u: int) -> float:
        """Cost from frame u to the goal along the route the robot follows."""
        if self._P and self._k < len(self._P) and self._P[self._k] == u:
            return float(self._cum[self._k])
        return float(self.dist[u])

    def _commit(self, u: int) -> None:
        self._alt_count = 0
        self._k = 0
        self.route_commits += 1
        P, cost = [u], []
        v = u
        for _ in range(2000):
            w = int(self.next[v]) if np.isfinite(self.dist[v]) else -1
            if w < 0:
                break
            if w == self.n:
                cost.append(self._price(self.sink[v], "sink"))
                break
            e = self._edge(v, w)
            cost.append(self._price(e[0], e[2]))
            P.append(w)
            v = w
        if len(cost) < len(P):  # the route never reached the goal
            self._P, self._cum = None, None
            return
        self._P = P
        self._cum = np.cumsum(np.array(cost)[::-1])[::-1]

    def _locate_on_route(self):
        """The committed route's frame nearest the robot, among the next stretch of the route,
        found through the graph from the reference frame (three hops): (index, pose in it)."""
        lo = max(0, self._k - 3)
        window = {v: i for i, v in enumerate(self._P[lo:self._k + 25], start=lo)}
        seen = {self.ref: (0.0, 0.0, 0.0)}
        frontier = [self.ref]
        for _ in range(5):
            nxt = []
            for u in frontier:
                for v in self._nbrs(u):
                    if v in seen or (u, v) in self._banned or self._edge(u, v)[2] == "short":
                        continue
                    seen[v] = fcompose(seen[u], self._edge(u, v)[0])
                    nxt.append(v)
            frontier = nxt
        best = None
        for v, P in seen.items():
            i = window.get(v)
            if i is None:
                continue
            Tv = fcompose(finv(P), self.T)
            d = math.hypot(Tv[0], Tv[1]) - 0.02 * (i - self._k)  # ties: further along
            if best is None or d < best[0]:
                best = (d, i, Tv)
        return None if best is None else (best[1], best[2])

    def _best_route(self):
        """Among the frames within two hops of the reference, the one that makes robot ->
        frame -> goal cheapest: (cost, frame, robot pose in that frame)."""
        cand: dict[int, tuple] = {}
        seen = {self.ref: (0.0, 0.0, 0.0)}
        frontier = [self.ref]
        for _ in range(2):
            nxt = []
            for u in frontier:
                for v in self._nbrs(u):
                    if v in seen or (u, v) in self._banned:
                        continue
                    seen[v] = fcompose(seen[u], self._edge(u, v)[0])
                    nxt.append(v)
            frontier = nxt
        for v, P in seen.items():
            cand[v] = fcompose(finv(P), self.T)
        best = None
        for v, Tv in cand.items():
            if not np.isfinite(self.dist[v]):
                continue
            c = self.dist[v] + math.hypot(Tv[0], Tv[1]) / self.d_tick
            if best is None or c < best[0] - 1.0:
                best = (c, v, Tv)
        return best if best is not None else (np.inf, self.ref, self.T)

    def _path_nodes(self, u: int, max_hops: int):
        """[(node, pose in u's frame)] along the route, ending with ("goal", pose): the committed
        route when u is the robot's place on it, else the cheapest route from u."""
        if self._P and self._k < len(self._P) and self._P[self._k] == u:
            out, pose = [], (0.0, 0.0, 0.0)
            for a, b in zip(self._P[self._k:self._k + max_hops], self._P[self._k + 1:]):
                pose = fcompose(pose, self._edge(a, b)[0])
                out.append((b, pose))
            if len(self._P) - self._k <= max_hops:
                out.append(("goal", fcompose(pose, self.sink[self._P[-1]])))
            return out
        if not np.isfinite(self.dist[u]):
            return []
        out = []
        pose = (0.0, 0.0, 0.0)
        v = u
        for _ in range(max_hops):
            w = int(self.next[v])
            if w < 0:
                break
            if w == self.n:
                out.append(("goal", fcompose(pose, self.sink[v])))
                break
            pose = fcompose(pose, self._edge(v, w)[0])
            out.append((w, pose))
            v = w
        return out

    # -- what to do next

    def _decide(self, status: str) -> dict:
        if self.ref is None:
            return {"mode": "lost", "action": "LEFT", "ticks": 4,
                    "text": "where am I? turn LEFT slowly so I can see more",
                    "detail": [status] if status else []}
        detail = [f"tracking exploration frame {self.index.frames[self.ref].traj}/"
                  f"{self.index.frames[self.ref].path.stem}, fit {self.fit:.3f}"
                  + ("" if self.fit < MATCH_GOOD else " (weak)")]
        if status:
            detail.append(status)
        goal = self._goal_estimate()
        if goal is None:
            self._path_robot = None
            return {"mode": "lost", "action": None, "ticks": 0,
                    "text": "no route to the goal from here (goal not in the exploration data?)",
                    "detail": detail}
        u_route, T_route = self._route_start()
        to_go = self._to_go(u_route)
        gdist = math.hypot(goal[0], goal[1])
        if self._watchdog(u_route, to_go + math.hypot(T_route[0], T_route[1]) / self.d_tick):
            detail.append("no progress on that route: trying another")
            u_route, T_route = self._route_start()
            to_go = self._to_go(u_route)
        detail.append(f"goal: {gdist / self.d_tick:.0f} ticks away in a straight line"
                      + (f", ~{to_go:.0f} along the route" if np.isfinite(to_go) else "")
                      + (f"   [seen in photo '{self._goal_view[0]}']" if self.goal_direct is not None
                         and self._goal_age <= 6 else ""))
        if self._blocked >= 2:
            detail.append("not moving: a wall is in the way, follow the turn hint")

        # On the goal spot you only turn: stay in that mode until you are clearly off the spot
        # (hysteresis), or the hint flips between "turn to the goal heading" and "drive to the
        # goal position" while turning on the spot shifts the estimate by a hair.
        tol = max(1.2 * self.d_tick, 0.12)
        self._on_spot = gdist < (2.5 * tol if self._on_spot else tol)
        if self._on_spot:
            herr = math.degrees(wrap_rad(goal[2]))
            n = int(round(abs(herr) / TICK_DEG))
            # Check in only on a fresh match of the live view with goal photo 0 (the view you
            # must arrive with): facing the goal heading it is the most precise measure there
            # is (about a centimetre); anything older or from another view can be off by more
            # than the 0.1 m that the top distance score allows.
            confirmed = (not self.target_feats or (self.goal_direct is not None
                                                   and self._goal_age == 0
                                                   and self._goal_view[0] == VIEW_NAMES[0]))
            if n == 0 and not confirmed and (self._confirm_wait < 12 or self.fit >= MATCH_GOOD):
                # the photos have not confirmed the spot yet: look again before checking in
                self._confirm_wait += 1
                self._since_goal_look = 99
                return {"mode": "home", "action": "WAIT", "ticks": 1,
                        "text": "hold still: confirming the goal spot with the goal photos",
                        "detail": detail}
            if n == 0:
                self._confirm_wait = 0
                return {"mode": "checkin", "action": "CHECKIN", "ticks": 0,
                        "text": "CHECK IN NOW: press space",
                        "detail": detail + [f"position error ~{gdist / self.d_tick:.1f} ticks, "
                                            f"heading error {herr:+.1f} deg"]}
            key = "LEFT" if herr > 0 else "RIGHT"
            return {"mode": "home", "action": key, "ticks": n,
                    "text": f"on the goal spot: turn {key} {n} ticks", "detail": detail}

        target = self._steady(np.asarray(self._aim(goal, gdist), float))
        self._target = target
        x, z = target
        err = math.degrees(math.atan2(-x, z))  # + left
        self._aim_err = err
        d_t = math.hypot(x, z)
        n_turn = int(round(abs(err) / TICK_DEG))
        n_fwd = max(1, int(round(d_t / self.d_tick)))
        key = "LEFT" if err > 0 else "RIGHT"
        if abs(err) > 150 and self._turn_key and self._tick - self._turn_tick <= 3:
            key = self._turn_key  # target behind you: keep turning the way you started
        near = gdist < 0.8
        mode = "home" if near else "route"
        if near and abs(err) > 150 and gdist < 0.4:
            back = 180.0 - abs(err)
            if back < TICK_DEG * 0.75:
                return {"mode": mode, "action": "BACKWARD", "ticks": n_fwd,
                        "text": f"BACKWARD {n_fwd} ticks", "detail": detail}
        steer_ok = abs(x) < (0.04 if near else 0.08) and abs(err) < (6 if near else 10)
        aiming_goal = math.hypot(x - goal[0], z - goal[1]) < 1e-6
        if n_turn == 0 or (steer_ok and not aiming_goal):
            return {"mode": mode, "action": "FORWARD", "ticks": n_fwd,
                    "text": f"FORWARD {n_fwd} ticks", "detail": detail}
        self._turn_key, self._turn_tick = key, self._tick
        if near or abs(err) > 25 or self._blocked >= 2:
            return {"mode": mode, "action": key, "ticks": n_turn,
                    "text": f"turn {key} {n_turn} ticks (on the spot)", "detail": detail}
        n_arc = max(1, min(n_turn, n_fwd))
        return {"mode": mode, "action": f"FORWARD+{key}", "ticks": n_arc,
                "text": f"FORWARD + {key} together, {n_arc} ticks", "detail": detail}

    def _steady(self, target: np.ndarray) -> np.ndarray:
        """The aim point, carried along with your own motion; a sudden jump (the reference
        frame changed) is adopted only once the next frame confirms it."""
        prev = self._aim_prev
        if prev is not None and self._motion_last is not None:
            prev = np.array(fcompose(finv(self._motion_last), (prev[0], prev[1], 0.0))[:2])
        ref_changed = self._aim_ref is not None and self.ref != self._aim_ref
        self._aim_ref = self.ref
        # Hysteresis: a new aim in a very different direction replaces the old one only if
        # the old one can no longer be driven to. Turning reveals walls and hides others, and
        # a plan remade from each view can flip from one side to the other and back.
        if prev is not None and self._stick < 3 and prev[1] > 0.3 and np.linalg.norm(prev) > 0.5:
            a_new = math.atan2(target[0], target[1])
            a_old = math.atan2(prev[0], prev[1])
            if abs(wrap_rad(a_new - a_old)) > math.radians(35) and self._clear(prev, self._aim_walls):
                self._stick += 1
                self._aim_prev = prev
                return prev
        self._stick = 0
        jump = max(0.25, 0.35 * float(np.linalg.norm(target)))
        # Hold the old aim only across a change of reference frame (where a jump may be a
        # wrong fit), and never once the robot has driven up to or past it: turning round to
        # face an aim already passed costs a half turn each time.
        if prev is None or not ref_changed or self._jump_seen or prev[1] < 0.3 \
                or np.linalg.norm(target - prev) < jump:
            self._jump_seen = False
            self._aim_prev = target
            return target
        self._jump_seen = True
        self._aim_prev = prev
        return prev

    def _watchdog(self, u: int, cost: float) -> bool:
        """If the cost to go has not dropped for a long while although you kept moving, the
        route crosses something it cannot (a look-alike loop closure behind a wall): ban the
        loop closures just ahead and re-plan."""
        if not np.isfinite(cost):
            return False
        if cost < self._best_cost - 3.0:
            self._best_cost, self._best_tick = cost, self._tick
            return False
        if self._tick - self._best_tick < 60:
            return False
        banned = 0
        path = self._path_nodes(u, 12)
        ahead = [u] + [w for w, _ in path if w != "goal"]
        for v, w in zip(ahead, ahead[1:]):
            if self._edge(v, w)[2] in ("loop", "live", "short"):
                self._banned.update({(v, w), (w, v)})
                self.live_edges.pop((v, w), None)
                self.live_edges.pop((w, v), None)
                banned += 1
        banned += self._drop_sink_ahead(path, ahead)
        self._best_cost, self._best_tick = np.inf, self._tick
        if banned:
            print(f"route: no progress for 60 ticks, dropped {banned} link(s) ahead, re-planning")
            self._plan()
            self._route_memo = None
            self._route_node = None
            self._P = None
            return True
        return False

    def _drop_sink_ahead(self, path, ahead) -> int:
        """The route ahead ends with the straight last link from an exploration frame to the
        goal, and the robot makes no progress: that link probably crosses a wall. Stop ending
        routes at that frame (as long as other frames still see the goal)."""
        if not path or path[-1][0] != "goal" or self._on_spot:
            return 0
        last = ahead[-1]
        if last in self.sink and len(self.sink) > 1:
            del self.sink[last]
            return 1
        return 0

    def _aim(self, goal, gdist):
        """Pure pursuit along the route, in the robot frame (x right, z forward): the point
        LOOKAHEAD along the route, pulled in until the straight line to it clears the walls
        the camera sees now."""
        u_route, T_route = self._route_start()
        path = self._path_nodes(u_route, 300)
        to_robot = finv(T_route)
        pts = [fcompose(to_robot, p)[:2] for _, p in path]
        if not pts or path[-1][0] != "goal":
            pts.append(goal[:2])
        P = np.array(pts, float)
        self._path_robot = P
        # The exploration drives weave and turn on the spot; following every frame copies
        # that weaving. Instead aim at the farthest route point that can be driven to in a
        # straight line: clear of the walls seen now and of the walls the exploration frames
        # along that stretch saw (the camera sees only what is in front of it).
        walls = self._route_walls(path, to_robot)
        loc = self._ref_walls()
        self._aim_walls = np.concatenate([walls, loc], 0) if len(loc) else walls
        # straight to the goal only when the camera can check that line: outside its view
        # "nothing seen" would pass for "clear", and the hint would flip each time it turns
        bearing = abs(math.degrees(math.atan2(-goal[0], goal[1])))
        if gdist < LOOKAHEAD_MAX and bearing < 45.0 and self._clear(np.array(goal[:2]), walls):
            return np.array(goal[:2])
        # start from the route point closest to the robot among the next few, skipping one
        # already passed
        d = np.linalg.norm(P, axis=1)
        k0 = int(np.argmin(d[:15]))
        # the point of the route nearest the robot (on the segments around P[k0]); distances
        # along the route are measured from there, so every aim lies on the route itself,
        # which the exploration drove through
        foot, k_next = P[k0], k0 + 1
        for a in (k0 - 1, k0):
            if 0 <= a and a + 1 < len(P):
                s = P[a + 1] - P[a]
                t = float(np.clip(-np.dot(P[a], s) / max(float(np.dot(s, s)), 1e-9), 0.0, 1.0))
                q = P[a] + t * s
                if np.linalg.norm(q) <= np.linalg.norm(foot) + 1e-9:
                    foot, k_next = q, a + 1
        poly = np.vstack([foot, P[k_next:]])
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]

        def at(L):
            if cum[-1] <= L:
                return poly[-1]
            k = int(np.searchsorted(cum, L))
            f = (L - cum[k - 1]) / max(seg[k - 1], 1e-9)
            return poly[k - 1] + f * (poly[k] - poly[k - 1])

        if len(cum) < 2:
            return poly[-1]
        for L in LOOKAHEADS:
            tgt = at(L)
            if np.linalg.norm(tgt) > 0.25 and self._clear(tgt, walls):
                return tgt
        # nothing along the route can be reached in a straight line (the robot stands beside
        # the route, a corner in between): plan the way round on a local grid, else step back
        # onto the route at its nearest point
        planned = self._grid_aim(poly, cum, walls)
        if planned is not None:
            return planned
        if np.linalg.norm(foot) > 0.15:
            return foot
        return at(LOOKAHEADS[-1])

    def _grid_aim(self, poly: np.ndarray, cum: np.ndarray, walls: np.ndarray,
                  ext: float = GRID_EXT, res: float = GRID_CELL):
        """A local plan around the robot: on an occupancy grid of the walls known nearby
        (seen now, and seen by the exploration frames around here and along the route),
        inflated by the robot's half-width, find the cheapest way onto the route counting
        the distance through the grid plus what is left of the route from where it joins,
        and aim at the farthest point of that way in direct line of sight. Handles corners
        and a robot standing off the route, where straight lines to the route hit walls."""
        n = int(round(2 * ext / res)) + 1
        loc = self._ref_walls()
        pts = np.concatenate([walls, loc], 0) if len(loc) else walls
        occ = np.zeros((n, n), np.uint8)
        if len(pts):
            ij = np.round((pts + ext) / res).astype(int)
            ok = (ij >= 0).all(1) & (ij < n).all(1)
            occ[ij[ok, 1], ij[ok, 0]] = 1
        r = int(math.ceil(CLEAR_RADIUS / res))
        occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        c = n // 2
        free = occ == 0
        rr = int(math.ceil(0.22 / res))  # the robot may already stand within the margin
        free[c - rr:c + rr + 1, c - rr:c + rr + 1] = True
        # route samples inside the grid, with the route length left after them
        samples, left = [], []
        total = float(cum[-1])
        for s in np.arange(0.0, total + 1e-9, res):
            k = min(int(np.searchsorted(cum, s, side="right")), len(cum) - 1)
            f = (s - cum[k - 1]) / max(cum[k] - cum[k - 1], 1e-9) if k > 0 else 0.0
            q = poly[k - 1] + f * (poly[k] - poly[k - 1]) if k > 0 else poly[0]
            if np.abs(q).max() < ext - res:
                samples.append(q)
                left.append(total - s)
        if total == 0.0 or not samples:
            return None
        samples = np.array(samples)
        left = np.array(left)
        # shortest paths from the robot's cell, 8-connected, over free cells
        ids = np.arange(n * n).reshape(n, n)
        rows, cols, wts = [], [], []
        for di, dj, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2))):
            a = free[max(0, -di):n - max(0, di), max(0, -dj):n - max(0, dj)]
            b = free[max(0, di):n - max(0, -di) or None, max(0, dj):n - max(0, -dj) or None]
            both = a & b
            ia = ids[max(0, -di):n - max(0, di), max(0, -dj):n - max(0, dj)][both]
            ib = ids[max(0, di):n - max(0, -di) or None, max(0, dj):n - max(0, -dj) or None][both]
            rows += [ia, ib]
            cols += [ib, ia]
            wts += [np.full(len(ia), w), np.full(len(ia), w)]
        G = sparse.csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(n * n, n * n))
        start = c * n + c
        dist, pred = dijkstra(G, indices=start, return_predecessors=True)
        sij = np.round((samples + ext) / res).astype(int)
        d = dist[sij[:, 1] * n + sij[:, 0]] * res
        cost = d + left + 0.02 * left  # ties (a straight route in sight): join farther along
        if not np.isfinite(cost).any():
            return None
        k = int(np.argmin(cost))
        goal_id = int(sij[k, 1] * n + sij[k, 0])
        chain = [goal_id]
        while chain[-1] != start and pred[chain[-1]] >= 0:
            chain.append(int(pred[chain[-1]]))
        chain = chain[::-1]
        # the farthest cell on that way the robot can drive to in a straight line, and whose
        # line the camera can check or which lies on the route (elsewhere "free" may only
        # mean "never seen", and the plan would flip as each turn reveals walls)
        aim = None
        for cell in chain[1:]:
            ci, cj = divmod(cell, n)
            m = max(abs(ci - c), abs(cj - c)) * 2 + 1
            li = np.round(np.linspace(c, ci, m)).astype(int)
            lj = np.round(np.linspace(c, cj, m)).astype(int)
            if not free[li, lj].all():
                break
            p = np.array([cj * res - ext, ci * res - ext])
            in_view = p[1] > 0 and abs(math.degrees(math.atan2(p[0], p[1]))) < 50.0
            on_route = float(np.min(np.linalg.norm(samples - p, axis=1))) < 0.4
            if not (in_view or on_route):
                break
            aim = p
        if aim is None or np.linalg.norm(aim) < 0.2:
            return None
        if chain[-1] == goal_id and np.linalg.norm(aim - samples[k]) < res * 1.5:
            # the way ends where the route is joined: continue along the route as far as it
            # stays in sight, rather than stopping at the joining point
            for s_ext in LOOKAHEADS:
                j = min(len(samples) - 1, k + int(s_ext / res))
                tgt = samples[j]
                if self._clear(tgt, pts):
                    return tgt if np.linalg.norm(tgt) > np.linalg.norm(aim) else aim
        return aim

    def _ref_walls(self) -> np.ndarray:
        """The walls around the reference frame (its scan and its drive neighbours'), in the
        robot frame."""
        if self.ref is None:
            return np.zeros((0, 2), np.float32)
        w = self._walls_cache.get(self.ref)
        if w is None:
            if len(self._walls_cache) > 48:
                self._walls_cache.clear()
            w = self._local_walls(self.ref)[::2]
            self._walls_cache[self.ref] = w
        return in_frame(w, *finv(self.T)) if len(w) else w

    def _route_walls(self, path, to_robot, reach: float = 6.0) -> np.ndarray:
        """Walls near the next stretch of the route, in the robot frame: the scans of the
        route's exploration frames within `reach` camera heights, plus the live scan."""
        parts = [self._scan[0]]
        prev, run = None, 0.0
        for v, p in path:
            if v == "goal":
                break
            q = fcompose(to_robot, p)
            if prev is not None:
                run += math.hypot(q[0] - prev[0], q[1] - prev[1])
            prev = q
            if run > reach:
                break
            scan = self.index.scans[v]
            if len(scan):
                parts.append(in_frame(scan[::3], *q))
        return np.concatenate(parts, 0) if len(parts) > 1 else parts[0]

    def _clear(self, tgt: np.ndarray, pts: np.ndarray | None = None,
               radius: float = CLEAR_RADIUS) -> bool:
        pts = self._scan[0] if pts is None else pts
        if not len(pts):
            return True
        L = float(np.linalg.norm(tgt))
        if L < 1e-6:
            return True
        u = tgt / L
        along = pts @ u
        perp = np.abs(pts[:, 0] * u[1] - pts[:, 1] * u[0])
        hit = (along > 0) & (along < L + radius) & (perp < radius)
        return not bool(hit.any())

    # -- display

    def _render_panel(self) -> list:
        s = self.suggestion or {}
        tiles = [(self._card(s), "suggested move", _mode_colour(s.get("mode")))]
        tiles.append((self._radar(), "around you: walls, route (blue), goal (orange)", GREEN))
        if self.targets:
            tiles.append((self.targets[0], "goal view 0 (arrive like this)", ORANGE))
        return tiles

    def _radar(self) -> np.ndarray:
        """Top-down view around the robot (forward is up): the walls seen now (green), the
        walls of the next frames on the route (grey), the route, the aim point and the goal."""
        H, W = 240, 320
        scale = 45.0  # px per camera height
        img = np.full((H, W, 3), 245, np.uint8)
        o = np.array([W / 2, H * 0.7])

        def px(p):
            return (int(round(o[0] + p[0] * scale)), int(round(o[1] - p[1] * scale)))

        for k in range(-6, 7):
            cv2.line(img, px((k, -4)), px((k, 6)), (232, 232, 232), 1)
            cv2.line(img, px((-6, k)), px((6, k)), (232, 232, 232), 1)
        if self.ref is not None:
            u_route, T_route = self._route_start()
            path = self._path_nodes(u_route, 40)
            shown = [(u_route, (0.0, 0.0, 0.0))] + [(v, p) for v, p in path if v != "goal"][::4]
            for v, p in shown[:6]:
                q = fcompose(finv(T_route), p)
                w = in_frame(self.index.scans[v][::2], *q)
                for x, z in w:
                    cv2.circle(img, px((x, z)), 1, (150, 150, 150), -1)
        for x, z in self._scan[0]:
            cv2.circle(img, px((x, z)), 1, (40, 140, 40), -1)
        if self._path_robot is not None and len(self._path_robot) > 1:
            cv2.polylines(img, [np.array([px(p) for p in self._path_robot[:80]], np.int32)],
                          False, BLUE[::-1], 2)
        if self._target is not None:
            cv2.circle(img, px(self._target), 5, BLUE[::-1], 2)
        goal = self._goal_estimate()
        if goal is not None:
            g = px(goal)
            tip = px((goal[0] - 0.4 * math.sin(goal[2]), goal[1] + 0.4 * math.cos(goal[2])))
            cv2.circle(img, g, 5, ORANGE[::-1], -1)
            cv2.arrowedLine(img, g, tip, ORANGE[::-1], 2, tipLength=0.4)
        r = px((0, 0))
        cv2.circle(img, r, 6, (40, 40, 40), -1)
        cv2.arrowedLine(img, r, px((0, 0.5)), (40, 40, 40), 2, tipLength=0.4)
        return img

    @staticmethod
    def _card(s: dict) -> np.ndarray:
        card = np.full((240, 320, 3), 24, np.uint8)
        action = s.get("action")
        colour = _mode_colour(s.get("mode"))[::-1]
        centre = (160, 95)
        if action == "CHECKIN":
            cv2.circle(card, centre, 55, colour, 8)
            cv2.putText(card, "SPACE", (100, 108), cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 3)
        elif action and action != "WAIT":
            parts = action.split("+")
            dx = (-1 if "LEFT" in parts else 1 if "RIGHT" in parts else 0)
            dy = (-1 if "FORWARD" in parts else 1 if "BACKWARD" in parts else 0)
            if dx == 0 and dy == 0:
                dy = -1
            start = (centre[0] - 55 * dx, centre[1] - 55 * dy)
            end = (centre[0] + 55 * dx, centre[1] + 55 * dy)
            cv2.arrowedLine(card, start, end, colour, 10, tipLength=0.4)
        label = (action or "?").replace("+", " + ")
        cv2.putText(card, label, (12, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
        ticks = s.get("ticks", 0)
        if ticks and action != "CHECKIN":
            cv2.putText(card, f"{ticks} ticks", (12, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (200, 200, 200), 1)
        return card


def _mode_colour(mode: str | None) -> tuple[int, int, int]:
    return {"route": BLUE, "home": PURPLE, "checkin": GREEN, "lost": RED}.get(mode or "", BLUE)


# ---------------------------------------------------------------------------- autonomy

# Moves are sent in bursts: (Action, n) holds a move for n ticks in one round trip. Every
# tick still counts as a step, so bursts save time, not score; they are kept short enough
# that the scan matcher can still follow the motion between two frames.
MAX_FWD_BURST = 6
MAX_FWD_BURST_WEAK = 3  # while the view fits the map poorly
MAX_TURN_BURST = 8  # 27.5 deg
MAX_ARC_BURST = 4

# Spinning: lots of turning, almost no driving, over the last SPIN_WINDOW ticks.
SPIN_WINDOW = 140
SPIN_TURN_TICKS = 105  # one full turn
SPIN_FWD_TICKS = 14
SPIN_REVERSALS = 6  # or the turn direction keeps flipping
LOST_TURN_TICKS = 110  # a full turn without finding the map: go somewhere else and look again
ESCAPE_DRIVE_TICKS = 14
# The robot stops with the wall ahead at ~0.33 camera heights, and while it touches it a
# commanded turn mostly does not happen; one tick back frees it.
WALL_KEEP = 0.6  # stop driving this far (camera heights) from the wall ahead
WALL_KEEP_HOME = 0.38  # near the goal, which may itself stand close to a wall
WALL_TOUCH = 0.37  # closer than this the robot is touching: back off before turning


class MyAgent(NavCore):
    """Drives itself: perceive, plan, then send the next move as a short burst.

    The navigation (scan matching against the exploration frames, the route graph, the goal
    from the goal photos) is the same as in the assisted version; what is new is the control
    on top of it: bursts sized to the move, a supervisor that notices spinning and escapes
    toward open space, a search pattern when lost, and a check-in only after the goal photos
    confirm the spot."""

    def _reset_session(self) -> None:
        super()._reset_session()
        self._hist: list[tuple[int, int, int]] = []  # (bits, ticks, kind) of moves sent
        self._escape: dict | None = None
        self.escapes = 0
        self._lost_turn = 0
        self._look_again = False
        self._zero_acts = 0
        self.ticks_sent = 0
        self.act_ms: list[float] = []
        self._mode_text = ""
        self._steps_left = None
        if not hasattr(self, "_max_repeat"):
            self._max_repeat = None
            self._max_steps = None

    # -- Agent hooks

    def setup(self, info: SessionInfo) -> None:
        super().setup(info)
        limits = getattr(info, "limits", None)
        self._max_repeat = int(getattr(limits, "max_repeat", 0) or 0) or None
        self._max_steps = getattr(limits, "max_steps", None)
        if self._max_steps:
            print(f"step budget: {self._max_steps}, longest burst: {self._max_repeat or '?'}")

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        t0 = time.perf_counter()
        viewer = getattr(self, "viewer", None)
        if viewer is not None:
            try:
                if "escape" in viewer.keys():
                    return Action.QUIT
            except Exception:
                pass
        step = int(getattr(obs, "step", 0) or 0)
        self._steps_left = getattr(obs, "steps_left", None)
        if step != self._last_step or self._look_again:
            self._look_again = False
            try:
                self._perceive(obs.image, 0)
                self._error = ""
            except Exception as exc:  # perception must never cost the run
                self._error = f"{type(exc).__name__}: {exc}"[:70]
                self._pending = []
                self.suggestion = {"mode": "lost", "action": "LEFT", "ticks": 4,
                                   "text": "perception error: turning to look again",
                                   "detail": [self._error]}
            self._last_step = step
        try:
            bits, n, why = self._drive()
        except Exception as exc:  # never crash the session: turn a little and look again
            self._error = f"{type(exc).__name__}: {exc}"[:70]
            bits, n, why = int(Action.LEFT), 4, "control error: turning to look again"
        self._mode_text = why
        self.act_ms.append(1000 * (time.perf_counter() - t0))
        if bits & int(Action.CHECKIN):
            return Action.CHECKIN
        if n <= 0:
            self._zero_acts += 1
            if self._zero_acts <= 12:
                self._look_again = True
                return Action.IDLE, 0  # no step is spent: look at the same view again
            bits, n = int(Action.LEFT), 1  # never stall: nudge the view
        self._zero_acts = 0
        # the SDK cuts a burst at max_repeat and at the steps left: note what will really run
        if self._max_repeat:
            n = min(n, self._max_repeat)
        if self._steps_left:
            n = max(1, min(n, int(self._steps_left)))
        self._note_move((bits, n))
        kind = 1 if bits & (int(Action.FORWARD) | int(Action.BACKWARD)) else 0
        self._hist.append((bits, n, kind))
        self.ticks_sent += n
        return _action(bits), n

    def hud(self) -> list[str]:
        lines = ["autonomous: the agent drives; esc in the viewer quits"]
        s = self.suggestion
        if self._mode_text:
            lines.append(f">>> {self._mode_text}")
        if s is not None:
            lines.extend(s.get("detail", []))
        if self.act_ms:
            recent = self.act_ms[-30:]
            lines.append(f"act(): {np.median(recent):.0f} ms median, {max(recent):.0f} ms max "
                         f"(last 30); ticks sent {self.ticks_sent}; escapes {self.escapes}")
        if self._error:
            lines.append(f"(error: {self._error})")
        return lines

    # -- control

    def _drive(self) -> tuple[int, int, str]:
        s = self.suggestion or {}
        F, B, L, R = (int(Action.FORWARD), int(Action.BACKWARD), int(Action.LEFT),
                      int(Action.RIGHT))
        # the step budget: checking in somewhere beats an unscored run
        if self._steps_left is not None and 0 < self._steps_left <= 4:
            return int(Action.CHECKIN), 0, "step budget nearly spent: checking in"
        if s.get("action") == "CHECKIN":
            return int(Action.CHECKIN), 0, "at the goal: checking in"
        if self._escape is not None:
            return self._escape_step()
        mode, action, ticks = s.get("mode"), s.get("action"), int(s.get("ticks") or 0)

        if mode == "lost" and action == "LEFT":
            # Lost: turn and look. A full turn without finding the map means this spot shows
            # nothing the exploration saw: drive somewhere else and look again.
            self._lost_turn += MAX_TURN_BURST
            if self._lost_turn > LOST_TURN_TICKS:
                self._lost_turn = 0
                return self._start_escape("lost after a full turn: moving to look elsewhere")
            return L, MAX_TURN_BURST, "lost: turning to find the map"
        self._lost_turn = 0
        if action is None:  # no goal or no route: explore toward open space and keep looking
            return self._start_escape("no route to the goal from here: exploring")
        if self._spinning() and mode != "home":
            self._drop_route_ahead()
            return self._start_escape("turning without getting anywhere: escaping")

        if action == "WAIT":
            return 0, 0, s.get("text", "")
        weak = not (self.fit < MATCH_GOOD)
        # Pressed against a wall the robot can neither drive on nor turn properly (and the
        # tracker loses it): keep clear of the wall ahead, and back off before turning.
        free = self._free_ahead()
        keep = WALL_KEEP_HOME if mode == "home" else WALL_KEEP
        room = int((free - keep) / max(self.d_tick, 1e-3))
        if action == "FORWARD" or action.startswith("FORWARD+"):
            if room < 1:
                if free < WALL_TOUCH:
                    return B, 2, "too close to the wall ahead: backing off"
                # A short detour: turn to the open direction nearest to where the route wants
                # to go and drive a few ticks there before planning again. Only turning
                # would let the planner turn straight back into the same wall.
                deg, open_free = self._open_heading(prefer=self._aim_err, need=keep + 0.4)
                if abs(deg) < 1.0 or open_free < keep + 0.3:
                    deg = 30.0 if self._aim_err >= 0 else -30.0  # nothing open in view: look
                    open_free = 0.0
                n_turn = max(1, int(round(abs(deg) / TICK_DEG)))
                self._escape = {"stage": "turn", "left": n_turn, "bit": L if deg > 0 else R,
                                "turned": 0, "driven": 0, "dir": 1 if deg > 0 else -1,
                                "why": "wall ahead: going round it",
                                "budget": int(np.clip((open_free - keep) / self.d_tick, 0, 4))}
                return self._escape_step()
            ticks = min(ticks, room)
        elif action in ("LEFT", "RIGHT") and free < WALL_TOUCH:
            return B, 1, "touching the wall ahead: backing off before turning"
        if action == "FORWARD":
            cap = MAX_FWD_BURST_WEAK if weak or mode == "home" else MAX_FWD_BURST
            return F, int(np.clip(ticks, 1, cap)), s.get("text", "")
        if action == "BACKWARD":
            return B, int(np.clip(ticks, 1, 3)), s.get("text", "")
        if action in ("LEFT", "RIGHT"):
            bit = L if action == "LEFT" else R
            return bit, int(np.clip(ticks, 1, MAX_TURN_BURST)), s.get("text", "")
        if action.startswith("FORWARD+"):
            bit = L if action.endswith("LEFT") else R
            return F | bit, int(np.clip(ticks, 1, MAX_ARC_BURST)), s.get("text", "")
        return L, 2, "unknown hint: turning a little"

    def _free_ahead(self, half_width: float = CLEAR_RADIUS) -> float:
        """How far the live scan is free straight ahead, in a lane as wide as the robot."""
        pts = self._scan[0]
        if not len(pts):
            return MAX_RANGE
        lane = (np.abs(pts[:, 0]) < half_width) & (pts[:, 1] > 0)
        return float(pts[lane, 1].min()) if lane.any() else MAX_RANGE

    def _spinning(self) -> bool:
        """Lots of turning and almost no driving in the last SPIN_WINDOW ticks, or a turn
        direction that keeps flipping."""
        tot = turn = fwd = flips = 0
        last_dir = 0
        for bits, n, kind in reversed(self._hist):
            if tot >= SPIN_WINDOW:
                break
            tot += n
            if kind:
                fwd += n
            if bits & (int(Action.LEFT) | int(Action.RIGHT)):
                turn += n
                d = 1 if bits & int(Action.LEFT) else -1
                if not kind:
                    flips += int(last_dir != 0 and d != last_dir)
                    last_dir = d
        if tot < SPIN_WINDOW * 0.6:
            return False
        return fwd < SPIN_FWD_TICKS and (turn >= SPIN_TURN_TICKS or flips >= SPIN_REVERSALS)

    def _drop_route_ahead(self) -> None:
        """The route we keep turning toward cannot be driven: drop the doubtful links on it
        and choose afresh."""
        if self.ref is not None:
            path = self._path_nodes(self.ref, 12)
            ahead = [self.ref] + [w for w, _ in path if w != "goal"]
            dropped = 0
            for v, w in zip(ahead, ahead[1:]):
                if self._edge(v, w)[2] in ("loop", "live", "short"):
                    self._banned.update({(v, w), (w, v)})
                    self.live_edges.pop((v, w), None)
                    self.live_edges.pop((w, v), None)
                    dropped += 1
            dropped += self._drop_sink_ahead(path, ahead)
            if dropped:
                print(f"spin: dropped {dropped} doubtful link(s) on the route, re-planning")
                self._plan()
        self._P = None
        self._route_memo = None
        self._best_cost, self._best_tick = np.inf, self._tick

    # -- escape: get away from a spot where the hint goes round in circles

    def _start_escape(self, why: str) -> tuple[int, int, str]:
        self.escapes += 1
        self._hist.clear()
        self._escape = {"stage": "look", "turned": 0, "driven": 0, "why": why,
                        "dir": 1 if self.escapes % 2 else -1}
        return self._escape_step()

    def _escape_step(self) -> tuple[int, int, str]:
        e = self._escape
        assert e is not None
        F, L, R = int(Action.FORWARD), int(Action.LEFT), int(Action.RIGHT)
        if e["stage"] == "look":
            bearing, free = self._open_heading()
            if free < 1.2:
                if e["turned"] >= 2 * SPIN_TURN_TICKS:  # nothing open anywhere: give up
                    self._escape = None
                    return L, 2, "escape: no open way found, back to the route"
                e["turned"] += MAX_TURN_BURST
                bit = L if e["dir"] > 0 else R
                return bit, MAX_TURN_BURST, f"{e['why']} (looking for open space)"
            e["stage"] = "turn"
            e["left"] = int(round(abs(bearing) / TICK_DEG))
            e["bit"] = L if bearing > 0 else R
            e["budget"] = int(min(ESCAPE_DRIVE_TICKS, max(3, (free - 0.6) / self.d_tick)))
        if e["stage"] == "turn":
            if e["left"] > 0:
                n = min(MAX_TURN_BURST, e["left"])
                e["left"] -= n
                return e["bit"], n, f"{e['why']} (turning to open space)"
            e["stage"] = "drive"
        if e["stage"] == "drive":
            reach = min(3.0 * self.d_tick * MAX_FWD_BURST / 2,
                        (e["budget"] - e["driven"]) * self.d_tick + WALL_KEEP)
            ahead = np.array([0.0, reach])
            if e["driven"] < e["budget"] and self._clear(ahead, radius=0.25):
                n = min(MAX_FWD_BURST, e["budget"] - e["driven"])
                e["driven"] += n
                return F, n, f"{e['why']} (driving to open space)"
        self._escape = None
        self._P = None
        self._route_memo = None
        return 0, 0, "escape done: re-planning"

    def _open_heading(self, prefer: float | None = None,
                      need: float | None = None) -> tuple[float, float]:
        """The direction (deg, + left) within the camera's view with the most free space ahead,
        and how far it is free (camera heights). With prefer/need: the direction closest to
        `prefer` among those free for at least `need`, if any."""
        pts = self._scan[0]
        options = []
        for deg in range(-50, 51, 5 if prefer is not None else 10):
            a = math.radians(deg)
            u = np.array([-math.sin(a), math.cos(a)])
            if len(pts):
                along = pts @ u
                perp = np.abs(pts[:, 0] * u[1] - pts[:, 1] * u[0])
                hit = (along > 0) & (perp < CLEAR_RADIUS)
                free = float(along[hit].min()) if hit.any() else MAX_RANGE
            else:
                free = 0.0  # the scanner saw nothing: unknown, not open
            options.append((free - 0.004 * abs(deg), float(deg), free))
        if prefer is not None and need is not None:
            ok = [o for o in options if o[2] >= need]
            if ok:
                _, deg, free = min(ok, key=lambda o: abs(o[1] - prefer))
                return deg, free
        _, deg, free = max(options)
        return deg, free

def _action(bits: int) -> Action:
    """Build the move from the SDK's own flags (combinations such as FORWARD | LEFT are arcs)."""
    a = Action.IDLE
    for flag in (Action.FORWARD, Action.BACKWARD, Action.LEFT, Action.RIGHT):
        if bits & int(flag):
            a = a | flag
    return a


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    challenge = cli.challenge(args)
    data = cli.exploration_data(args, args.data)
    # Build the agent from the imported module, not from __main__: the cache pickles its
    # classes by module name, and a cache written as "__main__" cannot be read by other
    # scripts (diagnose_local.py) and vice versa -- each would rebuild it.
    import final_agent as _module
    agent = _module.MyAgent(data, Path("cache") / f"nav-{challenge.replace(':', '-')}")
    run(agent, challenge, **cli.run_options(args))