"""Closed-loop route-following agent for the Visual Navigation Challenge (v6).

Why v6 (what the v5 log showed)
  * The goal was never really found: the best candidates had at most 9 SIFT
    inliers against the goal photo (noise level), so every check-in was a guess.
  * Only the FRONT photo was used to locate the place, but the four photos are
    the same place seen in four directions (front, right, back, left).
  * The agent checked in without ever aligning its heading.

What v6 does
  1. GOAL SEARCH: every goal photo (all four views) is matched with SIFT +
     ratio test + RANSAC against EVERY exploration frame. Frames that really
     show the goal place get many inliers. This is fused with the global
     descriptors (VLAD / patch / colour) to rank several goal candidates.
  2. ROUTE FOLLOWING: recorded actions are replayed with visual tracking,
     blocked / lost detection and recovery. Routes can run forwards OR
     backwards along a recorded trajectory, so any candidate is reachable.
  3. AT A CANDIDATE: replay a short window around the goal node (position
     search, heading independent: best of the four views), back up to the best
     spot, then SPIN 360 degrees and count how many of the four goal photos are
     geometrically verified. Verified -> turn to the heading where the FRONT
     photo matches best, fine-tune it, check in.
     Not verified -> go to the next candidate. If nothing verifies, return to
     the best-scoring candidate and check in there.
  4. Crash proof (exceptions are printed, run continues) and a hard check-in
     shortly before the 60000 tick budget.
"""
from __future__ import annotations

import traceback
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d
from sklearn.cluster import MiniBatchKMeans

import cli
from vis_nav_sdk import Action, Agent, Observation, SessionInfo, run
from vlad import load_frames


# ============================================================
# PARAMETERS
# ============================================================

FORCE_TRAJECTORY: int | None = None
FORCE_GOAL_NODE: int | None = None

# --- budget ----------------------------------------------------
TOTAL_TICKS = 60000
SAFETY_MARGIN = 300
CAND_TICKS = 7000          # max ticks spent travelling to one candidate
MAX_EXCEPTIONS = 200

# --- goal scoring ---------------------------------------------
GOAL_SMOOTH = 5
W_PATCH = 0.5
W_COLOR = 0.5
W_SUPPORT = 0.3
SUPPORT_WIN = 40
MAX_CANDS = 5
PEAK_SEP = 30

SIFT_N = 300
VLAD_K = 64
VLAD_SAMPLE = 150000
RATIO = 0.8
RANSAC_PX = 8.0
MIN_INL = 8
TOPN_RANSAC = 120          # frames per goal view that get a RANSAC check
EV_W = 0.25                # weight of SIFT inlier evidence in the candidate score
EV_CAP = 40
EV_SMOOTH = 7

# --- tracking -------------------------------------------------
INIT_SEARCH = 80
INIT_MIN = 0.18            # below this the start is not recognised -> global scan
SEQ_LEN = 3
LOCAL_BACK = 15
LOCAL_FWD = 50
NEAR_FWD = 20
SNAP_MARGIN = 0.08
SNAP_MARGIN_BACK = 0.16    # snapping backwards needs stronger evidence
SNAP_MIN = 0.15
FAR_SNAP_MIN = 0.35

# --- final approach -------------------------------------------
FINAL_BEFORE = 6
FINAL_AFTER = 15
FINAL_MAX_TICKS = 60
FINAL_PRIOR = 0.05
POS_INL_W = 0.15
INL_CAP = 40

VERIFY_INL = 12            # inliers for one goal view to count as "seen"
VERIFY_VIEWS = 2           # ... how many views must be seen
VERIFY_STRONG = 30         # ... or a single view with at least this many

SPIN_MIN = 8
SPIN_MAX = 200
SPIN_REV_WIDTHS = 2.4      # accumulated image shift (in image widths) before "full turn" is allowed
SPIN_DIVERGE = 0.5
SPIN_RETURN = 0.6
SEEK_FRAC = 0.85
SEEK_MAX = 260
REFINE_EPS = 0.2
REFINE_MAX = 10

# --- trouble detection ----------------------------------------
BLOCK_DIFF = 0.3
BLOCK_COUNT = 2
BLOCK_WINDOW = 30
WATCHDOG = 80
LOST_Z = 1.5
LOST_TICKS = 20

# --- recovery / relocalisation --------------------------------
BACK_STEPS = 3
SCAN_BACK = 80
SCAN_MAX = 48
SCAN_CYCLES = 3
SCAN_ADVANCE = 6
ACCEPT_Z = 4.5
WEAK_Z = 3.0

PRINT_EVERY = 10

ACTION_MAP = {
    "FORWARD": Action.FORWARD,
    "BACKWARD": Action.BACKWARD,
    "LEFT": Action.LEFT,
    "RIGHT": Action.RIGHT,
}
REVERSE_ACT = {
    Action.FORWARD: Action.BACKWARD,
    Action.BACKWARD: Action.FORWARD,
    Action.LEFT: Action.RIGHT,
    Action.RIGHT: Action.LEFT,
}


# ============================================================
# FEATURES
# ============================================================

def _bgr(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("Received empty image")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(_bgr(image), cv2.COLOR_BGR2GRAY)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-8)


def describe_patch(image: np.ndarray) -> np.ndarray:
    """Local-contrast-normalised 48x36 patch + 24x18 gradient map (gray)."""
    g = cv2.resize(_gray(image), (48, 36), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32) / 255.0

    mu = cv2.blur(g, (7, 7))
    var = cv2.blur((g - mu) ** 2, (7, 7))
    patch = ((g - mu) / (np.sqrt(var) + 0.03)).ravel()

    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag = cv2.resize(mag, (24, 18), interpolation=cv2.INTER_AREA).ravel()
    mag = mag - mag.mean()

    return np.concatenate([_unit(patch), 0.7 * _unit(mag)]).astype(np.float32)


def describe_color(image: np.ndarray) -> np.ndarray:
    """Gray thumbnail + HSV histograms + edge map (block-normalised)."""
    bgr = _bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    g = cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32) / 255.0

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hists = []
    for ch, bins, rng in ((0, 32, [0, 180]), (1, 32, [0, 256]), (2, 32, [0, 256])):
        h = cv2.calcHist([hsv], [ch], None, [bins], rng).flatten()
        hists.append(h / (h.sum() + 1e-8))
    hist = np.sqrt(np.concatenate(hists))

    edges = cv2.Canny(gray, 80, 160)
    e = cv2.resize(edges, (16, 12), interpolation=cv2.INTER_AREA)
    e = e.astype(np.float32) / 255.0

    return np.concatenate(
        [_unit(g.ravel()), _unit(hist), 0.5 * _unit(e.ravel())]
    ).astype(np.float32)


def small_gray(image: np.ndarray) -> np.ndarray:
    """Tiny grayscale image used for motion / collision / spin detection."""
    g = cv2.resize(_gray(image), (64, 48), interpolation=cv2.INTER_AREA)
    return g.astype(np.float32)


def _root(des: np.ndarray) -> np.ndarray:
    """RootSIFT: L1-normalise then sqrt (float32, contiguous, unit L2 norm)."""
    des = des.astype(np.float32)
    des = des / (des.sum(axis=1, keepdims=True) + 1e-8)
    return np.ascontiguousarray(np.sqrt(des), dtype=np.float32)


# ============================================================
# AGENT
# ============================================================

class MyAgent(Agent):

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

        self.frames, self.bounds = load_frames(data_dir, subsample=1)
        self.bounds = [tuple(int(x) for x in b) for b in self.bounds]

        print()
        print("=" * 70)
        print("VISUAL NAVIGATION AGENT v6")
        print("=" * 70)
        print(f"Loaded {len(self.frames)} exploration frames")
        print(f"Trajectory bounds: {self.bounds}")

        first = cv2.imread(str(self.frames[0].path))
        self.frame_hw = first.shape[:2] if first is not None else (240, 320)
        self.hann = cv2.createHanningWindow((64, 48), cv2.CV_32F)

        raw_patch, raw_color = self._load_all_features()
        self.mean_patch = raw_patch.mean(axis=0)
        self.mean_color = raw_color.mean(axis=0)
        self.patch_all = self._prep(raw_patch, self.mean_patch)
        self.color_all = self._prep(raw_color, self.mean_color)

        self.sift = cv2.SIFT_create(nfeatures=SIFT_N, contrastThreshold=0.02)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self._load_sift()
        self._load_vlad()

        # goal data (filled by setup)
        self.goal_feats: list = []
        self.goal_P = self.goal_C = self.goal_V = None
        self.z_mu = self.z_sd = None
        self.cands: list[tuple[int, int]] = []
        self.cand_i = 0
        self.cand_results: dict[int, float] = {}
        self.commit = False
        self.cand_start_tick = 0
        self.n_exceptions = 0

        self._set_route(0, self.bounds[0][1] - 1)
        self._reset_state()

    # --------------------------------------------------------
    # features
    # --------------------------------------------------------

    def _load_all_features(self) -> tuple[np.ndarray, np.ndarray]:
        cache = self.data_dir / "appearance_v3.npz"

        if cache.exists():
            try:
                z = np.load(cache)
                if z["patch"].shape[0] == len(self.frames):
                    print("Loaded cached features")
                    return z["patch"], z["color"]
            except Exception:
                pass

        print("Computing features for all exploration frames...")
        patch, color = [], []
        for i, frame in enumerate(self.frames):
            img = cv2.imread(str(frame.path))
            if img is None:
                raise RuntimeError(f"Could not read image: {frame.path}")
            patch.append(describe_patch(img))
            color.append(describe_color(img))
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(self.frames)}")

        patch = np.asarray(patch, dtype=np.float32)
        color = np.asarray(color, dtype=np.float32)
        try:
            np.savez(cache, patch=patch, color=color)
        except OSError:
            pass
        return patch, color

    def _load_sift(self) -> None:
        n = len(self.frames)
        cache = self.data_dir / "sift_v1.npz"

        if cache.exists():
            try:
                z = np.load(cache)
                if z["off"].shape[0] == n + 1:
                    self.sift_off = z["off"]
                    self.sift_pts = z["pts"]
                    self.sift_desc = z["desc"]
                    print("Loaded cached SIFT")
                    return
            except Exception:
                pass

        print("Computing SIFT for all exploration frames (one-off)...")
        pts_l, desc_l, off = [], [], [0]
        for i, frame in enumerate(self.frames):
            g = cv2.imread(str(frame.path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise RuntimeError(f"Could not read image: {frame.path}")
            kp, des = self.sift.detectAndCompute(g, None)
            if des is not None and len(kp) > 0:
                pts_l.append(
                    np.array([[k.pt[0], k.pt[1], k.size] for k in kp], np.float32)
                )
                desc_l.append(np.clip(np.rint(des), 0, 255).astype(np.uint8))
                off.append(off[-1] + len(kp))
            else:
                off.append(off[-1])
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{n}")

        self.sift_off = np.asarray(off, dtype=np.int64)
        self.sift_pts = (
            np.concatenate(pts_l) if pts_l else np.zeros((0, 3), np.float32)
        )
        self.sift_desc = (
            np.concatenate(desc_l) if desc_l else np.zeros((0, 128), np.uint8)
        )
        try:
            np.savez(cache, off=self.sift_off, pts=self.sift_pts, desc=self.sift_desc)
        except OSError:
            pass

    def _frame_feats(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.sift_off[i]), int(self.sift_off[i + 1])
        if b <= a:
            return np.zeros((0, 3), np.float32), np.zeros((0, 128), np.float32)
        return self.sift_pts[a:b], _root(self.sift_desc[a:b])

    def _image_feats(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kp, des = self.sift.detectAndCompute(_gray(image), None)
        if des is None or len(kp) == 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 128), np.float32)
        pts = np.array([[k.pt[0], k.pt[1], k.size] for k in kp], np.float32)
        return pts, _root(des)

    # ---- VLAD built from the cached SIFT ----

    def _set_codebook(self, centers: np.ndarray) -> None:
        self.centers = centers.astype(np.float32)
        self.c2 = 0.5 * (self.centers ** 2).sum(axis=1)

    def _vlad(self, des: np.ndarray) -> np.ndarray:
        if len(des) == 0:
            return np.zeros(VLAD_K * 128, np.float32)
        labels = np.argmax(des @ self.centers.T - self.c2, axis=1)
        v = np.zeros((VLAD_K, 128), np.float32)
        np.add.at(v, labels, des)
        counts = np.bincount(labels, minlength=VLAD_K).astype(np.float32)
        v -= counts[:, None] * self.centers
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
        v = v.ravel()
        v = np.sign(v) * np.sqrt(np.abs(v))
        return (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32)

    def _load_vlad(self) -> None:
        n = len(self.frames)
        cache = self.data_dir / f"vlad_v1_k{VLAD_K}.npz"

        if cache.exists():
            try:
                z = np.load(cache)
                if z["db"].shape[0] == n:
                    self._set_codebook(z["centers"])
                    self.vlad_db = z["db"].astype(np.float32)
                    print("Loaded cached VLAD")
                    return
            except Exception:
                pass

        print("Building VLAD codebook + database (one-off)...")
        total = int(self.sift_off[-1])
        rng = np.random.default_rng(0)
        take = min(VLAD_SAMPLE, total)
        idx = np.sort(rng.choice(total, size=take, replace=False))
        sample = _root(self.sift_desc[idx])
        km = MiniBatchKMeans(
            n_clusters=VLAD_K, batch_size=4096, n_init=3,
            max_iter=100, random_state=0,
        ).fit(sample)
        self._set_codebook(km.cluster_centers_)

        db = np.zeros((n, VLAD_K * 128), np.float32)
        for i in range(n):
            db[i] = self._vlad(self._frame_feats(i)[1])
        self.vlad_db = db
        try:
            np.savez(cache, centers=self.centers, db=db.astype(np.float16))
        except OSError:
            pass

    # ---- SIFT matching ----

    def _match(self, pa, da, pb, db):
        """Similarity-transform match A->B. (inliers, scale, dx, angle) or None."""
        if len(da) < MIN_INL or len(db) < MIN_INL:
            return None
        knn = self.bf.knnMatch(da, db, k=2)
        qi, ti = [], []
        for m in knn:
            if len(m) == 2 and m[0].distance < RATIO * m[1].distance:
                qi.append(m[0].queryIdx)
                ti.append(m[0].trainIdx)
        if len(qi) < MIN_INL:
            return None
        A = np.ascontiguousarray(pa[qi, :2], dtype=np.float32)
        B = np.ascontiguousarray(pb[ti, :2], dtype=np.float32)
        M, mask = cv2.estimateAffinePartial2D(
            A, B, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX,
            maxIters=500, confidence=0.99,
        )
        if M is None or mask is None:
            return None
        s = float(np.hypot(M[0, 0], M[1, 0]))
        ang = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        cx = M[0, 0] * (self.frame_hw[1] / 2) + M[0, 1] * (self.frame_hw[0] / 2) + M[0, 2]
        return int(mask.sum()), s, float(cx - self.frame_hw[1] / 2), ang

    @staticmethod
    def _valid_inl(r) -> int:
        """Inliers of a match, or 0 when scale / rotation are implausible."""
        if r is None:
            return 0
        inl, s, _, ang = r
        if not (0.5 <= s <= 2.0):
            return 0
        if abs(ang) > 20.0:
            return 0
        return int(inl)

    @staticmethod
    def _prep(raw: np.ndarray, mean: np.ndarray) -> np.ndarray:
        v = raw - mean
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return (v / np.maximum(n, 1e-8)).astype(np.float32)

    def _fit_target(self, image: np.ndarray) -> np.ndarray:
        img = _bgr(np.asarray(image))
        h, w = self.frame_hw
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return img

    def _sift_evidence(self) -> np.ndarray:
        """inl[f, k]: verified SIFT inliers between goal view k and exploration frame f."""
        n = len(self.frames)
        K = len(self.goal_feats)
        inl = np.zeros((n, K), np.float32)
        sizes = [len(d) for _, d in self.goal_feats]
        if sum(sizes) == 0:
            return inl

        Dall = np.ascontiguousarray(
            np.concatenate([d for _, d in self.goal_feats], axis=0), dtype=np.float32
        )
        owner = np.repeat(np.arange(K), sizes)
        cnt = np.zeros((n, K), np.float32)

        print("Matching all goal photos against every exploration frame (SIFT)...")
        for f in range(n):
            a, b = int(self.sift_off[f]), int(self.sift_off[f + 1])
            if b - a < 2:
                continue
            F = _root(self.sift_desc[a:b])
            S = Dall @ F.T
            part = np.partition(S, -2, axis=1)
            s1 = part[:, -1]
            s2 = part[:, -2]
            d1 = np.sqrt(np.maximum(2.0 - 2.0 * s1, 0.0))
            d2 = np.sqrt(np.maximum(2.0 - 2.0 * s2, 1e-9))
            ok = d1 < RATIO * d2
            if ok.any():
                cnt[f] = np.bincount(owner[ok], minlength=K)
            if (f + 1) % 800 == 0:
                print(f"  {f + 1}/{n}")

        for k in range(K):
            if sizes[k] < MIN_INL:
                continue
            order = np.argsort(-cnt[:, k])[:TOPN_RANSAC]
            for f in order:
                if cnt[f, k] < MIN_INL:
                    break
                pb, db = self._frame_feats(int(f))
                try:
                    r = self._match(self.goal_feats[k][0], self.goal_feats[k][1], pb, db)
                except Exception:
                    r = None
                inl[int(f), k] = self._valid_inl(r)
        return inl

    # --------------------------------------------------------
    # route / state
    # --------------------------------------------------------

    def _set_route(self, traj: int, goal_node: int, reverse: bool = False) -> None:
        """Route = a recorded trajectory walked forwards or backwards."""
        s, e = self.bounds[traj]
        self.traj_idx = traj
        self.traj_start, self.traj_end = s, e
        self.goal_node = int(goal_node)
        self.reverse = bool(reverse)

        nodes = np.arange(e - 1, s - 1, -1) if reverse else np.arange(s, e)
        self.route_nodes = nodes
        self.goal_idx = int(np.where(nodes == self.goal_node)[0][0])
        self.db = self.patch_all[nodes]
        self.seq_len = 1 if reverse else SEQ_LEN

        acts = []
        for nd in nodes:
            nd = int(nd)
            if not reverse:
                a = ACTION_MAP.get(self.frames[nd].action, Action.IDLE)
            else:
                a = Action.IDLE
                if nd - 1 >= s:
                    prev = ACTION_MAP.get(self.frames[nd - 1].action, Action.IDLE)
                    a = REVERSE_ACT.get(prev, Action.IDLE)
            acts.append(a)
        self.route_actions = acts

    def _node(self, i: int) -> int:
        i = int(np.clip(i, 0, len(self.route_nodes) - 1))
        return int(self.route_nodes[i])

    def _reset_state(self) -> None:
        self.mode = "TRACK"            # TRACK | RECOVER | SCAN

        self.expected = 0
        self.visual_idx = 0
        self.visual_score = 0.0
        self.z_local = 0.0

        self.live_hist: deque = deque(maxlen=SEQ_LEN)
        self.prev_small: np.ndarray | None = None

        self.pending_action: Action | None = None
        self.pending_kind: str | None = None

        self.need_init = True
        self.global_scan = False

        self.block_ticks: deque = deque()
        self.best_expected = 0
        self.last_progress_tick = 0
        self.lost = 0

        self.queue: deque = deque()
        self.scan_ticks = 0
        self.scan_cycle = 0
        self.scan_best = (-1e9, 0, 0.0)
        self.recoveries = getattr(self, "recoveries", 0)

        # final approach
        self.goal_reached = False
        self.final_mode = ""           # WINDOW | UNDO | SPIN | SEEK | REFINE | DONE
        self.final_ticks = 0
        self.final_sim = 0.0
        self.final_inl = 0
        self.flog: list = []           # [pos_score, action, moved, route_idx]
        self.flog_open = False
        self.undo: deque = deque()

        self.spin_log: list = []
        self.spin_p0 = None
        self.spin_prev = None
        self.spin_cos: list = []
        self.spin_min_cos = 1.0
        self.spin_shift = 0.0

        self.seek_thresh = 0.0
        self.seek_hist: deque = deque(maxlen=3)
        self.seek_ticks = 0

        self.ref_state = "start"
        self.ref_base = 0.0
        self.ref_dir = 1
        self.ref_steps = 0
        self.ref_improved = False

        self.tick = getattr(self, "tick", 0)
        self.last_reason = ""

    # ========================================================
    # SETUP
    # ========================================================

    def setup(self, info: SessionInfo) -> None:
        print()
        print("=" * 70)
        print("RUNTIME SETUP")
        print("=" * 70)
        raw_shapes = [tuple(np.asarray(t).shape[:2]) for t in info.targets]
        targets = [self._fit_target(t) for t in info.targets]
        K = len(targets)
        print(f"Received {K} goal views, sizes {raw_shapes} "
              f"(frames are {tuple(self.frame_hw)})")

        tp = self._prep(np.stack([describe_patch(t) for t in targets]), self.mean_patch)
        tc = self._prep(np.stack([describe_color(t) for t in targets]), self.mean_color)
        self.goal_feats = [self._image_feats(t) for t in targets]
        tv = np.stack([self._vlad(f[1]) for f in self.goal_feats])
        self.goal_P, self.goal_C, self.goal_V = tp, tc, tv

        sp = self.patch_all @ tp.T          # (N, K)
        sc = self.color_all @ tc.T
        sv = self.vlad_db @ tv.T
        self.z_mu = np.stack([sv.mean(axis=0), sp.mean(axis=0), sc.mean(axis=0)])
        self.z_sd = np.stack([sv.std(axis=0), sp.std(axis=0), sc.std(axis=0)]) + 1e-8
        mu, sd = self.z_mu, self.z_sd
        Z = ((sv - mu[0]) / sd[0]
             + W_PATCH * (sp - mu[1]) / sd[1]
             + W_COLOR * (sc - mu[2]) / sd[2])

        front = Z[:, 0]
        support = np.zeros_like(front)
        if K > 1:
            for s, e in self.bounds:
                m = np.stack([
                    maximum_filter1d(Z[s:e, t], size=2 * SUPPORT_WIN + 1, mode="nearest")
                    for t in range(1, K)
                ])
                support[s:e] = m.mean(axis=0)
        G = front + W_SUPPORT * support

        kernel = np.ones(GOAL_SMOOTH) / GOAL_SMOOTH
        Gs = np.zeros(len(G))
        for s, e in self.bounds:
            Gs[s:e] = np.convolve(G[s:e], kernel, mode="same")

        # ---- SIFT evidence from ALL four goal photos ----
        inl = self._sift_evidence()
        ev = inl.max(axis=1)
        ev_s = np.zeros_like(ev)
        for s, e in self.bounds:
            ev_s[s:e] = maximum_filter1d(ev[s:e], size=EV_SMOOTH, mode="nearest")
        Hs = Gs + EV_W * np.minimum(ev_s, EV_CAP)

        for k in range(K):
            order = np.argsort(-inl[:, k])[:4]
            txt = ", ".join(f"{int(f)}({int(inl[f, k])})" for f in order if inl[f, k] > 0)
            print(f"SIFT evidence, goal view {k}: {txt or 'none'}")

        def traj_of(n: int) -> int:
            return next(ti for ti, (s, e) in enumerate(self.bounds) if s <= n < e)

        peaks: list[int] = []
        for i in np.argsort(-Hs):
            if all(abs(int(i) - j) > PEAK_SEP for j in peaks):
                peaks.append(int(i))
            if len(peaks) == 12:
                break

        # ---- choose the first candidate ----
        if FORCE_GOAL_NODE is not None:
            first = int(FORCE_GOAL_NODE)
            how = "FORCED node"
        elif FORCE_TRAJECTORY is not None:
            s, e = self.bounds[FORCE_TRAJECTORY]
            first = s + int(np.argmax(Hs[s:e]))
            how = "FORCED trajectory"
        else:
            first = peaks[0]
            how = "AUTO (global descriptors + SIFT evidence, all 4 views)"

        cand_nodes = [first]
        for n in peaks:
            if len(cand_nodes) >= MAX_CANDS:
                break
            if all(abs(n - c) > PEAK_SEP for c in cand_nodes):
                cand_nodes.append(n)
        self.cands = [(traj_of(n), n) for n in cand_nodes]
        self.cand_i = 0
        self.cand_results = {}
        self.commit = False
        self.n_exceptions = 0

        print("Goal candidates (best first):")
        for rank, n in enumerate(cand_nodes, 1):
            kbest = int(np.argmax(inl[max(0, n - 3):n + 4].max(axis=0)))
            print(f"  #{rank} traj {traj_of(n)} node {n}  H={Hs[n]:.2f} "
                  f"global={Gs[n]:.2f} sift_inl={ev_s[n]:.0f} (view {kbest})")

        self.recoveries = 0
        self.tick = 0
        self._set_route(self.cands[0][0], self.cands[0][1])
        self._reset_state()
        self.cand_start_tick = 0

        shown = [(n, f"cand{r}") for r, n in enumerate(cand_nodes, 1)]
        self._dump_montage(targets, shown)

        print()
        print(f"ROUTE [{how}]: trajectory {self.traj_idx}, start {self.traj_start}, "
              f"goal {self.goal_node}, end {self.traj_end - 1}, "
              f"route length {self.goal_idx + 1}")
        print("=" * 70)

    def _dump_montage(self, targets, nodes) -> None:
        try:
            out_dir = Path("debug")
            out_dir.mkdir(exist_ok=True)
            h, w = self.frame_hw

            def tile(img, label):
                t = cv2.resize(_bgr(img), (w, h)).copy()
                cv2.putText(t, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 255, 255), 2)
                return t

            row1 = [tile(t, f"goal view {k}") for k, t in enumerate(targets)]
            row2 = []
            for n, tag in nodes[:len(row1)]:
                img = cv2.imread(str(self.frames[n].path))
                row2.append(tile(img, f"{tag} node {n}"))
            while len(row2) < len(row1):
                row2.append(np.zeros_like(row1[0]))
            cv2.imwrite(str(out_dir / "goal_montage.jpg"),
                        np.vstack([np.hstack(row1), np.hstack(row2)]))
            print("Wrote debug/goal_montage.jpg (top: goal photos, bottom: candidates)")
        except Exception as exc:
            print(f"(montage skipped: {exc})")

    # ========================================================
    # MAIN CONTROL
    # ========================================================

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        """Crash-proof wrapper: an exception never ends the run."""
        try:
            if self.tick >= TOTAL_TICKS - SAFETY_MARGIN:
                return self._checkin("tick budget almost used up")
            return self._act(obs)
        except Exception:
            self.n_exceptions += 1
            print(f"!!! exception #{self.n_exceptions} in act(), continuing:")
            traceback.print_exc()
            self.pending_kind = None
            if self.n_exceptions >= MAX_EXCEPTIONS:
                return self._checkin("too many exceptions")
            return Action.LEFT

    def _act(self, obs: Observation) -> Action | tuple[Action, int]:
        self.tick += 1

        live = self._prep(describe_patch(obs.image), self.mean_patch)
        small = small_gray(obs.image)

        # ---- 1. what did the previous action actually do? ----
        moved = True
        if (
            self.prev_small is not None
            and self.pending_action in (Action.FORWARD, Action.BACKWARD)
        ):
            moved = float(np.mean(np.abs(small - self.prev_small))) > BLOCK_DIFF
        self.prev_small = small

        if self.flog_open and self.flog:
            self.flog[-1][2] = moved
        self.flog_open = False

        if self.pending_kind == "replay":
            if moved:
                self.expected += 1
            elif self.pending_action in (Action.FORWARD, Action.BACKWARD):
                self.block_ticks.append(self.tick)
        self.pending_kind = None

        # ---- 2. final approach ----
        if self.goal_reached:
            return self._final_step(obs.image)

        s_full = self.db @ live
        s_all = s_full[: self.goal_idx + 1]

        # ---- 3. recovery: back up, then spin & re-recognise ----
        if self.mode == "RECOVER":
            if self.queue:
                return self._emit(self.queue.popleft(), "recover")
            self.mode = "SCAN"

        if self.mode == "SCAN":
            action = self._scan_step(s_full if self.global_scan else s_all)
            if action is not None:
                return action

        # ---- 4. tracking ----
        self.live_hist.append(live)

        if self.need_init:
            self.need_init = False
            res = self._localize(0, 0, INIT_SEARCH)
            if res is None or res[1] < INIT_MIN:
                print(f"Start not recognised near the route start "
                      f"(score {0.0 if res is None else res[1]:.3f}); global scan")
                self._begin_global_scan()
                return self._emit(Action.LEFT, "scan")
            self.expected, score, _ = res
            print(f"Initial localisation: node {self._node(self.expected)} "
                  f"score {score:.3f}")
            self.best_expected = self.expected
            self.last_progress_tick = self.tick
        else:
            res = self._localize(self.expected, LOCAL_BACK, LOCAL_FWD)
            if res is not None:
                idx, score, at_exp = res
                self.visual_idx, self.visual_score = idx, score
                if at_exp is not None and idx != self.expected and score >= SNAP_MIN:
                    need = SNAP_MARGIN if idx > self.expected else SNAP_MARGIN_BACK
                    if (
                        score - at_exp > need
                        and not (
                            idx - self.expected > NEAR_FWD
                            and score < FAR_SNAP_MIN
                        )
                    ):
                        self.expected = idx

        self.expected = int(np.clip(self.expected, 0, self.goal_idx))

        lo = max(0, self.expected - 5)
        hi = min(self.goal_idx, self.expected + 5)
        self.z_local = float(
            (s_all[lo:hi + 1].max() - s_all.mean()) / (s_all.std() + 1e-6)
        )
        self.lost = self.lost + 1 if self.z_local < LOST_Z else 0

        # ---- 5. arrival -> final window ----
        if self.expected >= self.goal_idx - FINAL_BEFORE:
            self.goal_reached = True
            self.final_mode = "WINDOW"
            self.flog = []
            self.undo = deque()
            self.final_ticks = 0
            print(f"Near goal node {self.goal_node} at tick {self.tick} "
                  f"(route node {self._node(self.expected)}); "
                  f"starting final window "
                  f"[candidate {self.cand_i + 1}/{len(self.cands)}"
                  f"{', COMMIT' if self.commit else ''}]")
            return self._final_step(obs.image)

        # ---- 6. trouble? ----
        if self.expected > self.best_expected:
            self.best_expected = self.expected
            self.last_progress_tick = self.tick

        while self.block_ticks and self.tick - self.block_ticks[0] > BLOCK_WINDOW:
            self.block_ticks.popleft()

        if self.tick - self.cand_start_tick > CAND_TICKS:
            print(f"Candidate {self.cand_i + 1} timed out after {CAND_TICKS} ticks")
            return self._candidate_failed(-1.0)

        reason = None
        if len(self.block_ticks) >= BLOCK_COUNT:
            reason = "blocked"
        elif self.tick - self.last_progress_tick > WATCHDOG:
            reason = "no progress"
        elif self.lost >= LOST_TICKS:
            reason = "lost"

        if reason is not None:
            return self._start_recovery(reason)

        # ---- 7. replay the recorded action at this node ----
        action = self.route_actions[min(self.expected, len(self.route_actions) - 1)]

        if self.tick % PRINT_EVERY == 0:
            print(
                f"tick={self.tick:5d} "
                f"node={self._node(self.expected):4d} "
                f"visual={self._node(self.visual_idx):4d} "
                f"match={self.visual_score:.3f} z={self.z_local:.1f} "
                f"action={action.name if hasattr(action, 'name') else action} "
                f"blocked={len(self.block_ticks)} lost={self.lost}"
            )

        return self._emit(action, "replay")

    # ========================================================
    # CANDIDATE MANAGEMENT
    # ========================================================

    def _begin_global_scan(self) -> None:
        self.global_scan = True
        self.mode = "SCAN"
        self.scan_ticks = 0
        self.scan_cycle = 0
        self.scan_best = (-1e9, 0, 0.0)
        self.block_ticks.clear()
        self.lost = 0
        self.last_progress_tick = self.tick

    def _switch_candidate(self, i: int, commit: bool = False) -> Action:
        traj, node = self.cands[i]
        print(f"[CANDIDATE {i + 1}/{len(self.cands)}{' COMMIT' if commit else ''}] "
              f"trajectory {traj}, goal node {node}; results so far: "
              f"{ {k + 1: round(v, 1) for k, v in self.cand_results.items()} }")
        self.cand_i = i
        self.commit = commit
        self._set_route(traj, node)            # forward route; direction decided on relocalisation
        self._reset_state()
        self.need_init = False
        self._begin_global_scan()
        self.cand_start_tick = self.tick
        return self._emit(Action.LEFT, "scan")

    def _after_unverified(self, score: float) -> Action | None:
        """Current candidate failed. Returns the next action, or None = stay here."""
        self.cand_results[self.cand_i] = score
        remaining = [j for j in range(len(self.cands)) if j not in self.cand_results]
        if remaining:
            return self._switch_candidate(remaining[0])
        best = max(self.cand_results, key=lambda j: self.cand_results[j])
        print(f"No candidate verified. Scores: "
              f"{ {k + 1: round(v, 1) for k, v in self.cand_results.items()} }; "
              f"going back to candidate {best + 1}")
        if best == self.cand_i:
            return None
        return self._switch_candidate(best, commit=True)

    def _candidate_failed(self, score: float) -> Action:
        if self.commit:
            return self._checkin("commit candidate timed out")
        act = self._after_unverified(score)
        if act is None:
            return self._switch_candidate(0, commit=True)
        return act

    # ========================================================
    # FINAL APPROACH
    # ========================================================

    def _checkin(self, why: str) -> Action:
        print(f"*** CHECKIN ({why}) at tick {self.tick} ***")
        return Action.CHECKIN

    @staticmethod
    def _turn(d: int) -> Action:
        return Action.LEFT if d > 0 else Action.RIGHT

    def _view_eval(self, image: np.ndarray):
        """Standardised similarity z[k] and verified SIFT inliers inl[k] to each goal view."""
        p = self._prep(describe_patch(image), self.mean_patch)
        c = self._prep(describe_color(image), self.mean_color)
        pts, des = self._image_feats(image)
        v = self._vlad(des)
        mu, sd = self.z_mu, self.z_sd
        z = ((self.goal_V @ v - mu[0]) / sd[0]
             + W_PATCH * (self.goal_P @ p - mu[1]) / sd[1]
             + W_COLOR * (self.goal_C @ c - mu[2]) / sd[2])
        K = len(self.goal_feats)
        inl = np.zeros(K, np.float32)
        for k in range(K):
            try:
                r = self._match(self.goal_feats[k][0], self.goal_feats[k][1], pts, des)
            except Exception:
                r = None
            inl[k] = self._valid_inl(r)
        return z, inl, p

    @staticmethod
    def _pos_score(z: np.ndarray, inl: np.ndarray) -> float:
        """Heading-independent 'am I at the goal place' score (best of the four views)."""
        return float(z.max() + POS_INL_W * min(float(inl.max()), INL_CAP))

    @staticmethod
    def _front_score(z: np.ndarray, inl: np.ndarray) -> float:
        """How well the live view matches the FRONT goal photo."""
        return float(z[0] + POS_INL_W * min(float(inl[0]), INL_CAP))

    def _final_step(self, image: np.ndarray) -> Action:
        mode = self.final_mode
        if mode == "DONE":
            return self._checkin("position verified, heading aligned")
        if mode == "UNDO":
            if self.undo:
                return self._emit(self.undo.popleft(), "undo")
            self._begin_spin()
            mode = "SPIN"
        if mode == "SPIN":
            return self._spin_step(image)
        if mode == "SEEK":
            return self._seek_step(image)
        if mode == "REFINE":
            z, inl, _ = self._view_eval(image)
            return self._refine_step(self._front_score(z, inl))
        return self._window_step(image)

    # ---- phase 1: replay a window around the goal node, find best position ----

    def _window_step(self, image: np.ndarray) -> Action:
        self.final_ticks += 1
        z, inl, _ = self._view_eval(image)
        pos = self._pos_score(z, inl)
        self.final_sim = pos
        self.final_inl = int(inl.max())
        last = len(self.db) - 1
        window_done = (
            self.expected >= self.goal_idx + FINAL_AFTER
            or self.expected >= last
            or self.final_ticks >= FINAL_MAX_TICKS
        )
        print(f"  window {self.final_ticks:2d} node={self._node(self.expected)} "
              f"pos={pos:.2f} zmax={z.max():.1f} inl={self.final_inl}")

        if window_done:
            self.flog.append([pos, None, True, self.expected])
            return self._finish_window(image)

        idx = min(self.expected, last)
        action = self.route_actions[idx]
        self.flog.append([pos, action, True, self.expected])
        self.flog_open = True
        return self._emit(action, "replay")

    def _finish_window(self, image: np.ndarray) -> Action:
        pos = np.array([e[0] for e in self.flog], dtype=np.float64)
        exps = np.array([e[3] for e in self.flog], dtype=np.float64)
        k = np.ones(3)
        smooth = np.convolve(pos, k, "same") / np.convolve(np.ones(len(pos)), k, "same")
        score = smooth - FINAL_PRIOR * np.abs(exps - self.goal_idx)
        best = int(np.argmax(score))
        print(f"Final window: {len(pos)} views, best #{best} "
              f"(route node {self._node(int(exps[best]))}, pos {pos[best]:.2f}); "
              f"backing up to it")

        undo = []
        for j in range(len(self.flog) - 2, best - 1, -1):
            action, mv = self.flog[j][1], self.flog[j][2]
            if mv and action in REVERSE_ACT:
                undo.append(REVERSE_ACT[action])
        self.undo = deque(undo)
        self.final_mode = "UNDO"
        if self.undo:
            return self._emit(self.undo.popleft(), "undo")
        self._begin_spin()
        return self._spin_step(image)

    # ---- phase 2: 360 degree spin = verification + heading survey ----

    def _begin_spin(self) -> None:
        self.final_mode = "SPIN"
        self.spin_log = []
        self.spin_p0 = None
        self.spin_prev = None
        self.spin_cos = []
        self.spin_min_cos = 1.0
        self.spin_shift = 0.0
        print("Spinning to verify the place and find the goal heading...")

    def _spin_step(self, image: np.ndarray) -> Action:
        z, inl, p = self._view_eval(image)
        t = len(self.spin_log)
        if self.spin_p0 is None:
            self.spin_p0 = p
        cos = float(p @ self.spin_p0)
        cur = small_gray(image)
        if self.spin_prev is not None:
            try:
                (dx, _dy), _resp = cv2.phaseCorrelate(self.spin_prev, cur, self.hann)
                self.spin_shift += abs(float(dx)) * (self.frame_hw[1] / 64.0)
            except Exception:
                pass
        self.spin_prev = cur
        if t > 0:
            self.spin_min_cos = min(self.spin_min_cos, cos)

        returned = (
            t >= SPIN_MIN
            and self.spin_shift >= SPIN_REV_WIDTHS * self.frame_hw[1]
            and self.spin_min_cos < SPIN_DIVERGE
            and cos >= SPIN_RETURN
        )
        if returned or t >= SPIN_MAX:
            print(f"  spin finished after {t} turns "
                  f"({'full turn detected' if returned else 'cap reached'})")
            return self._spin_done(image)

        f = self._front_score(z, inl)
        self.spin_log.append((f, z, inl))
        self.final_sim = f
        self.final_inl = int(inl.max())
        if t % 5 == 0:
            print(f"  spin {t:3d} front={f:.2f} inl={[int(x) for x in inl]} "
                  f"cos0={cos:.2f} shift={self.spin_shift:.0f}px")
        return self._emit(Action.LEFT, "spin")

    def _spin_done(self, image: np.ndarray) -> Action:
        fs = np.array([e[0] for e in self.spin_log], dtype=np.float64)
        Zs = np.stack([e[1] for e in self.spin_log])
        Is = np.stack([e[2] for e in self.spin_log])
        max_inl = Is.max(axis=0)
        max_z = Zs.max(axis=0)
        n_ok = int((max_inl >= VERIFY_INL).sum())
        verified = n_ok >= VERIFY_VIEWS or float(max_inl.max()) >= VERIFY_STRONG
        score = float(np.minimum(max_inl, 60).sum() + np.maximum(max_z, 0).sum())
        print(f"SPIN RESULT candidate {self.cand_i + 1}: max inliers per view "
              f"{[int(x) for x in max_inl]}, max z {[round(float(x), 1) for x in max_z]}, "
              f"views seen {n_ok}, score {score:.1f}, "
              f"{'VERIFIED' if verified else 'not verified'}"
              f"{' (commit)' if self.commit else ''}")

        if verified or self.commit:
            self.cand_results[self.cand_i] = score
        else:
            act = self._after_unverified(score)
            if act is not None:
                return act

        # ---- align heading: rotate LEFT until the front photo matches again ----
        k = np.ones(3)
        sm = np.convolve(fs, k, "same") / np.convolve(np.ones(len(fs)), k, "same")
        peak = float(sm.max())
        med = float(np.median(sm))
        self.seek_thresh = med + SEEK_FRAC * (peak - med)
        self.seek_hist = deque(maxlen=3)
        self.seek_ticks = 0
        self.final_mode = "SEEK"
        print(f"Aligning heading: front score peak {peak:.2f}, median {med:.2f}, "
              f"seek threshold {self.seek_thresh:.2f}")
        return self._seek_step(image)

    # ---- phase 3: turn to the front heading, then fine-tune ----

    def _seek_step(self, image: np.ndarray) -> Action:
        z, inl, _ = self._view_eval(image)
        s = self._front_score(z, inl)
        self.final_sim = s
        self.final_inl = int(inl.max())
        self.seek_hist.append(s)
        self.seek_ticks += 1
        cur = float(np.mean(self.seek_hist))
        if cur >= self.seek_thresh or self.seek_ticks >= SEEK_MAX:
            print(f"  heading found after {self.seek_ticks} turns "
                  f"(front score {s:.2f}); fine-tuning")
            self.final_mode = "REFINE"
            self.ref_state = "start"
            return self._refine_step(s)
        return self._emit(Action.LEFT, "seek")

    def _refine_step(self, s: float) -> Action:
        """Greedy 1-D search on the heading using the front-photo score."""
        st = self.ref_state
        if st == "start":
            self.ref_base = s
            self.ref_dir = 1
            self.ref_steps = 1
            self.ref_improved = False
            self.ref_state = "probe"
            return self._emit(self._turn(1), "refine")
        if st == "prep":
            self.ref_state = "probe"
            return self._emit(self._turn(-1), "refine")

        # probe
        if s > self.ref_base + REFINE_EPS and self.ref_steps < REFINE_MAX:
            self.ref_base = s
            self.ref_improved = True
            self.ref_steps += 1
            return self._emit(self._turn(self.ref_dir), "refine")
        if self.ref_improved:
            self.final_mode = "DONE"
            return self._emit(self._turn(-self.ref_dir), "refine")
        if self.ref_dir == 1:
            self.ref_dir = -1
            self.ref_steps = 1
            self.ref_state = "prep"
            return self._emit(self._turn(-1), "refine")
        self.final_mode = "DONE"
        return self._emit(self._turn(1), "refine")

    # ========================================================
    # RECOVERY / SCAN
    # ========================================================

    def _start_recovery(self, reason: str) -> Action:
        self.recoveries += 1
        self.last_reason = reason
        print(f"[RECOVERY #{self.recoveries}] reason={reason} "
              f"tick={self.tick} node={self._node(self.expected)}")

        self.mode = "RECOVER"
        self.queue = deque([Action.BACKWARD] * BACK_STEPS)
        self.scan_ticks = 0
        self.scan_cycle = 0
        self.scan_best = (-1e9, self.expected, 0.0)
        self.block_ticks.clear()
        self.lost = 0
        return self._emit(self.queue.popleft(), "recover")

    def _scan_step(self, s: np.ndarray) -> Action | None:
        """One tick of spin-and-recognise. Returns None when finished."""
        lo = 0 if self.global_scan else max(0, self.expected - SCAN_BACK)
        window = s[lo:]
        k = int(np.argmax(window))
        best = float(window[k])
        z = (best - float(window.mean())) / (float(window.std()) + 1e-6)

        if z > self.scan_best[0]:
            self.scan_best = (z, lo + k, best)
        self.scan_ticks += 1

        if z >= ACCEPT_Z:
            self._accept(lo + k, z, "recognised")
            return None

        if self.scan_ticks >= SCAN_MAX:
            max_cycles = SCAN_CYCLES + (3 if self.global_scan else 0)
            if (
                self.scan_cycle + 1 >= max_cycles
                or self.scan_best[0] >= WEAK_Z
            ):
                self._accept(self.scan_best[1], self.scan_best[0], "best view")
                return None

            self.scan_cycle += 1
            self.scan_ticks = 0
            self.scan_best = (-1e9, self.expected, 0.0)
            self.mode = "RECOVER"
            self.queue = deque([Action.FORWARD] * SCAN_ADVANCE)
            return self._emit(self.queue.popleft(), "recover")

        return self._emit(Action.LEFT, "scan")

    def _accept(self, idx: int, z: float, how: str) -> None:
        if self.global_scan:
            # idx is in the current (forward) route; pick the direction that reaches the goal
            orig = int(self.route_nodes[idx]) - self.traj_start
            goal_orig = self.goal_node - self.traj_start
            want_rev = orig > goal_orig
            if want_rev != self.reverse:
                self._set_route(self.traj_idx, self.goal_node, reverse=want_rev)
            idx = int(np.where(self.route_nodes == self.traj_start + orig)[0][0])
            self.global_scan = False
            print(f"  global relocalisation ({how}): trajectory {self.traj_idx} "
                  f"node {self.traj_start + orig} z={z:.1f}, "
                  f"driving {'BACKWARDS' if self.reverse else 'forwards'} to goal "
                  f"{self.goal_node}")
        self.expected = int(np.clip(idx, 0, self.goal_idx))
        self.best_expected = self.expected
        self.last_progress_tick = self.tick
        self.live_hist.clear()
        self.block_ticks.clear()
        self.lost = 0
        self.mode = "TRACK"
        print(f"  relocalised ({how}): node {self._node(self.expected)} z={z:.1f}")

    # ========================================================
    # HELPERS
    # ========================================================

    def _emit(self, action: Action, kind: str) -> Action:
        self.pending_action = action
        self.pending_kind = kind
        return action

    def _localize(
        self, center: int, back: int, fwd: int
    ) -> tuple[int, float, float | None] | None:
        """Temporal-window match of the live history against the route.

        Returns (best_idx, best_score, score_at_center).
        """
        length = min(len(self.live_hist), self.seq_len)
        if length == 0:
            return None

        live = np.stack(list(self.live_hist)[-length:])          # (L, D)
        w = np.arange(1, length + 1, dtype=np.float32)
        w /= w.sum()

        lo = max(length - 1, center - back)
        hi = min(self.goal_idx, center + fwd)
        if hi < lo:
            return None

        sims = self.db[lo - (length - 1):hi + 1] @ live.T        # (n+L-1, L)
        n = hi - lo + 1

        scores = np.zeros(n, dtype=np.float32)
        for j in range(length):
            scores += w[j] * sims[j:j + n, j]

        k = int(np.argmax(scores))
        at_center = float(scores[center - lo]) if lo <= center <= hi else None
        return lo + k, float(scores[k]), at_center

    # ========================================================
    # HUD / FINISH
    # ========================================================

    def hud(self) -> list[str]:
        mode = f"FINAL {self.final_mode}" if self.goal_reached else self.mode
        lines = [
            f"trajectory {self.traj_idx}{' (reverse)' if self.reverse else ''}",
            f"node: {self._node(self.expected)}",
            f"visual: {self._node(self.visual_idx)}",
            f"goal: {self.goal_node}  (cand {self.cand_i + 1}/{max(1, len(self.cands))})",
            f"match: {self.visual_score:.3f}  z: {self.z_local:.1f}",
            f"recoveries: {self.recoveries}",
            mode,
        ]
        if self.goal_reached:
            lines.append(f"score: {self.final_sim:.2f}  inl: {self.final_inl}")
        return lines

    def finish(self, result=None) -> None:
        print()
        print("=" * 70)
        print("NAVIGATION FINISHED")
        print("=" * 70)
        print(f"Trajectory : {self.traj_idx}")
        print(f"Goal node  : {self.goal_node}")
        print(f"Final node : {self._node(self.expected)}")
        print(f"Ticks      : {self.tick}")
        print(f"Recoveries : {self.recoveries}")
        print(f"Candidates : {self.cands}")
        print(f"Results    : {self.cand_results}")
        print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    args = cli.parser(__doc__).parse_args()
    challenge_id = cli.challenge(args)

    if isinstance(challenge_id, str) and challenge_id.startswith("local:"):
        local_id = challenge_id.split(":", 1)[1]
        data_dir = Path("data") / f"local-{local_id}"
    else:
        data_dir = Path(challenge_id)

    print(f"Using exploration data: {data_dir}")

    run(
        MyAgent(data_dir),
        challenge_id=challenge_id,
        **cli.run_options(args),
    )
