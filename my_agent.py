"""Closed-loop route-following agent for the Visual Navigation Challenge (v4).

  1. Goal finding: the FRONT goal photo is scored against every exploration frame
     with three independent global descriptors (VLAD, patch, colour), fused as
     z-scores. The other three goal photos only add a small bonus when they show
     up near a candidate. A montage of goal photos + best candidates is written to
     debug/goal_montage.jpg so you can check the choice by eye.
  2. Route following: replay the recorded actions of the chosen trajectory while
     checking the camera (advance only when the robot really moved, detect
     blocked / stuck / lost, back up and spin to relocalise).
  3. Target verification: continuously compare the live image against all
     professor-provided target views using SIFT + RANSAC geometry.
  4. Final approach: inspect a short route window around the best goal candidate,
     then scan locally. CHECKIN is allowed only after target geometry is confirmed.
"""
from __future__ import annotations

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

# Manual overrides for local experiments (win over everything). None = automatic.
FORCE_TRAJECTORY: int | None = None
FORCE_GOAL_NODE: int | None = None

# --- goal scoring ---------------------------------------------
GOAL_SMOOTH = 5           # smoothing window (frames)
W_PATCH = 0.5             # weight of patch z-score next to VLAD z-score
W_COLOR = 0.5             # weight of colour z-score
W_SUPPORT = 0.3           # weight of the other three goal photos
SUPPORT_WIN = 40          # they must appear within +-this many frames

SIFT_N = 300              # SIFT keypoints kept per frame
VLAD_K = 64               # VLAD codebook size
VLAD_SAMPLE = 150000      # descriptors used to fit the codebook
RATIO = 0.8               # SIFT diagnostics only
RANSAC_PX = 8.0
MIN_INL = 8

# --- target verification --------------------------------------
TARGET_MIN_INLIERS = 10
TARGET_STRONG_INLIERS = 24
TARGET_MIN_SCALE = 0.65
TARGET_MAX_SCALE = 1.80
TARGET_MAX_DX = 140.0
TARGET_CHECK_EVERY = 2
TARGET_CONFIRMATIONS = 2
TARGET_RECENT = 5

# --- tracking -------------------------------------------------
INIT_SEARCH = 80
SEQ_LEN = 3
LOCAL_BACK = 15
LOCAL_FWD = 50
NEAR_FWD = 20
SNAP_MARGIN = 0.08
SNAP_MIN = 0.15
FAR_SNAP_MIN = 0.35

# --- final approach -------------------------------------------
FINAL_BEFORE = 6          # window starts this many route nodes before the goal
FINAL_AFTER = 5           # ... and ends this many after it
FINAL_MAX_TICKS = 40      # hard cap on the window
FINAL_PRIOR = 0.01        # per-node penalty for straying from the goal node

# --- trouble detection ----------------------------------------
BLOCK_DIFF = 0.3
BLOCK_COUNT = 4
BLOCK_WINDOW = 40
WATCHDOG = 100
LOST_Z = 1.5
LOST_TICKS = 24
MAX_RECOVERIES = 12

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
    """Tiny grayscale image used only for motion / collision detection."""
    g = cv2.resize(_gray(image), (64, 48), interpolation=cv2.INTER_AREA)
    return g.astype(np.float32)


def _root(des: np.ndarray) -> np.ndarray:
    """RootSIFT: L1-normalise then sqrt (float32, contiguous)."""
    des = des.astype(np.float32)
    des = des / (des.sum(axis=1, keepdims=True) + 1e-8)
    return np.ascontiguousarray(np.sqrt(des), dtype=np.float32)


def _zc(x: np.ndarray) -> np.ndarray:
    """z-score every column over all frames."""
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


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
        print("VISUAL NAVIGATION AGENT v4")
        print("=" * 70)
        print(f"Loaded {len(self.frames)} exploration frames")
        print(f"Trajectory bounds: {self.bounds}")

        first = cv2.imread(str(self.frames[0].path))
        self.frame_hw = first.shape[:2] if first is not None else (240, 320)

        raw_patch, raw_color = self._load_all_features()
        self.mean_patch = raw_patch.mean(axis=0)
        self.mean_color = raw_color.mean(axis=0)
        self.patch_all = self._prep(raw_patch, self.mean_patch)
        self.color_all = self._prep(raw_color, self.mean_color)

        self.sift = cv2.SIFT_create(nfeatures=SIFT_N, contrastThreshold=0.02)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self._load_sift()
        self._load_vlad()

        self.goal_vecs = None
        self.goal_sift = (np.zeros((0, 3), np.float32), np.zeros((0, 128), np.float32))
        self.goal_sift_views: list[tuple[np.ndarray, np.ndarray]] = []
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
        """SIFT keypoints/descriptors of every exploration frame (cached)."""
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

    # ---- SIFT matching (diagnostics only) ----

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

    def _diag_sift(self, node: int) -> str:
        try:
            pb, db = self._frame_feats(node)
            r = self._match(self.goal_sift[0], self.goal_sift[1], pb, db)
        except Exception:
            return "n/a"
        if r is None:
            return "none"
        return f"inl={r[0]} s={r[1]:.2f} dx={r[2]:+.0f}"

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

    # --------------------------------------------------------
    # route / state
    # --------------------------------------------------------

    def _set_route(self, traj: int, goal_node: int) -> None:
        self.traj_idx = traj
        self.traj_start, self.traj_end = self.bounds[traj]
        self.goal_node = int(goal_node)
        self.goal_idx = self.goal_node - self.traj_start
        self.db = self.patch_all[self.traj_start:self.traj_end]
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

        self.block_ticks: deque = deque()
        self.best_expected = 0
        self.last_progress_tick = 0
        self.lost = 0

        self.queue: deque = deque()
        self.scan_ticks = 0
        self.scan_cycle = 0
        self.scan_best = (-1e9, 0, 0.0)
        self.recoveries = 0

        # Verified final-search state.  None of these states performs CHECKIN.
        self.goal_reached = False
        self.final_mode = ""
        self.final_ticks = 0
        self.final_sim = 0.0
        self.flog: list = []           # [sim, action, moved, route_idx]
        self.flog_open = False
        self.final_undo: deque = deque()
        self.final_scan_ticks = 0
        self.final_search_done = False

        # Target evidence from recent camera frames.
        self.target_recent: deque = deque(maxlen=TARGET_RECENT)
        self.target_last_report = -999999

        self.tick = 0
        self.last_reason = ""

    def setup(self, info: SessionInfo) -> None:
        print()
        print("=" * 70)
        print("RUNTIME SETUP")
        print("=" * 70)
        raw_shapes = [tuple(np.asarray(t).shape[:2]) for t in info.targets]
        targets = [self._fit_target(t) for t in info.targets]
        print(f"Received {len(targets)} goal views, sizes {raw_shapes} "
              f"(frames are {tuple(self.frame_hw)})")

        # ---- per-target similarity to every exploration frame ----
        tp = self._prep(np.stack([describe_patch(t) for t in targets]), self.mean_patch)
        tc = self._prep(np.stack([describe_color(t) for t in targets]), self.mean_color)
        tv = np.stack([self._vlad(self._image_feats(t)[1]) for t in targets])

        sp = self.patch_all @ tp.T          # (N, T)
        sc = self.color_all @ tc.T
        sv = self.vlad_db @ tv.T
        Z = _zc(sv) + W_PATCH * _zc(sp) + W_COLOR * _zc(sc)

        front = Z[:, 0]
        support = np.zeros_like(front)
        if Z.shape[1] > 1:
            for s, e in self.bounds:
                m = np.stack([
                    maximum_filter1d(Z[s:e, t], size=2 * SUPPORT_WIN + 1, mode="nearest")
                    for t in range(1, Z.shape[1])
                ])
                support[s:e] = m.mean(axis=0)
        G = front + W_SUPPORT * support

        kernel = np.ones(GOAL_SMOOTH) / GOAL_SMOOTH

        def smooth(score: np.ndarray) -> np.ndarray:
            out = np.zeros(len(score))
            for s, e in self.bounds:
                out[s:e] = np.convolve(score[s:e], kernel, mode="same")
            return out

        def best_per_traj(score: np.ndarray):
            sm = smooth(score)
            res = []
            for ti, (s, e) in enumerate(self.bounds):
                k = int(np.argmax(sm[s:e]))
                res.append((float(sm[s + k]), ti, s + k))
            res.sort(reverse=True)
            return res, sm

        for name, vec in (("vlad", sv[:, 0]), ("patch", sp[:, 0]),
                          ("color", sc[:, 0]), ("fused", G)):
            res, _ = best_per_traj(vec)
            print(f"Goal candidates [{name} front]: "
                  + ", ".join(f"traj {t}: node {n}" for _, t, n in res))

        res, Gs = best_per_traj(G)

        # peak-suppressed list of the best places overall
        peaks: list[int] = []
        for i in np.argsort(-Gs):
            if all(abs(int(i) - j) > 40 for j in peaks):
                peaks.append(int(i))
            if len(peaks) == 5:
                break

        self.goal_sift = self._image_feats(targets[0])
        print("Top fused candidates:")
        for rank, n in enumerate(peaks[:4], 1):
            t = next(ti for ti, (s, e) in enumerate(self.bounds) if s <= n < e)
            print(f"  #{rank} traj {t} node {n}  fused={Gs[n]:.2f} "
                  f"vlad_z={_zc(sv)[n, 0]:.1f}  sift: {self._diag_sift(n)}")

        # ---- choose the route ----
        # Evaluate geometric evidence on more than just the top 5 appearance
        # peaks.  This is important because the true target can be visually
        # similar to other frames and may not be the #1 fused appearance peak.
        peaks: list[int] = []
        for i in np.argsort(-Gs):
            ii = int(i)
            if all(abs(ii - j) > 25 for j in peaks):
                peaks.append(ii)
            if len(peaks) >= 30:
                break

        self.goal_sift_views = [self._image_feats(t) for t in targets]
        self.goal_sift = self.goal_sift_views[0]

        print("Top appearance candidates + geometric target evidence:")
        geom_rows = []
        for rank, n in enumerate(peaks, 1):
            ti = next(ti for ti, (s, e) in enumerate(self.bounds) if s <= n < e)
            pb, db = self._frame_feats(n)
            hits = []
            for vi, (pa, da) in enumerate(self.goal_sift_views):
                r = self._match(pa, da, pb, db)
                if r is not None:
                    inl, scale, dx, _ = r
                    if (
                        TARGET_MIN_SCALE <= scale <= TARGET_MAX_SCALE
                        and abs(dx) <= TARGET_MAX_DX
                    ):
                        hits.append((int(inl), vi, float(scale), float(dx)))
            hits.sort(reverse=True)
            best_inl = hits[0][0] if hits else 0
            multi = sum(1 for h in hits if h[0] >= TARGET_MIN_INLIERS)
            geom_rows.append((multi, best_inl, float(Gs[n]), n, ti, hits))

            if rank <= 12:
                print(
                    f"  #{rank:2d} traj {ti} node {n} "
                    f"fused={Gs[n]:.2f} geom_best={best_inl} "
                    f"geom_views={multi} sift={self._diag_sift(n)}"
                )

        if FORCE_GOAL_NODE is not None:
            node = int(FORCE_GOAL_NODE)
            traj = next(i for i, (s, e) in enumerate(self.bounds) if s <= node < e)
            how = "FORCED node"
        elif FORCE_TRAJECTORY is not None:
            traj = int(FORCE_TRAJECTORY)
            node = next(n for _, t, n in res if t == traj)
            how = "FORCED trajectory"
        else:
            # Strong multi-view geometry wins.  Otherwise prefer a strong
            # single geometric match.  If neither exists, use fused appearance.
            strong_multi = [r for r in geom_rows if r[0] >= 2]
            strong_single = [r for r in geom_rows if r[1] >= TARGET_MIN_INLIERS]

            if strong_multi:
                strong_multi.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
                _, _, _, node, traj, _ = strong_multi[0]
                how = "AUTO multi-view geometry"
            elif strong_single:
                strong_single.sort(key=lambda r: (r[1], r[2]), reverse=True)
                _, _, _, node, traj, _ = strong_single[0]
                how = "AUTO geometric verification"
            else:
                _, traj, node = res[0]
                how = "AUTO fused appearance"

        self._set_route(traj, int(node))
        self._reset_state()
        self.goal_vecs = (tp[0], tc[0], tv[0])

        shown = [(self.goal_node, "CHOSEN")]
        for n in peaks[:7]:
            if n != self.goal_node:
                shown.append((n, "cand"))
        self._dump_montage(targets, shown)

        print()
        print(
            f"ROUTE [{how}]: trajectory {self.traj_idx}, "
            f"start {self.traj_start}, goal {self.goal_node}, "
            f"end {self.traj_end - 1}, route length {self.goal_idx + 1}"
        )
        print("=" * 70)

    def _dump_montage(self, targets, nodes) -> None:
        """debug/goal_montage.jpg: goal photos on top, candidate frames below."""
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
        except Exception as exc:  # debug aid only
            print(f"(montage skipped: {exc})")

    # ========================================================
    # MAIN CONTROL
    # ========================================================
    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        self.tick += 1

        live = self._prep(describe_patch(obs.image), self.mean_patch)
        small = small_gray(obs.image)

        # ---- 1. Measure whether the previous command produced motion ----
        moved = True
        if (
            self.prev_small is not None
            and self.pending_action in (Action.FORWARD, Action.BACKWARD)
        ):
            moved = (
                float(np.mean(np.abs(small - self.prev_small)))
                > BLOCK_DIFF
            )
        self.prev_small = small

        if self.flog_open and self.flog:
            self.flog[-1][2] = moved
        self.flog_open = False

        if self.pending_kind == "replay":
            if moved:
                self.expected += 1
            elif self.pending_action == Action.FORWARD:
                self.block_ticks.append(self.tick)
        self.pending_kind = None

        # ---- 2. TARGET DETECTION: the only thing allowed to CHECKIN ----
        if self.tick % TARGET_CHECK_EVERY == 0:
            hit = self._target_detect(obs.image)
            if hit is not None:
                view, inliers, scale, dx = hit
                self.target_recent.append((self.tick, view, inliers))

                same_view = sum(
                    1 for _, v, n in self.target_recent
                    if v == view and n >= TARGET_MIN_INLIERS
                )
                distinct_views = len({
                    v for _, v, n in self.target_recent
                    if n >= TARGET_MIN_INLIERS
                })

                if self.tick - self.target_last_report >= 20:
                    print(
                        f"[TARGET] view={view} inliers={inliers} "
                        f"scale={scale:.2f} dx={dx:+.0f} "
                        f"same={same_view}/{TARGET_CONFIRMATIONS} "
                        f"distinct={distinct_views}"
                    )
                    self.target_last_report = self.tick

                if (
                    inliers >= TARGET_STRONG_INLIERS
                    or same_view >= TARGET_CONFIRMATIONS
                    or distinct_views >= 2
                ):
                    print()
                    print("=" * 70)
                    print("*** CHECKIN (TARGET CONFIRMED) ***")
                    print(
                        f"tick={self.tick} target_view={view} "
                        f"inliers={inliers} scale={scale:.2f} dx={dx:+.0f}"
                    )
                    print("=" * 70)
                    return Action.CHECKIN
            else:
                # A missed frame breaks consecutive confirmation, but keep
                # other recent evidence for the multi-view test.
                self.target_recent.append((self.tick, -1, 0))

        # ---- 3. Recovery actions already in progress ----
        if self.mode == "RECOVER":
            if self.queue:
                return self._emit(self.queue.popleft(), "recover")
            self.mode = "SCAN"

        if self.mode == "SCAN":
            s_all = self.db @ live
            action = self._scan_step(s_all)
            if action is not None:
                return action

        # ---- 4. Normal closed-loop tracking up to the goal waypoint ----
        self.live_hist.append(live)

        if self.need_init:
            res = self._localize(0, 0, INIT_SEARCH)
            if res is not None:
                self.expected, score, _ = res
                print(
                    f"Initial localisation: node "
                    f"{self.traj_start + self.expected} score {score:.3f}"
                )
            self.need_init = False
            self.best_expected = self.expected
            self.last_progress_tick = self.tick
        else:
            res = self._localize(self.expected, LOCAL_BACK, LOCAL_FWD)
            if res is not None:
                idx, score, at_exp = res
                self.visual_idx, self.visual_score = idx, score
                if (
                    at_exp is not None
                    and idx >= self.expected
                    and score - at_exp > SNAP_MARGIN
                    and score >= SNAP_MIN
                    and not (
                        idx - self.expected > NEAR_FWD
                        and score < FAR_SNAP_MIN
                    )
                ):
                    self.expected = idx

        self.expected = int(np.clip(self.expected, 0, self.goal_idx))

        lo = max(0, self.expected - 5)
        hi = min(self.goal_idx, self.expected + 5)
        route_scores = self.db[: self.goal_idx + 1] @ live
        self.z_local = float(
            (route_scores[lo:hi + 1].max() - route_scores.mean())
            / (route_scores.std() + 1e-6)
        )
        self.lost = self.lost + 1 if self.z_local < LOST_Z else 0

        if self.expected > self.best_expected:
            self.best_expected = self.expected
            self.last_progress_tick = self.tick

        while self.block_ticks and self.tick - self.block_ticks[0] > BLOCK_WINDOW:
            self.block_ticks.popleft()

        # Enter a short local target-search window near the selected waypoint.
        if (
            not self.goal_reached
            and self.expected >= max(0, self.goal_idx - FINAL_BEFORE)
        ):
            self.goal_reached = True
            self.final_mode = "WINDOW"
            self.final_ticks = 0
            self.flog = []
            self.final_undo = deque()
            self.final_scan_ticks = 0
            print(
                f"Near goal node {self.goal_node} at tick {self.tick}; "
                f"starting verified final search"
            )
            return self._goal_search_step(obs.image)

        # Trouble handling.  Cap recoveries so we cannot repeat the
        # 83-recovery failure from Attempt 2.
        reason = None
        if len(self.block_ticks) >= BLOCK_COUNT:
            reason = "blocked"
        elif self.tick - self.last_progress_tick > WATCHDOG:
            reason = "no progress"
        elif self.lost >= LOST_TICKS:
            reason = "lost"

        if reason is not None and self.recoveries < MAX_RECOVERIES:
            return self._start_recovery(reason)

        # If recovery budget is exhausted, keep following the recorded route
        # rather than oscillating indefinitely.
        idx = min(self.expected, max(0, self.goal_idx - 1))
        action_string = self.frames[self.traj_start + idx].action
        action = ACTION_MAP.get(action_string, Action.IDLE)

        if self.tick % PRINT_EVERY == 0:
            print(
                f"tick={self.tick:5d} "
                f"node={self.traj_start + self.expected:4d} "
                f"visual={self.traj_start + self.visual_idx:4d} "
                f"goal={self.goal_node:4d} "
                f"match={self.visual_score:.3f} z={self.z_local:.1f} "
                f"action={action_string} "
                f"blocked={len(self.block_ticks)} lost={self.lost}"
            )

        return self._emit(action, "replay")

    # ========================================================
    # TARGET VERIFICATION
    # ========================================================

    def _target_detect(self, image: np.ndarray):
        """Return strongest geometrically verified match among all 4 targets."""
        if not self.goal_sift_views:
            return None

        try:
            pb, db = self._image_feats(image)
            best = None
            for view, (pa, da) in enumerate(self.goal_sift_views):
                r = self._match(pa, da, pb, db)
                if r is None:
                    continue
                inliers, scale, dx, _angle = r
                if inliers < TARGET_MIN_INLIERS:
                    continue
                if not (TARGET_MIN_SCALE <= scale <= TARGET_MAX_SCALE):
                    continue
                if abs(dx) > TARGET_MAX_DX:
                    continue
                candidate = (view, inliers, scale, dx)
                if best is None or inliers > best[1]:
                    best = candidate
            return best
        except Exception:
            return None

    # ========================================================
    # VERIFIED FINAL SEARCH
    # ========================================================

    def _goal_search_step(self, image: np.ndarray) -> Action:
        """Search around the selected waypoint without ever blind-checking in."""
        self.final_ticks += 1

        if self.final_mode == "WINDOW":
            sim = self._goal_sim(image)
            self.final_sim = sim
            self.flog.append(
                [sim, None, True, int(self.expected)]
            )

            target_end = min(
                len(self.db) - 1,
                self.goal_idx + FINAL_AFTER,
            )
            done = (
                self.expected >= target_end
                or self.final_ticks >= FINAL_MAX_TICKS
            )

            if not done:
                idx = min(self.expected, len(self.db) - 1)
                action = ACTION_MAP.get(
                    self.frames[self.traj_start + idx].action,
                    Action.IDLE,
                )
                self.flog[-1][1] = action
                self.flog_open = True
                if self.tick % PRINT_EVERY == 0:
                    print(
                        f"  final tick={self.final_ticks:2d} "
                        f"node={self.traj_start + self.expected} "
                        f"sim={sim:.3f}"
                    )
                return self._emit(action, "replay")

            # Find the best visual point in the final window.
            sims = np.array([e[0] for e in self.flog], dtype=np.float64)
            exps = np.array([e[3] for e in self.flog], dtype=np.int32)
            if len(sims):
                best = int(np.argmax(sims - FINAL_PRIOR * np.abs(exps - self.goal_idx)))
                print(
                    f"Final search: best route node "
                    f"{self.traj_start + int(exps[best])} "
                    f"front-sim={sims[best]:.3f}; "
                    f"backing up for another target check"
                )
                undo = []
                for j in range(len(self.flog) - 1, best, -1):
                    action = self.flog[j][1]
                    if action in REVERSE_ACT:
                        undo.append(REVERSE_ACT[action])
                self.final_undo = deque(undo)
            self.final_mode = "UNDO"

        if self.final_mode == "UNDO":
            if self.final_undo:
                return self._emit(self.final_undo.popleft(), "final_undo")
            self.final_mode = "SCAN"
            self.final_scan_ticks = 0

        if self.final_mode == "SCAN":
            # Target detector runs before this function on every second tick.
            # Scan both directions to expose the target to the camera.
            if self.final_scan_ticks < 36:
                self.final_scan_ticks += 1
                action = Action.LEFT if self.final_scan_ticks % 2 else Action.RIGHT
                return self._emit(action, "final_scan")

            # We did not verify the target.  Do NOT CHECKIN.
            # Resume the route after the candidate so the target detector gets
            # another chance elsewhere in the same trajectory.
            self.final_search_done = True
            self.goal_reached = False
            self.final_mode = ""
            self.final_ticks = 0
            self.flog = []
            self.final_undo = deque()
            self.final_scan_ticks = 0

            if self.expected < len(self.db) - 1:
                self.expected = min(
                    len(self.db) - 1,
                    max(self.expected + 1, self.goal_idx + 1),
                )
                print(
                    f"No verified target near goal; continuing forward from "
                    f"node {self.traj_start + self.expected}"
                )
                idx = min(self.expected, len(self.db) - 1)
                action = ACTION_MAP.get(
                    self.frames[self.traj_start + idx].action,
                    Action.IDLE,
                )
                return self._emit(action, "replay")

            # At trajectory end: rotate for a final visual sweep, but never
            # invent a CHECKIN.
            return self._emit(Action.LEFT, "end_scan")

        return self._emit(Action.IDLE, "final_wait")


    def _goal_sim(self, image: np.ndarray) -> float:
        """Similarity of the live view to the FRONT goal photo."""
        gp, gc, gv = self.goal_vecs
        p = float(self._prep(describe_patch(image), self.mean_patch) @ gp)
        c = float(self._prep(describe_color(image), self.mean_color) @ gc)
        v = float(self._vlad(self._image_feats(image)[1]) @ gv)
        return v + W_PATCH * p + W_COLOR * c

    def _start_recovery(self, reason: str) -> Action:
        self.recoveries += 1
        self.last_reason = reason
        print(f"[RECOVERY #{self.recoveries}] reason={reason} "
              f"tick={self.tick} "
              f"node={self.traj_start + self.expected}")

        self.mode = "RECOVER"
        self.queue = deque([Action.BACKWARD] * BACK_STEPS)
        self.scan_ticks = 0
        self.scan_cycle = 0
        self.scan_best = (-1e9, self.expected, 0.0)
        self.block_ticks.clear()
        self.lost = 0
        return self._emit(self.queue.popleft(), "recover")

    def _scan_step(self, s_all: np.ndarray) -> Action | None:
        """One tick of spin-and-recognise. Returns None when finished."""
        lo = max(0, self.expected - SCAN_BACK)
        window = s_all[lo:]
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
            if (
                self.scan_cycle + 1 >= SCAN_CYCLES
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
        self.expected = int(np.clip(idx, 0, self.goal_idx))
        self.best_expected = self.expected
        self.last_progress_tick = self.tick
        self.live_hist.clear()
        self.block_ticks.clear()
        self.lost = 0
        self.mode = "TRACK"
        print(f"  relocalised ({how}): node "
              f"{self.traj_start + self.expected} z={z:.1f}")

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
        length = min(len(self.live_hist), SEQ_LEN)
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
            f"trajectory {self.traj_idx}",
            f"node: {self.traj_start + self.expected}",
            f"visual: {self.traj_start + self.visual_idx}",
            f"goal: {self.goal_node}",
            f"match: {self.visual_score:.3f}  z: {self.z_local:.1f}",
            f"recoveries: {self.recoveries}",
            mode,
        ]
        if self.goal_reached:
            lines.append(f"goal sim: {self.final_sim:.3f}")
        return lines

    def finish(self, result=None) -> None:
        print()
        print("=" * 70)
        print("NAVIGATION FINISHED")
        print("=" * 70)
        print(f"Trajectory : {self.traj_idx}")
        print(f"Goal node  : {self.goal_node}")
        print(f"Final node : {self.traj_start + self.expected}")
        print(f"Ticks      : {self.tick}")
        print(f"Recoveries : {self.recoveries}")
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
        data_dir = Path("data") / challenge_id

    print(f"Using exploration data: {data_dir}")

    run(
        MyAgent(data_dir),
        challenge_id=challenge_id,
        **cli.run_options(args),
    )
