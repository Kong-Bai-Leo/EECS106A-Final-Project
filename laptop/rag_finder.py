"""Finding the rag in the camera picture, and where it lies on the floor.

  - From afar, YOLOE (a detector that takes a text prompt) finds it. The prompt "blanket" works for the towel near
    and far; "rag" doesn't.
  - Close up the rag fills the picture and YOLOE loses it. SAM 2.1 then outlines whatever lies under a point
    that should be on the rag: predicted from the last measurement and how the robot moved since.
  - The outline's lower edge is where the rag meets the floor. Put on the floor plane (floor.py), it gives the
    rag's near edge; the grasp point is 10 cm beyond it, in the middle of the rag.
"""
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from floor import HEIGHT, WIDTH

MODELS = Path(__file__).resolve().parent / "models"     # YOLOE's weights (downloaded there on first use)

YOLO_TRUST = 0.10           # below this score YOLOE's outline isn't used; it only tells SAM where to look
SAM_EVERY_S = 2.0           # SAM is slow (~1.3 s): every frame while measuring, otherwise at most this often
SAM_NEARER_M = (0.0, 0.03, -0.04)   # SAM's points: the predicted one, then 3 cm nearer, 4 cm farther (one pass)
WEAK_NEAR_PX = 80           # a weak YOLOE outline this close to the predicted point is the rag; farther off it was
                            # something else (a small box at the picture's edge)
INSET_M = 0.10              # the grasp point is this far beyond the rag's near edge (about its middle)
BAND_M = 0.04               # the near edge is measured within this distance either side of the rag's middle
CONTACT_M = 0.015           # near-edge points within this of the nearest one count as lying on the floor


# ---- YOLOE

class Yoloe:
    def __init__(self, model_name, prompt, min_score, device):
        import torch
        from ultralytics import YOLOE
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        MODELS.mkdir(exist_ok=True)
        cwd = os.getcwd()
        os.chdir(MODELS)                         # ultralytics loads and downloads its files in the current folder
        try:
            self.model = YOLOE(model_name)
            self.names = [p.strip() for p in prompt.split(",") if p.strip()]
            self.model.set_classes(self.names, self.model.get_text_pe(self.names))
        finally:
            os.chdir(cwd)
        self.min_score = min_score
        self.last_box, self.last_time = None, 0.0

    def __call__(self, picture):
        """(the best detection or None, all candidates as [(name, score, box)]). A detection is a dict:
        {"name", "score", "box": [x0, y0, x1, y1], "outline": N x 2 pixels, "pieces"}."""
        result = self.model.predict(picture, device=self.device, conf=self.min_score, verbose=False,
                                    quantize=16 if self.device != "cpu" else None)[0]    # 16-bit floats on the GPU
        if not len(result.boxes) or result.masks is None:
            return None, []
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        candidates = [(self.names[c], float(s), b.round(1).tolist()) for c, s, b in zip(classes, scores, boxes)]
        best = int(scores.argmax())
        if self.last_box is not None and time.time() - self.last_time < 1.0:
            overlaps = [iou(b, self.last_box) for b in boxes]      # keep following the same object
            if max(overlaps) > 0.3:
                best = int(np.argmax(overlaps))
        # A spread-out towel is sometimes found in pieces (a piece, plus the whole with a lower score): merge every
        # detection of the same name that overlaps the chosen one into one outline.
        canvas = np.zeros(picture.shape[:2], np.uint8)
        merged = [best] + [m for m in range(len(boxes)) if m != best and classes[m] == classes[best]
                           and overlap_of_smaller(boxes[m], boxes[best]) > 0.3]
        for m in merged:
            if len(result.masks.xy[m]) >= 3:
                cv2.fillPoly(canvas, [np.round(result.masks.xy[m]).astype(np.int32)], 1)
        contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None, candidates
        outline = max(contours, key=cv2.contourArea).reshape(-1, 2)
        if len(outline) < 3:
            return None, candidates
        x0, y0, w, h = cv2.boundingRect(outline)
        box = [float(x0), float(y0), float(x0 + w), float(y0 + h)]
        self.last_box, self.last_time = np.array(box), time.time()
        return {"name": self.names[classes[best]], "score": float(scores[merged].max()), "box": box,
                "pieces": len(merged), "outline": outline.astype(np.float64)}, candidates


def overlap_of_smaller(a, b):
    """How much two boxes overlap, as a fraction of the smaller one."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / (smaller + 1e-9)


def iou(a, b):
    """Intersection over union of two boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


# ---- YOLOE, with SAM taking over close up

def deepest_point(outline):
    """The pixel deepest inside an outline (farthest from its border)."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(mask, [np.round(outline).astype(np.int32)], 1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    v, u = np.unravel_index(int(np.argmax(distance)), distance.shape)
    return np.array([u, v], float)


def points_in_weak_outline(outline):
    """SAM points for a rag YOLOE only half-sees: just above the outline's bottom in its middle column (the rag's
    front, where SAM is sure), and the point deepest inside (on a crumpled top SAM can be unsure)."""
    o = np.asarray(outline, float)
    middle = (o[:, 0].min() + o[:, 0].max()) / 2
    column = o[np.abs(o[:, 0] - middle) < 8]
    bottom = column[:, 1].max() if len(column) else o[:, 1].max()
    return [np.array([middle, bottom - 12.0]), deepest_point(outline)]


class RagFinder:
    def __init__(self, yoloe, sam, floor):
        self.yoloe, self.sam, self.floor = yoloe, sam, floor
        self.sam_time = 0.0

    def find(self, picture, holding, measuring, guess):
        """The rag in a picture: (detection or None, YOLOE's candidates, SAM's point or None).

        holding: the rag is in the gripper, so there's nothing to look for when YOLOE doesn't see it.
        measuring: the picker is measuring now, so SAM runs on every picture (otherwise every SAM_EVERY_S).
        guess: where the rag should be on the floor ([forward, left]), for SAM's point; None until it was seen.
        A detection's "src" says who found it: YOLOE (none), "sam_weak" (SAM, with a point inside YOLOE's weak
        outline) or "sam_pred" (SAM, with the predicted point)."""
        rag, candidates = self.yoloe(picture)
        if rag is not None and rag["score"] >= YOLO_TRUST:
            return rag, candidates, None
        if holding:
            return None, candidates, None
        weak = rag
        if not (measuring or time.time() - self.sam_time > SAM_EVERY_S):
            return None, candidates, None
        # the predicted point and two nearer ones (on a crumpled top SAM can be unsure). Before the rag has been
        # seen there is no prediction: just floor, and SAM would outline a floor board as the rag.
        points = [] if guess is None else [self.floor.to_pixel(guess - [d, 0.0], lift=0.01) for d in SAM_NEARER_M]
        use_weak = weak is not None
        if use_weak and points:
            d = cv2.pointPolygonTest(np.round(weak["outline"]).astype(np.int32).reshape(-1, 1, 2),
                                     (float(points[0][0]), float(points[0][1])), True)
            use_weak = -WEAK_NEAR_PX < d < 0         # the predicted point only just misses what YOLOE half-sees
        if use_weak:
            points[0:0] = points_in_weak_outline(weak["outline"])
        if not points:
            return None, candidates, None
        rag = self.sam.outline_at(picture, points)
        if rag is not None:
            from_weak = use_weak and any(np.allclose(rag["point"], p) for p in points[:2])
            rag["src"] = "sam_weak" if from_weak else "sam_pred"
        self.sam_time = time.time()
        return rag, candidates, (rag["point"] if rag is not None else points[0])


# ---- the rag on the floor

def near_edge(outline, floor):
    """The rag's near edge: the lower part of its outline (seen from a camera above the floor, that is where the
    rag meets the floor), without stretches along the picture's border.
    Returns (edge pixels, their floor positions, hidden): hidden means part of the rag is below the picture,
    so its real near edge isn't seen."""
    o = np.asarray(outline, float)
    i, j = int(o[:, 0].argmin()), int(o[:, 0].argmax())       # leftmost and rightmost points split the outline
    a, b = min(i, j), max(i, j)
    one_side = np.arange(a, b + 1)
    other_side = np.r_[np.arange(b, len(o)), np.arange(0, a + 1)]
    lower = one_side if o[one_side, 1].mean() > o[other_side, 1].mean() else other_side
    points = o[lower]
    points = points[(points[:, 0] > 2) & (points[:, 0] < WIDTH - 3) & (points[:, 1] < HEIGHT - 3)]
    hidden = bool((o[:, 1] >= HEIGHT - 3).any())
    if len(points) < 3:
        return None, None, hidden
    ground = floor.to_ground(points)
    ok = np.isfinite(ground).all(1)
    return points[ok], ground[ok], hidden


def grasp_point(edge_ground, bearing_span):
    """The grasp point [forward, left] and the near edge's distance ahead.

    The grasp point lies in the rag's middle direction (halfway between the directions of its leftmost and
    rightmost outline points, `bearing_span`), INSET_M beyond its near edge. Directions, not floor positions, set
    the middle: outline points near the horizon land far out and far to the side on the floor plane. Where the
    rag runs off the picture this is the middle of the part in view; the next measurement, after turning, sees
    more of it.
    The near edge is measured in a band along that middle direction: a rag lying at a slant has its nearest
    corner off to one side, and measuring from there put the grasp point on the rag's front face. Within the
    band only the nearest stretch counts: a fold lifted off the floor looks farther away than it is (its
    underside is put on the floor plane)."""
    middle = (float(bearing_span[0]) + float(bearing_span[1])) / 2
    c, s = math.cos(middle), math.sin(middle)
    along = edge_ground[:, 0] * c + edge_ground[:, 1] * s
    sideways = -edge_ground[:, 0] * s + edge_ground[:, 1] * c
    band = along[np.abs(sideways) < BAND_M]
    if len(band) < 3:
        band = along
    nearest = float(np.percentile(band, 5))
    edge = float(np.median(band[band <= nearest + CONTACT_M * max(1.0, nearest / 0.25)]))
    d = edge + INSET_M
    return np.array([d * c, d * s]), edge * c


def rag_top(outline, bearings, grasp, floor):
    """(the rag's height above the floor, cut): from the outline's highest point near the grasp direction, taken
    to be as far away as the grasp point. cut: that point is at the top of the picture, so the rag may be taller
    (the height is a lower bound)."""
    d = float(np.hypot(grasp[0], grasp[1]))
    o = np.asarray(outline, float)
    near_grasp = np.abs(bearings - math.atan2(grasp[1], grasp[0])) < math.atan2(BAND_M, d)
    if not near_grasp.any():
        return None, False
    k = int(np.argmin(np.where(near_grasp, o[:, 1], np.inf)))
    elevation = float(floor.elevation(o[k:k + 1])[0])
    return floor.h + d * math.tan(elevation), bool(o[k, 1] <= 2)


def place_on_floor(rag, floor):
    """Where a detected rag lies: {"src", "hidden", "edge_px", "grasp", "edge_fwd", "top_z", "top_cut"}
    ("grasp" None if its near edge isn't seen), or None without a detection."""
    if rag is None:
        return None
    edge_px, edge_ground, hidden = near_edge(rag["outline"], floor)
    found = {"hidden": hidden, "edge_px": edge_px, "grasp": None, "src": rag.get("src", "yolo")}
    if edge_ground is not None and len(edge_ground) >= 3:
        bearings = floor.bearing(rag["outline"])
        found["grasp"], found["edge_fwd"] = grasp_point(edge_ground, (bearings.min(), bearings.max()))
        found["top_z"], found["top_cut"] = rag_top(rag["outline"], bearings, found["grasp"], floor)
    return found


def pickup_contrast(picture, spot_px):
    """Grayscale standard deviation near the taught pickup spot, or None for an unusable view.

    On the C922 the near half of a fold extends down toward the bottom of the image.
    Keep the comparison on that part of the floor, away from the distant background.
    """
    if picture is None or picture.shape[:2] != (HEIGHT, WIDTH):
        return None
    x, y = (round(v) for v in spot_px)
    if x < 160 or x + 160 > WIDTH or y < 30 or y + 120 > HEIGHT:
        return None
    patch = picture[y - 30:y + 120, x - 160:x + 160]
    mean, std = cv2.meanStdDev(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
    # A black, washed-out or blank feed is not evidence of bare floor.
    if not 45 <= mean.item() <= 235 or std.item() < 0.5:
        return None
    return std.item()


def camera_covered(picture):
    """Something right on the lens: a dark, flat picture (covered: brightness about 29, 5-95 % spread about 37). A
    plain but lit view is not covered (a white door over a bare floor: brightness 140, spread 55-65)."""
    if picture is None:
        return False
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return gray.mean() < 45 and float(np.percentile(gray, 95) - np.percentile(gray, 5)) < 80
