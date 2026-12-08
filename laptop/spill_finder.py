"""Finding a liquid spill on the floor in the camera picture, and where it lies.

  1. Grounding DINO (a detector that takes a text prompt) boxes the spill; the prompt "a puddle." worked best on
     the coke spill. Colour isn't used: the camera picture is greyish, and at this grazing angle a liquid mostly
     mirrors what is behind it. A box counts as the spill only if it is sure enough (TRUST), lies wholly below
     the horizon (a spill is flat on the floor), isn't nearly as wide as the picture (DINO also boxes "the
     whole floor"), and isn't mostly an ArUco tag or the rag.
  2. SAM 2.1 outlines the spill inside the box: at this angle a few pixels of padding are tens of centimetres on
     the floor.
  3. The outline goes onto the floor plane (floor.py). The spill is flat, so all of it lies on the floor: that
     gives its centre ([forward, left] of the point under the camera) and its area.

The camera is 5.5 cm above the floor, so a spill looks like a thin band: the coke puddle about 1 m away was a
200 x 18 pixel strip of dark patches and bright glints.
"""
import cv2
import numpy as np

from floor import polygon_centroid

MODEL = "IDEA-Research/grounding-dino-base"
PROMPT = "a puddle."
SCORE_MIN = 0.20           # DINO boxes kept at all (drawn dim)
TRUST = 0.32               # a box this sure is a spill (the coke spill scored 0.34-0.50; other things at most 0.26)
WIDE_FRAC = 0.7            # a box this wide (fraction of the picture) that starts near the horizon is "the whole
WIDE_TOP_PX = 40           # floor"; a spill close up is as wide, but starts lower (row ~210 at 30 cm)
MIN_AREA_M2 = 0.0015       # the smallest spill counted (15 cm2)
MAX_AREA_M2 = 0.5          # the biggest
MAX_DIST_M = 3.0           # farther out the floor plane is too unsure (one picture row is about 6 cm at 1.4 m)
HORIZON_MARGIN_PX = 3      # the box must stay this far below the horizon
OVERLAP_MAX = 0.3          # a box this much on an ArUco tag or on the rag is not a spill
SPILL_BGR = (255, 255, 0)  # cyan (the rag is drawn red)
CHECK_EVERY_S = 3.0        # the demo looks for the spill this often (a check takes about 0.5 s), when the rag isn't
                           # being measured and the wheels are still


def box_overlap(box, mask):
    """The fraction of a box's pixels that are set in a mask."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, mask.shape[1]), min(y1, mask.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(mask[y0:y1, x0:x1].mean())


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class SpillFinder:
    def __init__(self, floor, sam=None, device=None, prompt=PROMPT, trust=TRUST):
        import torch
        from PIL import Image
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch, self.Image = torch, Image
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(self.device).eval()
        self.floor, self.sam, self.prompt, self.trust = floor, sam, prompt, trust
        self.horizon = float(floor.to_pixel(np.array([100.0, 0.0]))[1])    # the picture row of a point 100 m ahead
        aruco = cv2.aruco
        self.tags = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_4X4_50), aruco.DetectorParameters())

    def boxes(self, picture):
        """DINO's boxes: [(score, [x0, y0, x1, y1])], best first."""
        rgb = self.Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=rgb, text=self.prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs)
        found = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=SCORE_MIN, text_threshold=SCORE_MIN,
            target_sizes=[picture.shape[:2]])[0]
        return sorted(((float(s), [float(v) for v in b]) for s, b in zip(found["scores"].cpu(), found["boxes"].cpu())),
                      key=lambda x: -x[0])

    def tag_mask(self, gray):
        """Where ArUco tags are in the picture (with their white border and the tape around them)."""
        mask = np.zeros(gray.shape, np.uint8)
        corners, ids, _ = self.tags.detectMarkers(gray)
        for c in corners if ids is not None else []:
            cv2.fillConvexPoly(mask, np.round(c.reshape(4, 2)).astype(np.int32), 1)
        return cv2.dilate(mask, np.ones((25, 25), np.uint8))

    def locate(self, candidate):
        """Put a candidate's outline on the floor: adds "ground" (N x 2 [forward, left]), "centre_m" and "area_m2",
        and turns "ok" off if it is too small, too big or too far."""
        ground = self.floor.to_ground(candidate["outline"])
        if not np.isfinite(ground).all():
            candidate["ok"], candidate["why"] = False, "not on the floor"
            return candidate
        area = abs(float(cv2.contourArea(ground.astype(np.float32))))
        centre = polygon_centroid(ground)
        candidate.update(ground=ground, centre_m=centre, area_m2=area)
        if area < MIN_AREA_M2:
            candidate["ok"], candidate["why"] = False, f"too small ({area * 1e4:.0f} cm2)"
        elif area > MAX_AREA_M2:
            candidate["ok"], candidate["why"] = False, f"too big ({area * 1e4:.0f} cm2)"
        elif np.hypot(*centre) > MAX_DIST_M:
            candidate["ok"], candidate["why"] = False, "too far"
        return candidate

    def __call__(self, picture, exclude=None):
        """(the spill or None, all candidates). exclude: the rag's outline (pixels), which is not a spill.
        A candidate is {"score", "box", "outline", "ok", "why"}; the spill also has "ground", "centre_m", "area_m2"."""
        tags = self.tag_mask(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
        rag = np.zeros(picture.shape[:2], np.uint8)
        if exclude is not None and len(exclude) >= 3:
            cv2.fillPoly(rag, [np.round(exclude).astype(np.int32)], 1)
        candidates, best = [], None
        for score, b in self.boxes(picture):
            if b[2] - b[0] > WIDE_FRAC * picture.shape[1] and b[1] < self.horizon + WIDE_TOP_PX:
                continue                                    # "the whole floor", from the horizon down
            if any(box_iou(b, c["box"]) > 0.3 for c in candidates):
                continue                                    # the same thing boxed again
            box_outline = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
            c = {"score": score, "box": b, "outline": box_outline, "ok": False, "why": ""}
            candidates.append(c)
            if score < self.trust:
                c["why"] = "unsure"
            elif b[1] < self.horizon + HORIZON_MARGIN_PX:
                c["why"] = "reaches the horizon (not flat on the floor)"
            elif box_overlap(b, tags) > OVERLAP_MAX:
                c["why"] = "an ArUco tag"
            elif box_overlap(b, rag) > OVERLAP_MAX:
                c["why"] = "the rag"
            elif best is None:
                c["ok"] = True
                outline = self.sam.outline_in_box(picture, b) if self.sam is not None else None
                if outline is not None:
                    c["outline"] = outline
                self.locate(c)
                if c["ok"]:
                    best = c
            else:
                c["why"] = "a second spill"
        return best, candidates


def summary(spill):
    if spill is None:
        return "no spill"
    forward, left = spill["centre_m"]
    return (f"spill ({spill['score']:.2f}): {forward * 100:.0f} cm ahead, {left * 100:+.0f} cm left, "
            f"{spill['area_m2'] * 1e4:.0f} cm2")
