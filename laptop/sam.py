"""SAM 2.1 (Segment Anything): outlines "the thing under this point" or "the thing in this box".

The demo uses it twice:
  - for the rag close up, where it fills the picture and YOLOE stops recognising it: SAM gets a point that
    should be on the rag (predicted from the last measurement and the robot's moves since);
  - for the spill: Grounding DINO gives a loose box, SAM outlines the puddle inside it.
"""
import cv2
import numpy as np

MODEL = "facebook/sam2.1-hiera-large"
FLOOR_PX = (320.0, 465.0)      # a pixel at the bottom middle of the picture: always bare floor in front of the robot


def largest_outline(mask):
    """The outline (N x 2 pixels) of the biggest blob in a mask."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)


class Sam:
    def __init__(self, device):
        import torch
        from PIL import Image
        from transformers import Sam2Model, Sam2Processor
        self.torch, self.Image, self.device = torch, Image, device
        self.processor = Sam2Processor.from_pretrained(MODEL)
        self.model = Sam2Model.from_pretrained(MODEL).to(device).eval()

    def _rgb(self, picture):
        return self.Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))

    def outline_at(self, picture, points):
        """Outline the rag from one of several candidate points (N x 2 pixels, best guess first). All are tried in
        one pass; the first that gives a sound outline wins. Each point is paired with FLOOR_PX marked as "not
        part of it", so SAM doesn't outline the whole floor.
        Returns a rag detection {"name": "SAM", "score", "outline", "box", "point", "pieces"} or None."""
        h, w = picture.shape[:2]
        points = [[float(u), float(v)] for u, v in np.atleast_2d(np.asarray(points, float))
                  if 0 <= u < w and 0 <= v < h]
        if not points:
            return None
        inputs = self.processor(images=self._rgb(picture), input_points=[[[p, list(FLOOR_PX)] for p in points]],
                                input_labels=[[[1, 0] for _ in points]], return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs, multimask_output=True)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0].numpy() > 0
        scores = out.iou_scores.float().cpu().numpy().reshape(len(points), -1)
        for i, point in enumerate(points):
            k = int(np.argmax(scores[i]))          # SAM gives 3 masks per point (small, medium, large): the surest
            mask = masks[i][k]
            covers_floor_px = mask[int(FLOOR_PX[1]), int(FLOOR_PX[0])]
            if scores[i][k] < 0.6 or not 0.02 < mask.mean() < 0.85 or covers_floor_px:
                continue                           # unsure, a speck, nearly everything, or the floor
            outline = largest_outline(mask)
            if len(outline) < 3:
                continue
            return {"name": "SAM", "score": float(scores[i][k]), "pieces": 1, "outline": outline,
                    "point": np.array(point),
                    "box": [outline[:, 0].min(), outline[:, 1].min(), outline[:, 0].max(), outline[:, 1].max()]}
        return None

    def outline_in_box(self, picture, box):
        """The outline (N x 2 pixels) of the thing inside a box [x0, y0, x1, y1], or None."""
        inputs = self.processor(images=self._rgb(picture), input_boxes=[[[float(v) for v in box]]],
                                return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs, multimask_output=True)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0][0].numpy() > 0
        scores = out.iou_scores.float().cpu().numpy().reshape(-1)
        k = int(np.argmax(scores))
        if scores[k] < 0.5 or not masks[k].any():
            return None
        outline = largest_outline(masks[k])
        return outline if len(outline) >= 3 else None
