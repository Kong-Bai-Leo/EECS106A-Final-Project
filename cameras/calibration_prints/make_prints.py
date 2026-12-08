"""Make print-ready PDFs for camera calibration and ArUco tags.

Outputs (US Letter, portrait, vector, exact size when printed at 100% / "Actual size"):
  checkerboard_8x6_25mm_letter.pdf  7 x 9 squares of 25 mm = 8 x 6 inner corners (175 x 225 mm)
  aruco_4x4_50_small_letter.pdf     DICT_4X4_50 tags of 40, 30, 25 and 20 mm
  aruco_tag_sizes.yaml              tag ID -> edge length in metres (for pose estimation later)

Run:  python make_prints.py [preview_dir]
Needs opencv-python (with aruco), numpy and pillow. Before writing anything it renders each page
at 300 DPI and checks that OpenCV finds the checkerboard and every tag ID at the expected size.
Pass a folder to also save those renders as PNG previews.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
PT_PER_MM = 72 / 25.4
PAGE_W, PAGE_H = 215.9, 279.4          # US Letter, mm

SQUARE_MM = 25.0
SQUARES_X, SQUARES_Y = 7, 9            # portrait; inner corners 6 x 8 (= "8x6" for ROS)

DICT_ID = cv2.aruco.DICT_4X4_50
TAG_ROWS_MM = [40, 30, 30, 25, 20]     # edge of the black square
SIDE_MARGIN = 10.0                     # mm; most printers can't print the outer ~6 mm
LABEL_STRIP = 3.0                      # mm below each tag's quiet zone for its "ID n  xx mm" label
BOX_GAP = 3.0                          # mm between neighbouring cut boxes


# A page is {"items": [...]} in mm, origin at the top-left corner:
#   ("fill", [(x, y, w, h), ...])      black rectangles, filled as one path
#   ("box", (x, y, w, h))              thin dashed grey cut line
#   ("text", x, baseline_y, pt, str, grey)


def checkerboard_page():
    bw, bh = SQUARES_X * SQUARE_MM, SQUARES_Y * SQUARE_MM
    x0, y0 = (PAGE_W - bw) / 2, (PAGE_H - bh) / 2
    squares = [(x0 + c * SQUARE_MM, y0 + r * SQUARE_MM, SQUARE_MM, SQUARE_MM)
               for r in range(SQUARES_Y) for c in range(SQUARES_X) if (r + c) % 2 == 0]
    return {"items": [
        ("text", x0, y0 - 11, 9, f"Calibration checkerboard: 8 x 6 inner corners, {SQUARE_MM:g} mm squares"
                                 f"   (ROS: --size 8x6 --square {SQUARE_MM / 1000:g})", 0),
        ("text", x0, y0 - 5, 8, f"Print at 100% / Actual size. Check with a ruler: the board must be exactly "
                                f"{bw:g} x {bh:g} mm. Glue it flat on stiff cardboard.", 0),
        ("fill", squares),
    ], "board": (x0, y0)}


def aruco_page():
    dictionary = cv2.aruco.getPredefinedDictionary(DICT_ID)
    items = [
        ("text", SIDE_MARGIN, 11, 9, "ArUco tags, OpenCV DICT_4X4_50. Size = edge of the black square.", 0),
        ("text", SIDE_MARGIN, 16, 8, "Print at 100% / Actual size and check the bar below with a ruler. "
                                     "Cut on the dashed line: keep the white border.", 0),
        ("fill", [(SIDE_MARGIN, 19, 100, 1.2)]),
        ("text", SIDE_MARGIN + 102, 20.3, 7, "100 mm", 0),
    ]
    sizes, tags = {}, []
    tag_id, y = 0, 25.0
    for size in TAG_ROWS_MM:
        cell = size / 6                         # 4x4 bits + 1-cell black border on each side
        pad = cell + 1.0                        # white quiet zone (at least one cell) inside the cut line
        box_w, box_h = size + 2 * pad, size + 2 * pad + LABEL_STRIP
        n = int((PAGE_W - 2 * SIDE_MARGIN + BOX_GAP) // (box_w + BOX_GAP))
        x = (PAGE_W - (n * box_w + (n - 1) * BOX_GAP)) / 2
        for _ in range(n):
            bits = cv2.aruco.generateImageMarker(dictionary, tag_id, 6, borderBits=1)   # 6x6, 0 = black
            tx, ty = x + pad, y + pad
            rects = []
            for r in range(6):                  # merge black cells into horizontal runs
                c = 0
                while c < 6:
                    if bits[r, c] == 0:
                        start = c
                        while c < 6 and bits[r, c] == 0:
                            c += 1
                        rects.append((tx + start * cell, ty + r * cell, (c - start) * cell, cell))
                    else:
                        c += 1
            items += [("fill", rects), ("box", (x, y, box_w, box_h)),
                      ("text", tx, ty + size + pad + 2.2, 6, f"ID {tag_id}   {size} mm", 0.35)]
            tags.append((tag_id, size, (tx, ty)))
            sizes[tag_id] = size
            tag_id += 1
            x += box_w + BOX_GAP
        y += box_h + BOX_GAP + 1.0
    if y > PAGE_H - SIDE_MARGIN:
        sys.exit(f"ArUco rows don't fit: they end at {y:.1f} mm")
    return {"items": items, "tags": tags}, sizes


# ---------------------------------------------------------------- PDF (vector)

def pdf_stream(page):
    out = []
    for item in page["items"]:
        kind = item[0]
        if kind == "fill":
            out.append("0 g")
            for x, y, w, h in item[1]:
                out.append(f"{x * PT_PER_MM:.3f} {(PAGE_H - y - h) * PT_PER_MM:.3f} "
                           f"{w * PT_PER_MM:.3f} {h * PT_PER_MM:.3f} re")
            out.append("f")
        elif kind == "box":
            x, y, w, h = item[1]
            out.append(f"q 0.55 G 0.4 w [2 2] 0 d {x * PT_PER_MM:.3f} {(PAGE_H - y - h) * PT_PER_MM:.3f} "
                       f"{w * PT_PER_MM:.3f} {h * PT_PER_MM:.3f} re S Q")
        elif kind == "text":
            _, x, y, pt, s, grey = item
            s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            out.append(f"q {grey} g BT /F1 {pt} Tf {x * PT_PER_MM:.3f} {(PAGE_H - y) * PT_PER_MM:.3f} Td "
                       f"({s}) Tj ET Q")
    return "\n".join(out).encode("latin-1")


def write_pdf(path, page):
    data = pdf_stream(page)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream",
    ]
    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(buf))
        buf += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(buf)
    buf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        buf += b"%010d 00000 n \n" % off
    buf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(bytes(buf))


# ---------------------------------------------------------------- raster check

DPI = 300
PX_PER_MM = DPI / 25.4


def render(page):
    img = Image.new("L", (round(PAGE_W * PX_PER_MM), round(PAGE_H * PX_PER_MM)), 255)
    draw = ImageDraw.Draw(img)
    px = lambda v: round(v * PX_PER_MM)
    for item in page["items"]:
        if item[0] == "fill":
            for x, y, w, h in item[1]:
                draw.rectangle((px(x), px(y), px(x + w) - 1, px(y + h) - 1), fill=0)
        elif item[0] == "box":
            x, y, w, h = item[1]
            draw.rectangle((px(x), px(y), px(x + w), px(y + h)), outline=140, width=2)
        elif item[0] == "text":
            _, x, y, pt, s, grey = item
            size = pt / 72 * DPI
            draw.text((px(x), px(y) - 0.75 * size), s, fill=round(grey * 255),
                      font=ImageFont.load_default(size=size))
    return np.array(img)


def check_checkerboard(page):
    img = render(page)
    ok, corners = cv2.findChessboardCorners(img, (SQUARES_X - 1, SQUARES_Y - 1))
    if not ok:
        sys.exit("checkerboard: OpenCV did not find the 6 x 8 inner corners")
    pts = corners.reshape(SQUARES_Y - 1, SQUARES_X - 1, 2)
    step = np.median(np.abs(np.diff(pts[:, :, 0], axis=1))) / PX_PER_MM
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)        # board held landscape, as "8x6"
    ok2, _ = cv2.findChessboardCorners(rotated, (SQUARES_Y - 1, SQUARES_X - 1))
    print(f"checkerboard: found {len(corners)} inner corners, square = {step:.2f} mm "
          f"(expected {SQUARE_MM:g}); landscape 8x6 detection: {'ok' if ok2 else 'FAILED'}")
    if abs(step - SQUARE_MM) > 0.2 or not ok2:
        sys.exit("checkerboard check failed")
    return img


def check_aruco(page):
    img = render(page)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT_ID),
                                       cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(img)
    found = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
    worst = 0.0
    for tag_id, size, _ in page["tags"]:
        if tag_id not in found:
            sys.exit(f"aruco: tag {tag_id} was not detected")
        c = found[tag_id]
        edge = np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)) / PX_PER_MM
        worst = max(worst, abs(edge - size))
    extra = sorted(set(found) - {t[0] for t in page["tags"]})
    print(f"aruco: detected all {len(page['tags'])} tags, worst edge error {worst:.2f} mm, "
          f"unexpected IDs: {extra or 'none'}")
    if worst > 0.3 or extra:
        sys.exit("aruco check failed")
    return img


def main():
    board = checkerboard_page()
    tags, sizes = aruco_page()
    board_img, tags_img = check_checkerboard(board), check_aruco(tags)

    write_pdf(OUT / "checkerboard_8x6_25mm_letter.pdf", board)
    write_pdf(OUT / "aruco_4x4_50_small_letter.pdf", tags)
    with open(OUT / "aruco_tag_sizes.yaml", "w") as f:
        f.write("# OpenCV DICT_4X4_50 tags printed by make_prints.py: ID -> black-square edge in metres\n")
        f.write("dictionary: DICT_4X4_50\nsizes_m:\n")
        for tag_id, size in sizes.items():
            f.write(f"  {tag_id}: {size / 1000:g}\n")
    for size in dict.fromkeys(TAG_ROWS_MM):
        ids = [i for i, s in sizes.items() if s == size]
        print(f"  {size} mm: IDs {ids[0]}-{ids[-1]}")
    print("wrote PDFs and aruco_tag_sizes.yaml to", OUT)

    if len(sys.argv) > 1:
        prev = Path(sys.argv[1])
        prev.mkdir(parents=True, exist_ok=True)
        Image.fromarray(board_img).save(prev / "checkerboard_preview.png")
        Image.fromarray(tags_img).save(prev / "aruco_preview.png")


if __name__ == "__main__":
    main()
