"""Draw ReCut's two opaque, square face stickers from original vector shapes."""
from pathlib import Path

import cv2
import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / "frontend" / "masks"
SIDE = 640
SCALE = 3
N = SIDE * SCALE


def rgb(value):
    return tuple(bytes.fromhex(value))


def gradient(top, bottom):
    # A slight diagonal gives the highlights on both stickers the same light.
    t = np.linspace(0, 1, N, dtype=np.float32)
    f = (.8 * t[:, None] + .2 * t[None, :])[:, :, None]
    return ((1 - f) * rgb(top) + f * rgb(bottom)).astype(np.uint8)


def path(start, *segments):
    """Pairs are straight endpoints, six-tuples are cubic Bezier segments."""
    points = [start]
    t = np.linspace(0, 1, 41)[1:, None]
    for s in segments:
        if len(s) == 2:
            points.append(s)
            continue
        a, b, c, d = points[-1], s[:2], s[2:4], s[4:]
        points.extend((1-t)**3*a + 3*t*(1-t)**2*b + 3*t*t*(1-t)*c + t**3*d)
    return np.asarray(points)


def fill(img, points, color):
    pts = np.rint(points * SCALE).astype(np.int32)
    if isinstance(color, str):
        cv2.fillPoly(img, [pts], rgb(color))
    else:
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        cv2.copyTo(color, mask, img)


def stroke(img, points, color, width, closed=False):
    pts = np.rint(points * SCALE).astype(np.int32)
    cv2.polylines(img, [pts], closed, rgb(color), round(width * SCALE))
    if not closed:
        for p in (pts[0], pts[-1]):
            cv2.circle(img, p, round(width * SCALE / 2), rgb(color), -1)


def oval(img, x, y, rx, ry, color, angle=0):
    cv2.ellipse(img, (x*SCALE, y*SCALE), (rx*SCALE, ry*SCALE), angle, 0, 360, rgb(color), -1)


def star(img, x, y, radius, color):
    points = path((0, -1), (.13, -.24, .18, -.18, .85, 0),
                  (.18, .18, .13, .24, 0, 1), (-.13, .24, -.18, .18, -.85, 0),
                  (-.18, -.18, -.13, -.24, 0, -1))
    fill(img, points * radius + (x, y), color)


def smile():
    img = gradient("FFF1A6", "FFC257")
    for x, y, r in ((63, 68, 26), (556, 564, 32), (578, 94, 14), (93, 583, 12)):
        star(img, x, y, r, "FFF9D7")
    # Scalloped sunflower rim. The face stays legible even when the rim is cropped.
    t = np.linspace(0, 2*np.pi, 1200)
    r = 272 + 28*np.cos(13*t+.6) - 5*np.cos(26*t+1.2)
    petals = np.column_stack((320+r*np.cos(t), 320+r*np.sin(t)))
    fill(img, petals+(0, 10), "F6AC39")
    stroke(img, petals, "FFF5BF", 17, True)
    fill(img, petals, gradient("FFB536", "FA7F29"))
    oval(img, 320, 329, 228, 228, "F58A27")
    circle = np.column_stack((320+228*np.cos(t), 320+228*np.sin(t)))
    fill(img, circle, gradient("FFF58B", "FFBC1D"))
    stroke(img, path((162, 201), (183, 173, 211, 151, 250, 138)), "FFF9C3", 18)
    oval(img, 277, 130, 8, 8, "FFF9C3")
    ink = "522934"
    for sign in (-1, 1):
        x = 320 + 92*sign
        stroke(img, path((x-39, 295), (x-25, 244, x+24, 244, x+39, 295)), ink, 25)
        x = 320 + 140*sign
        oval(img, x, 354, 46, 30, "FF8852")
        for i in (-9, 9):
            stroke(img, path((x+i-4, 360), (x+i+4, 348)), "FFCB85", 7)
    mouth = path((244, 350), (241, 339, 247, 333, 258, 337),
                 (294, 350, 346, 350, 382, 337), (393, 333, 399, 339, 396, 350),
                 (391, 400, 361, 435, 320, 435), (279, 435, 249, 400, 244, 350))
    fill(img, mouth, ink)
    fill(img, path((273, 396), (291, 373, 341, 371, 365, 397),
                   (341, 432, 299, 432, 273, 396)), "FF7770")
    return img


def kitten():
    img = gradient("BCF8DF", "63D1BA")
    ink, milk = "293144", "FFF5DC"
    for x, y, r in ((73, 195, 32), (548, 94, 19), (518, 532, 34), (112, 515, 16)):
        star(img, x, y, r, "F5FFE8")
    for x, y, r in ((100, 156, 7), (565, 527, 7), (84, 498, 6), (526, 73, 6)):
        oval(img, x, y, r, r, "E6FCE5")
    head = path((130, 263), (124, 217, 122, 132, 151, 111),
                (175, 94, 236, 145, 259, 174), (295, 165, 345, 165, 381, 174),
                (404, 145, 465, 94, 489, 111), (518, 132, 516, 217, 510, 263),
                (544, 301, 556, 370, 525, 422), (485, 490, 410, 518, 320, 518),
                (230, 518, 155, 490, 115, 422), (84, 370, 96, 301, 130, 263))
    stroke(img, head+(0, 12), "55C0A9", 39, True)
    stroke(img, head, "FFFCED", 39, True)
    fill(img, head, gradient("FFC568", "FF9343"))
    # A soft white blaze widens into two cheeks.
    bib = path((101, 362), (177, 410, 278, 360, 298, 288),
               (308, 252, 332, 252, 342, 288), (362, 360, 463, 410, 539, 362),
               (539, 383, 534, 407, 525, 422), (485, 490, 410, 518, 320, 518),
               (230, 518, 155, 490, 115, 422), (106, 407, 101, 383, 101, 362))
    fill(img, bib, milk)
    for sign in (1, -1):
        def side(points):
            return (points-(320, 0))*(sign, 1)+(320, 0)
        ear = path((165, 234), (160, 216, 155, 170, 168, 156),
                   (176, 147, 217, 182, 226, 198), (205, 206, 185, 217, 165, 234))
        fill(img, side(ear), "F67B68")
        stroke(img, side(path((165, 230), (160, 208, 156, 169, 168, 156),
                              (176, 147, 209, 176, 221, 193))), "AE513B", 8)
        fill(img, side(path((249, 178), (268, 240, 287, 243, 280, 170))), "D97232")
        fill(img, side(path((108, 306), (173, 308, 173, 328, 101, 337))), "D97232")
        x = 320 - sign*85
        oval(img, x, 311, 31, 42, ink)
        oval(img, x-9, 295, 11, 11, "FFFFF2")
        oval(img, x+10, 325, 6, 6, "BAEDE1")
        oval(img, 320-sign*121, 384, 32, 19, "FF9981")
    fill(img, path((300, 168), (303, 266, 337, 266, 340, 168)), "D97232")
    stroke(img, head, ink, 13, True)
    nose = path((302, 359), (298, 348, 340, 347, 338, 359),
                (334, 377, 309, 382, 302, 359))
    fill(img, nose, "F7776B")
    stroke(img, nose, ink, 9, True)
    stroke(img, path((320, 378), (320, 388)), ink, 11)
    for sign in (-1, 1):
        stroke(img, path((320, 385), (320+sign*9, 410, 320+sign*38, 416, 320+sign*50, 392)), ink, 12)
        stroke(img, path((320+sign*167, 365), (320+sign*248, 351)), ink, 10)
        stroke(img, path((320+sign*165, 398), (320+sign*238, 419)), ink, 10)
    return img


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for draw in (smile, kitten):
        image = cv2.resize(draw(), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                     [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tofile(str(OUTPUT / (draw.__name__ + ".png")))
