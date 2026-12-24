"""Draw assets/icon.png, icon.ico and icon.icns: a 3D object passing behind a real wall, seen by a camera at dusk.

The look follows its sister apps Sorty and AeroFlow: a small scene with depth on a squircle, one orange accent.
"""

import struct
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)

OUT = Path(__file__).resolve().parents[1] / "assets"
S = 1024
# sky from top to horizon, sun, ground, cube (top, left, right), wall, tracking marks, highlight on the cube's edges
LOOKS = {
    "dusk": (("#0B1B45", "#27479B", "#7A6FB8", "#F7A77C"), (255, 196, 140, 200), ("#2B4C93", "#0C1D4A"),
             (("#FFD9A3", "#FFB067"), ("#FF8A3C", "#F0601B"), ("#C9430F", "#8E2A0A")), ("#FFFFFF", "#E6ECF7", "#B4C1DA"), "#1C5CC8", (255, 236, 208, 150)),
    "day": (("#4FA8F0", "#86C8FA", "#BDE3FD", "#EAF7FF"), (255, 255, 255, 210), ("#7CC98C", "#3C9A62"),
            (("#FFE59A", "#FFD05C"), ("#FFB02E", "#F59312"), ("#D9760A", "#B35A05")), ("#FFFFFF", "#F1F6FC", "#CBD9EA"), "#1673D6", (255, 250, 225, 190)),
    "onyx": (("#2A2B2F", "#1B1C1F", "#121316", "#0B0C0E"), (120, 126, 140, 60), ("#1A1B1E", "#050506"),
             (("#6B7079", "#4A4E57"), ("#3A3D44", "#26282D"), ("#1C1E22", "#0F1013")), ("#50545D", "#35383F", "#1F2125"), "#C9CED8", (210, 216, 228, 120)),
    "blueprint": (("#123F9C", "#164AB3", "#1A52C2", "#1F5BD0"), (120, 170, 255, 60), ("#174BB5", "#0F3A92"),
                  (("#4F86EE", "#3E77E4"), ("#2E67D6", "#275DC9"), ("#2154BD", "#1A48A8")), ("#EAF1FF", "#CFDFFF", "#A9C4F8"), "#164AB3", (255, 255, 255, 235)),
    "paper": (("#F6EFE2", "#F3E9D8", "#EFE3CE", "#EBDCC4"), (255, 250, 238, 120), ("#DDCBAD", "#CDB792"),
              (("#D9695C", "#CE5A4D"), ("#B8433A", "#A83A32"), ("#8E2E28", "#7C2621")), ("#FFFDF8", "#F8F1E4", "#E4D8C2"), "#1E6E5C", (255, 240, 225, 90)),
    "neon": (("#12062B", "#2A0E57", "#5A1690", "#E0408F"), (255, 90, 190, 190), ("#2A0E5E", "#0B0420"),
             (("#8CFFF0", "#4FF0E0"), ("#22CFC8", "#12A9AE"), ("#0C7F8C", "#075866")), ("#FBE9FF", "#E3BFF7", "#B48ADF"), "#C21E7E", (220, 255, 250, 200)),
}


def squircle(inset: float = 56) -> QPainterPath:
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    c, s, r = np.cos(t), np.sin(t), S / 2 - inset
    x, y = np.sign(c) * np.abs(c) ** 0.4 * r + S / 2, np.sign(s) * np.abs(s) ** 0.4 * r + S / 2
    p = QPainterPath()
    p.addPolygon(QPolygonF([QPointF(a, b) for a, b in zip(x, y)]))
    p.closeSubpath()
    return p


def layer(draw, blur: float = 0) -> QImage:
    img = QImage(S, S, QImage.Format_RGBA8888_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    draw(p)
    p.end()
    if blur:
        a = np.frombuffer(img.bits(), np.uint8).reshape(S, S, 4)
        a = cv2.GaussianBlur(a, (0, 0), blur)
        img = QImage(a.tobytes(), S, S, QImage.Format_RGBA8888_Premultiplied).copy()
    return img


def gradient(a: QPointF, b: QPointF, *stops) -> QBrush:
    g = QLinearGradient(a, b)
    for at, c in stops:
        g.setColorAt(at, QColor(c))
    return QBrush(g)


def poly(*pts) -> QPainterPath:
    p = QPainterPath()
    p.addPolygon(QPolygonF([QPointF(*q) for q in pts]))
    p.closeSubpath()
    return p


def scene(small: bool, look: str = "dusk") -> QImage:
    skies, glow, ground, (roof_c, left_c, right_c), wall_c, mark, shine = LOOKS[look]
    base = squircle()
    # The cube, seen slightly from above. Its right part is behind the wall.
    cx, cy, w, h, d = 440, 520, (250 if small else 226), (262 if small else 238), (132 if small else 118)
    roof = poly((cx, cy - h / 2 - d), (cx + w, cy - h / 2), (cx, cy - h / 2 + d), (cx - w, cy - h / 2))
    left = poly((cx - w, cy - h / 2), (cx, cy - h / 2 + d), (cx, cy + h / 2 + d), (cx - w, cy + h / 2))
    right = poly((cx + w, cy - h / 2), (cx, cy - h / 2 + d), (cx, cy + h / 2 + d), (cx + w, cy + h / 2))
    wall = QPainterPath()
    wall.addRoundedRect(QRectF(560, 250, 520, 640), 44, 44)

    def draw(p: QPainter) -> None:
        p.setClipPath(base)
        p.fillRect(0, 0, S, S, gradient(QPointF(0, 60), QPointF(0, 700), (0, skies[0]), (0.45, skies[1]), (0.8, skies[2]), (1, skies[3])))
        sun = QRadialGradient(QPointF(330, 690), 420)
        sun.setColorAt(0, QColor(*glow))
        sun.setColorAt(1, QColor(*glow[:3], 0))
        p.fillRect(0, 0, S, S, sun)
        p.fillRect(0, 690, S, 340, gradient(QPointF(0, 690), QPointF(0, 980), (0, ground[0]), (1, ground[1])))
        p.drawImage(0, 0, layer(lambda q: q.fillPath(poly((cx - w, cy + h / 2 + 10), (cx, cy + h / 2 + d + 26), (cx + w + 40, cy + h / 2 + 30), (cx + 60, cy + h / 2 - 30)), QColor(3, 9, 32, 190)), 20))
        p.fillPath(left, gradient(QPointF(cx - w, cy), QPointF(cx, cy + h / 2), (0, left_c[0]), (1, left_c[1])))
        p.fillPath(right, gradient(QPointF(cx, cy), QPointF(cx + w, cy + h / 2), (0, right_c[0]), (1, right_c[1])))
        p.fillPath(roof, gradient(QPointF(cx - w, cy - h / 2), QPointF(cx + w, cy - h / 2), (0, roof_c[0]), (1, roof_c[1])))
        p.setPen(QPen(QColor(*shine), 5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(QPolygonF([QPointF(cx - w, cy - h / 2), QPointF(cx, cy - h / 2 + d), QPointF(cx + w, cy - h / 2)]))
        p.drawLine(QPointF(cx, cy - h / 2 + d), QPointF(cx, cy + h / 2 + d))
        p.setPen(Qt.NoPen)
        # The wall: pale, solid, in front.
        p.drawImage(0, 0, layer(lambda q: q.fillPath(wall.translated(-26, 14), QColor(4, 10, 34, 165)), 26))
        p.fillPath(wall, gradient(QPointF(560, 250), QPointF(980, 900), (0, wall_c[0]), (0.5, wall_c[1]), (1, wall_c[2])))
        p.setPen(QPen(QColor(255, 255, 255, 235), 6))
        p.drawPath(wall)
        # Tracking marks on the wall: what the camera solve is made from.
        if not small:
            for x, y, r in ((690, 392, 34), (826, 560, 34), (690, 728, 34)):
                p.setPen(QPen(QColor(mark), 15, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(QPointF(x - r, y), QPointF(x + r, y))
                p.drawLine(QPointF(x, y - r), QPointF(x, y + r))
        else:
            p.setPen(QPen(QColor(mark), 34, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(690, 540), QPointF(830, 540))
            p.drawLine(QPointF(760, 470), QPointF(760, 610))
        # Light along the edge of the icon, strongest at the top left.
        p.setBrush(Qt.NoBrush)
        rim = QLinearGradient(QPointF(120, 80), QPointF(900, 960))
        for at, alpha in ((0, 190), (0.3, 46), (0.7, 20), (1, 120)):
            rim.setColorAt(at, QColor(255, 255, 255, alpha))
        p.setPen(QPen(QBrush(rim), 14))
        p.drawPath(base)
    return layer(draw)


def png(size: int, look: str = "dusk") -> bytes:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    img = scene(size <= 32, look)
    a = np.frombuffer(img.bits(), np.uint8).reshape(S, S, 4)
    if size != S:
        a = cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)
    img = QImage(a.tobytes(), size, size, size * 4, QImage.Format_RGBA8888_Premultiplied)
    data = QByteArray()
    b = QBuffer(data)
    b.open(QIODevice.WriteOnly)
    img.save(b, "PNG")
    return bytes(data)


def main() -> None:
    app = QGuiApplication([])
    OUT.mkdir(exist_ok=True)
    (OUT / "icon.png").write_bytes(png(512))
    (OUT / "icons").mkdir(exist_ok=True)
    for look in LOOKS:
        (OUT / "icons" / f"{look}.png").write_bytes(png(256, look))
    sizes = (16, 24, 32, 48, 64, 128, 256)
    images, offset, head = [png(s) for s in sizes], 6 + 16 * len(sizes), b""
    for s, d in zip(sizes, images):
        head += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(d), offset)
        offset += len(d)
    (OUT / "icon.ico").write_bytes(struct.pack("<HHH", 0, 1, len(sizes)) + head + b"".join(images))
    parts = b"".join(k + struct.pack(">I", len(d) + 8) + d for k, d in ((k, png(s)) for k, s in
                     ((b"ic11", 32), (b"ic12", 64), (b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024))))
    (OUT / "icon.icns").write_bytes(b"icns" + struct.pack(">I", len(parts) + 8) + parts)
    app.quit()


if __name__ == "__main__":
    main()
