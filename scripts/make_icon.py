"""Draw assets/icon.png, icon.ico and icon.icns: a tracked cube inside viewfinder corners."""

import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

OUT = Path(__file__).resolve().parents[1] / "assets"
SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" fill="none" stroke-linecap="round" stroke-linejoin="round">
<rect x="64" y="64" width="896" height="896" rx="200" fill="#161617"/><rect x="70" y="70" width="884" height="884" rx="194" stroke="#3B3B40" stroke-width="12"/>
<g stroke="#9C9CA5" stroke-width="44"><path d="M228 356V268a40 40 0 0 1 40-40h88"/><path d="M668 228h88a40 40 0 0 1 40 40v88"/>
<path d="M796 668v88a40 40 0 0 1-40 40h-88"/><path d="M356 796h-88a40 40 0 0 1-40-40v-88"/></g>
<path d="M512 330l158 91v182l-158 91-158-91V421z" fill="#82B1FF" fill-opacity=".16"/>
<g stroke="#F2F2F4" stroke-width="40"><path d="M512 330l158 91v182l-158 91-158-91V421z"/><path d="M354 421l158 91 158-91M512 512v182"/></g>
<circle cx="512" cy="512" r="44" fill="#82B1FF"/></svg>"""


def png(size: int) -> bytes:
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(SVG.encode())).render(p)
    p.end()
    data = QByteArray()
    b = QBuffer(data)
    b.open(QIODevice.WriteOnly)
    img.save(b, "PNG")
    return bytes(data)


def main() -> None:
    app = QGuiApplication([])
    OUT.mkdir(exist_ok=True)
    (OUT / "icon.png").write_bytes(png(512))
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
