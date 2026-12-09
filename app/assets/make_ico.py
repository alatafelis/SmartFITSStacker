# Writes fitstack.ico: 32-bit BMP (DIB) entries up to 128 px, PNG for 256 px, planes=1.
# (Pillow's ICO writer stores every size as PNG with planes=0; Explorer did not show it.)
import io, struct, sys
from PIL import Image

def dib(im):
    w, h = im.size
    px = im.convert("RGBA").tobytes("raw", "BGRA")
    rows = [px[y * w * 4:(y + 1) * w * 4] for y in range(h)][::-1]  # bottom-up
    mask_row = ((w + 31) // 32) * 4
    hdr = struct.pack("<IiiHHIIiiII", 40, w, h * 2, 1, 32, 0, w * h * 4 + mask_row * h, 0, 0, 0, 0)
    return hdr + b"".join(rows) + b"\0" * (mask_row * h)

def png(im):
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()

big = Image.open(sys.argv[1] if len(sys.argv) > 1 else "icon_1024.png").convert("RGBA")
small = Image.open(sys.argv[2] if len(sys.argv) > 2 else "icon_small_1024.png").convert("RGBA")
sizes = [16, 24, 32, 48, 64, 128, 256]
blobs = []
for s in sizes:
    im = (small if s <= 32 else big).resize((s, s), Image.LANCZOS)
    blobs.append((s, png(im) if s >= 256 else dib(im)))
out = struct.pack("<HHH", 0, 1, len(blobs))
off = 6 + 16 * len(blobs)
for s, data in blobs:
    out += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), off)
    off += len(data)
out += b"".join(d for _, d in blobs)
open("fitstack.ico", "wb").write(out)
print("fitstack.ico", len(out))
