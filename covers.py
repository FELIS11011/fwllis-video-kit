"""fwllis cover/thumbnail maker. 1080x1920 covers that also look good in the TikTok 3:4 grid crop.
Safe zone: keep title + subject inside y 260..1660 (TikTok grid crops to ~y 240..1680, YouTube puts views at the bottom)."""
import os, sys, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance
from kit import A, font, emoji_img, FONT

W, H = 1080, 1920
PROJ = {  # project colour (bg tint, outline/shadow)
    "spiro": ((205, 186, 240), (123, 98, 201)),
    "case": ((164, 226, 200), (46, 140, 110)),
    "tapper": ((255, 214, 110), (196, 128, 20)),
    "carousel": ((248, 184, 198), (204, 84, 124)),
    "cat": ((255, 205, 170), (214, 112, 60)),
    "bike": ((170, 210, 245), (52, 112, 190)),
    "barn": ((255, 214, 110), (196, 128, 20)),
    "maker": ((205, 186, 240), (123, 98, 201)),
    "gift": ((186, 222, 245), (60, 130, 170)),
}

def grab(src, t, box, raw=False):
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", src, "-frames:v", "1", "-vf", "scale=1080:1920:flags=lanczos", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
    im = Image.fromarray(np.frombuffer(out, np.uint8).reshape(1920, 1080, 3))
    return im.crop(box)

def cover_fit(im, w, h, fy=0.5):
    s = max(w / im.width, h / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x = (im.width - w) // 2; y = int((im.height - h) * fy)
    return im.crop((x, y, x + w, y + h))

def pretty(im):
    """tiny pop for a thumbnail: a bit more contrast + saturation, no filter look"""
    im = ImageEnhance.Contrast(im).enhance(1.06)
    im = ImageEnhance.Color(im).enhance(1.10)
    return im.filter(ImageFilter.UnsharpMask(2, 60, 2))

def rounded(im, r, border=0, bcol=(255, 255, 255), shadow=True):
    w, h = im.size; S = 3
    m = Image.new("L", (w * S, h * S), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w * S - 1, h * S - 1), r * S, fill=255)
    m = m.resize((w, h), Image.LANCZOS)
    pad = border + 40
    out = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    if shadow:
        sh = Image.new("L", out.size, 0); ImageDraw.Draw(sh).rounded_rectangle((pad - border, pad - border + 14, pad + w + border, pad + h + border + 14), r + border, fill=90)
        out.putalpha(sh.filter(ImageFilter.GaussianBlur(16)))
        out = Image.composite(Image.new("RGBA", out.size, (90, 70, 110, 255)), out, out.getchannel("A"))
        out.putalpha(sh.filter(ImageFilter.GaussianBlur(16)))
    if border:
        b = Image.new("L", (out.width * S, out.height * S), 0)
        ImageDraw.Draw(b).rounded_rectangle(((pad - border) * S, (pad - border) * S, (pad + w + border) * S, (pad + h + border) * S), (r + border) * S, fill=255)
        b = b.resize(out.size, Image.LANCZOS)
        out.alpha_composite(Image.composite(Image.new("RGBA", out.size, bcol + (255,)), Image.new("RGBA", out.size, (0, 0, 0, 0)), b))
    ph = im.convert("RGBA"); ph.putalpha(m)
    out.alpha_composite(ph, (pad, pad))
    return out, pad

def big_title(lines, size, fill=(255, 255, 255), outline=(123, 98, 201), ow=None, shadow=(70, 50, 110), emoji=None, maxw=980):
    """chunky sticker-style title: fill + thick outline + soft drop shadow, auto-shrinks to maxw"""
    S = 2
    while True:
        f = font(size * S, 700)
        ws = [f.getbbox(l)[2] - f.getbbox(l)[0] for l in lines]
        emw = int(size * S * 1.05) if emoji else 0
        if max(ws[:-1] + [ws[-1] + emw + int(size * S * 0.15)]) <= maxw * S or size < 50: break
        size -= 4
    ow = ow or max(6, size // 8)
    asc, desc = f.getmetrics(); lh = int(size * S * 1.08)
    bw = max(ws[:-1] + [ws[-1] + emw + int(size * S * 0.15)]) + 4 * ow * S + 40
    bh = lh * len(lines) + 4 * ow * S + 60
    im = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    def draw(dst, col, stroke, off=(0, 0)):
        d = ImageDraw.Draw(dst)
        for i, l in enumerate(lines):
            wl = ws[i] + (emw + int(size * S * 0.15) if (emoji and i == len(lines) - 1) else 0)
            x = (bw - wl) // 2 - f.getbbox(l)[0] + off[0]; y = 20 + 2 * ow * S + i * lh + off[1]
            d.text((x, y), l, font=f, fill=col, stroke_width=stroke, stroke_fill=col)
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); draw(sh, shadow + (150,), ow * S * 1.0, (0, int(size * S * 0.07)))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(size * S * 0.04)))
    draw(im, outline + (255,), int(ow * S))
    draw(im, fill + (255,), 0)
    if emoji:
        e = emoji_img(emoji, int(size * S * 0.95)); l = lines[-1]
        x = (bw - (ws[-1] + emw + int(size * S * 0.15))) // 2 + ws[-1] + int(size * S * 0.15); y = 20 + 2 * ow * S + (len(lines) - 1) * lh + int(size * S * 0.12)
        im.alpha_composite(e, (x, y))
    im = im.crop(im.getbbox())
    return im.resize((im.width // S, im.height // S), Image.LANCZOS)

def sticker(name, h):
    s = Image.open(A + f"stickers/st_{name}.png").convert("RGBA"); r = h / s.height
    return s.resize((round(s.width * r), h), Image.LANCZOS)

def tagimg():
    t = Image.open(A + "tag.png").convert("RGBA"); return t.crop(t.getbbox())

def bg_for(kind, proj):
    if kind == "sparkle":
        return Image.open(A + ("bg_mint.png" if proj == "case" else "bg_fil.png")).convert("RGBA")
    col = np.array(PROJ[proj][0], float); cream = np.array((255, 248, 240), float)
    y = np.linspace(0, 1, H)[:, None, None]
    g = (cream * 0.35 + col * 0.65) * (1 - y) + (cream * 0.15 + col * 0.85) * y
    im = Image.fromarray(np.repeat(g, W, 1).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(im); rs = np.random.default_rng(hash(proj) % 999)
    for _ in range(60):  # tiny sparkle dots like the video bg
        x, yy, r = rs.integers(0, W), rs.integers(0, H), rs.integers(3, 8)
        d.ellipse((x - r, yy - r, x + r, yy + r), fill=(255, 255, 255, 170))
    return im

# ---------- styles ----------
def style_A(photo, title, emoji, proj, stk=("sparkY", "heartM")):
    """Pastel card: real photo in a white rounded card, big sticker-title above. Same look as the videos."""
    c = bg_for("sparkle", proj)
    ph = cover_fit(pretty(photo), 820, 1080, 0.45)
    card, pad = rounded(ph, 60, 16)
    c.alpha_composite(card, (130 - pad, 600 - pad))
    t = big_title(title, 132, outline=PROJ[proj][1], emoji=emoji)
    c.alpha_composite(t, ((W - t.width) // 2, 500 - t.height // 2))
    s1 = sticker(stk[0], 120); s2 = sticker(stk[1], 105)
    c.alpha_composite(s1, (900, 1560)); c.alpha_composite(s2, (70, 630))
    tg = tagimg(); c.alpha_composite(tg, ((W - tg.width) // 2, 1712))
    return c

def style_B(photo, title, emoji, proj, stk=("sparkY", "heartM")):
    """Full photo: real footage fills the frame, one huge sticker-title in the middle-top."""
    ph = cover_fit(pretty(photo), W, H, 0.5).convert("RGBA")
    # soft top gradient so the title always reads
    g = Image.new("L", (1, H)); g.putdata([int(110 * max(0, 1 - y / 900)) for y in range(H)])
    c = Image.composite(Image.new("RGBA", (W, H), (60, 40, 90, 255)), ph, g.resize((W, H)))
    t = big_title(title, 150, outline=PROJ[proj][1], emoji=emoji)
    c.alpha_composite(t, ((W - t.width) // 2, 520 - t.height // 2))
    c.alpha_composite(sticker(stk[0], 110), (905, 300))
    tg = tagimg(); c.alpha_composite(tg, ((W - tg.width) // 2, 1600))
    return c

def style_C(photo, title, emoji, proj, stk=("sparkY", "heartM")):
    """Colour-coded: each project has its own pastel colour, photo in a tilted polaroid, title on top."""
    c = bg_for("solid", proj)
    ph = cover_fit(pretty(photo), 760, 960, 0.45)
    card, pad = rounded(ph, 44, 22)
    card = card.rotate(-3, Image.BICUBIC, expand=True)
    c.alpha_composite(card, ((W - card.width) // 2, 1150 - card.height // 2))
    t = big_title(title, 140, outline=PROJ[proj][1], emoji=emoji)
    c.alpha_composite(t, ((W - t.width) // 2, 490 - t.height // 2))
    c.alpha_composite(sticker(stk[0], 120), (875, 620)); c.alpha_composite(sticker(stk[1], 100), (90, 1530))
    tg = tagimg(); c.alpha_composite(tg, ((W - tg.width) // 2, 1712))
    return c

STYLES = {"A": style_A, "B": style_B, "C": style_C}

def grid(covers, cols=3, crop34=True, gap=6, tw=360):
    """Mock profile grid. crop34 = TikTok-like 3:4 crop."""
    th = int(tw * 4 / 3) if crop34 else int(tw * 16 / 9)
    rows = (len(covers) + cols - 1) // cols
    g = Image.new("RGB", (cols * tw + (cols + 1) * gap, rows * th + (rows + 1) * gap), (255, 255, 255))
    for i, c in enumerate(covers):
        im = c.convert("RGB")
        if crop34: im = im.crop((0, 240, 1080, 1680))
        im = im.resize((tw, th), Image.LANCZOS)
        g.paste(im, (gap + (i % cols) * (tw + gap), gap + (i // cols) * (th + gap)))
    return g
