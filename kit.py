"""fwllis upgrade kit: graphics + sound helpers (shared by every video)."""
import subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS, SR = 1080, 1920, 30, 48000
import os
HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "assets") + "/"   # put your sticker/style PNGs here
FONT = os.path.join(HERE, "Fredoka.ttf")
EMOJI = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
INK = (74, 58, 120)        # dark purple text
OUTL = (123, 98, 201)      # pill outline
SHAD = (205, 186, 240)     # lavender offset shadow
CARD = (120, 330, 840, 1493)


def font(size, wght=600):
    f = ImageFont.truetype(FONT, size)
    try:
        f.set_variation_by_axes([wght, 100])
    except Exception:
        pass
    return f


_emoji_font = None
def emoji_img(ch, px):
    global _emoji_font
    if _emoji_font is None:
        _emoji_font = ImageFont.truetype(EMOJI, 109)
    im = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((10, 10), ch, font=_emoji_font, embedded_color=True)
    im = im.crop(im.getbbox())
    s = px / im.height
    return im.resize((max(1, round(im.width * s)), px), Image.LANCZOS)


def pill(text, emoji=None, size=58, ss=3):
    """White rounded pill, purple outline, lavender offset shadow. Rendered at 3x then downsampled = clean edges."""
    S = size * ss
    f = font(S)
    l, t, r, b = f.getbbox(text)
    tw = r - l
    em = emoji_img(emoji, round(S * 1.0)) if emoji else None
    gap = round(S * 0.22)
    cw = tw + (gap + em.width if em else 0)
    padx, pady = round(S * 0.55), round(S * 0.30)
    asc, desc = f.getmetrics()
    ch = asc + desc
    bw, bh = cw + 2 * padx, ch + 2 * pady
    off = round(S * 0.12)
    lw = round(S * 0.085)
    im = Image.new("RGBA", (bw + off + 4 * ss, bh + off + 4 * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rad = bh // 2
    d.rounded_rectangle((off, off, bw + off, bh + off), rad, fill=SHAD + (255,))
    d.rounded_rectangle((0, 0, bw, bh), rad, fill=(255, 255, 255, 255), outline=OUTL + (255,), width=lw)
    d.text((padx - l, pady), text, font=f, fill=INK + (255,))
    if em:
        im.alpha_composite(em, (padx + tw + gap, pady + (ch - em.height) // 2 + round(S * 0.04)))
    return im.resize((im.width // ss, im.height // ss), Image.LANCZOS)


def paste_c(canvas, im, cx, cy, scale=1.0, rot=0.0, alpha=1.0):
    if scale != 1.0 or rot:
        im = im.rotate(rot, Image.BICUBIC, expand=True) if rot else im
        if scale != 1.0:
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
    if alpha < 1.0:
        im = im.copy(); im.putalpha(im.getchannel("A").point(lambda v: int(v * alpha)))
    canvas.alpha_composite(im, (round(cx - im.width / 2), round(cy - im.height / 2)))


def ease_out_back(x, s=1.9):
    x = min(max(x, 0), 1) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2

def smooth(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


class Clip:
    """Decode a video span to RGB frames (correct colours, lanczos scaling)."""
    def __init__(self, path, ss, dur, fps, size):
        w, h = size
        out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ss}", "-t", f"{dur}", "-i", path,
                              "-vf", f"fps={fps},scale={w}:{h}:flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=pc,format=rgb24",
                              "-f", "rawvideo", "-"], capture_output=True).stdout
        self.f = np.frombuffer(out, np.uint8).reshape(-1, h, w, 3)
    def __len__(self): return len(self.f)
    def img(self, i):
        return Image.fromarray(self.f[min(max(i, 0), len(self.f) - 1)])


_frame = _mask = _tag = None
def card_layer(frame_rgb):
    """Real clip inside the white rounded frame (full-canvas RGBA layer)."""
    global _frame, _mask
    if _frame is None:
        _frame = Image.open(A + "frame.png").convert("RGBA")
        _mask = Image.open(A + "mask.png").convert("L")
    layer = _frame.copy()
    x, y, w, h = CARD
    layer.paste(frame_rgb, (x, y), _mask)
    return layer

def tag():
    global _tag
    if _tag is None:
        _tag = Image.open(A + "tag.png").convert("RGBA")
    return _tag

def scale_layer(layer, s, alpha=1.0, pivot=(540, 1076)):
    if s == 1.0 and alpha >= 1.0:
        return layer
    w, h = layer.size
    nw, nh = round(w * s), round(h * s)
    im = layer.resize((nw, nh), Image.LANCZOS)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.paste(im, (round(pivot[0] - pivot[0] * s), round(pivot[1] - pivot[1] * s)))
    if alpha < 1.0:
        out.putalpha(out.getchannel("A").point(lambda v: int(v * alpha)))
    return out


class Encoder:
    def __init__(self, path, wav):
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                   "-i", wav, "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
                                   "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-profile:v", "high", "-bf", "2", "-g", "30",
                                   "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                                   "-c:a", "aac", "-b:a", "256k", "-ar", str(SR), "-movflags", "+faststart", "-shortest", path], stdin=subprocess.PIPE)
    def add(self, im):
        self.p.stdin.write(im.convert("RGB").tobytes())
    def close(self):
        self.p.stdin.close(); self.p.wait()


# ---------------- sound ----------------
rng = np.random.default_rng(7)
def _t(d): return np.arange(int(d * SR)) / SR
def _bp(noise, lo, hi):
    F = np.fft.rfft(noise); fr = np.fft.rfftfreq(len(noise), 1 / SR)
    F[(fr < lo) | (fr > hi)] = 0
    return np.fft.irfft(F, len(noise))

def s_pop(f0=420, f1=980, d=0.09):
    t = _t(d); f = f0 + (f1 - f0) * (t / d) ** 0.5
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 38) * np.minimum(1, t * 900)

def s_tap():
    t = _t(0.07)
    body = np.sin(2 * np.pi * (190 * t - 600 * t * t)) * np.exp(-t * 55)
    click = _bp(rng.standard_normal(len(t)), 1800, 6500) * np.exp(-t * 240) * 0.7
    tick = np.sin(2 * np.pi * 2300 * t) * np.exp(-t * 170) * 0.35
    return body + click + tick

def s_blip():
    out = np.zeros(int(0.2 * SR))
    for i, f in enumerate((988, 1319)):
        t = _t(0.11); n = np.sin(2 * np.pi * f * t) * 0.8 + np.sin(2 * np.pi * 2 * f * t) * 0.15
        n *= np.exp(-t * 26) * np.minimum(1, t * 600)
        a = int(i * 0.065 * SR); out[a:a + len(n)] += n
    return out

def s_whoosh(d=0.38, lo=500, hi=5000):
    n = rng.standard_normal(int(d * SR)); t = _t(d)
    parts = np.zeros_like(n); k = 8
    for i in range(k):
        c = lo * (hi / lo) ** (i / (k - 1))
        w = np.exp(-((t / d - (0.15 + 0.7 * i / (k - 1))) ** 2) / 0.02)
        parts += _bp(n, c * 0.7, c * 1.4) * w
    return parts * np.sin(np.pi * t / d) ** 1.5 * 0.9

def s_kick():
    t = _t(0.22); f = 48 + 90 * np.exp(-t * 32)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 15) * np.minimum(1, t * 1500)

def s_hat():
    t = _t(0.05)
    return _bp(rng.standard_normal(len(t)), 6500, 13000) * np.exp(-t * 95)

def s_clap():
    t = _t(0.16); n = _bp(rng.standard_normal(len(t)), 900, 3800)
    env = sum(np.exp(-np.maximum(t - o, 0) * 70) * (t >= o) for o in (0, 0.011, 0.023)) / 2
    return n * env

def s_bell(f, d=1.1):
    t = _t(d)
    return (np.sin(2 * np.pi * f * t) + 0.45 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-t * 6) + 0.2 * np.sin(2 * np.pi * 5.4 * f * t) * np.exp(-t * 12)) * np.exp(-t * 4.2) * np.minimum(1, t * 800)

def s_sparkle(n=5, d=0.45):
    out = np.zeros(int((d + 0.4) * SR))
    for i in range(n):
        f = rng.choice([2093, 2637, 3136, 3951, 4186])
        b = s_bell(f, 0.35) * 0.5
        a = int(i * d / n * SR); out[a:a + len(b)] += b
    return out

def s_ding_fanfare():
    out = np.zeros(int(2.2 * SR))
    for i, f in enumerate((1046.5, 1318.5, 1568, 2093)):
        b = s_bell(f, 1.5); a = int(i * 0.085 * SR); out[a:a + len(b)] += b * (0.7 if i < 3 else 1.0)
    return out


class Mix:
    def __init__(self, dur):
        self.L = np.zeros(int(dur * SR) + SR); self.R = self.L.copy(); self.dur = dur
    def add(self, snd, t, gain=1.0, pan=0.0):
        a = int(max(t, 0) * SR); b = min(a + len(snd), len(self.L)); s = snd[:b - a] * gain
        self.L[a:b] += s * (1 - max(pan, 0)); self.R[a:b] += s * (1 + min(pan, 0))
    def write(self, path, peak_db=-1.5):
        n = int(self.dur * SR); x = np.stack([self.L[:n], self.R[:n]], 1)
        fade = int(0.03 * SR); x[-fade:] *= np.linspace(1, 0, fade)[:, None]
        x = np.tanh(x * 1.1) / 1.1
        x *= 10 ** (peak_db / 20) / (np.abs(x).max() + 1e-9)
        import wave
        with wave.open(path, "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((x * 32767).astype("<i2").tobytes())
