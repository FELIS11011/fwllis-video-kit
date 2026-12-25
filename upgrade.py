"""Generic fwllis upgrade: takes a finished video, keeps the story, and adds
  - lighting fix on real footage (removes haze / lifts dim clips), graphics untouched
  - soft 3-frame dissolves on hard cuts + light sharpening + high quality export
  - full sound design: original music locked to the cuts, pops on text, whooshes on cuts, ticks on stamps, chime at the end
usage: python3 upgrade.py <in.mp4> <out.mp4> <mood> <seed>
"""
import os, sys, subprocess, re, json, wave, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from kit import *
import music

SW, SH = 270, 480

def analyse(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={FPS},scale={SW}:{SH}:flags=area,format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
    F = np.frombuffer(out, np.uint8).reshape(-1, SH, SW, 3)
    N = len(F); G = F.astype(np.int16).sum(3) // 3
    D = np.abs(np.diff(G, axis=0)); D = np.concatenate([D[:1] * 0, D])
    dfull = D.mean((1, 2)); dtop = D[:, :80].mean((1, 2)); dcard = D[:, 86:452, 34:236].mean((1, 2))
    noise = (D[:, 86:452, 34:236] >= 2).mean((1, 2))
    strip = np.concatenate([F[:, 100:375, 2:12], F[:, 100:375, 258:268]], 2).reshape(N, -1, 3).astype(float)
    has_bg = (strip.mean((1, 2)) > 195) & (strip.std(1).mean(1) < 14)
    bl = F[:, 110:430, 27:29].min(3); br = F[:, 110:430, 241:243].min(3)
    card = has_bg & ((bl >= 246).mean((1, 2)) > 0.85) & ((br >= 246).mean((1, 2)) > 0.85)
    # hard cuts
    s = subprocess.run(["ffmpeg", "-i", path, "-vf", "select='gt(scene,0.25)',showinfo", "-an", "-f", "null", "-"], capture_output=True, text=True).stderr
    cuts = sorted({round(float(x) * FPS) for x in re.findall(r"pts_time:([0-9.]+)", s)})
    cuts = [c for c in cuts if 3 < c < N - 3]
    # old sfx onsets = where the old edit put a text pop
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "8000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32)
    e = np.array([np.sqrt((a[i:i + 400] ** 2).mean()) for i in range(0, max(len(a) - 400, 1), 400)]); act = e > 10 ** (-55 / 20)
    onsets = [i * 0.05 for i in range(1, len(e)) if act[i] and not act[i - 1]]
    # text pops (pill changes) on graphic-background frames
    pops = []; last = -99
    for i in range(8, N):
        if has_bg[i] and dtop[i] > 1.0 and dtop[i - 6:i].max() < 0.35 and i - last > 0.5 * FPS:
            pops.append(i / FPS); last = i
    # stamps / new things appearing inside a still graphic card
    ticks = []; last = -99
    for i in range(8, N):
        if card[i] and noise[i - 6:i].max() < 0.04 and dcard[i] > 0.45 and dcard[i - 5:i].max() < 0.08 and i - last > 0.4 * FPS:
            ticks.append(i / FPS); last = i
    return dict(F=F, N=N, G=G, noise=noise, has_bg=has_bg, card=card, cuts=cuts, onsets=onsets, pops=pops, ticks=ticks)


def lut_for(lum):
    """Gentle lighting fix from luma samples: remove lifted blacks, lift dim mids, never crush or darken whites."""
    p1, p50, p995 = np.percentile(lum, [1, 50, 99.5])
    black = float(np.clip(p1 - 6, 0, 64))
    if p50 > 150: black *= 0.5
    black = min(black, 0.2 * p995)
    white = max(p995, min(246.0, p995 * 1.05))
    gain = white / max(p995 - black, 1)
    mid = (p50 - black) * gain / 255
    gamma = float(np.clip(np.log(0.40) / np.log(max(mid, 1e-3)), 0.84, 1.0)) if mid < 0.36 else 1.0
    x = np.arange(256, dtype=float)
    y = np.clip((x - black) * gain, 0, 255) / 255
    y = 255 * y ** gamma
    strength = abs(black) + abs(gain - 1) * 100 + (1 - gamma) * 100
    return np.clip(y, 0, 255).astype(np.uint8), dict(black=round(black, 1), gain=round(gain, 3), gamma=round(gamma, 3)), strength


def plan_light(A):
    """Split into runs, decide where real footage is, build one LUT per run (no flicker)."""
    N = A["N"]; cls = np.zeros(N, int)        # 0 none, 1 full-screen real, 2 real clip inside the card
    real = np.convolve(A["noise"], np.ones(9) / 9, "same") > 0.12
    cls[~A["has_bg"]] = 1
    cls[A["card"] & real] = 2
    for i in range(3, N - 3):                  # median smooth
        w = cls[i - 3:i + 4]; cls[i] = np.bincount(w).argmax()
    bounds = sorted(set([0, N] + A["cuts"] + [i for i in range(1, N) if cls[i] != cls[i - 1]]))
    runs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        c = int(np.bincount(cls[a:b]).argmax())
        if c == 0 or b - a < 24 or (cls[a:b] == c).mean() < 0.8: continue
        G = A["G"][a:b:3]
        lum = G[:, 86:452, 34:236] if c == 2 else G[:, 90:440, :]
        if c == 2:                               # only real, photographic clips: skip notebooks, renders, bright graphics
            px = A["F"][a:b:3, 86:452, 34:236].reshape(-1, 3)
            if (px.min(1) >= 225).mean() > 0.22 or np.median(lum) > 170: continue
        lut, info, strength = lut_for(lum.ravel())
        if strength < 4: continue
        runs.append((a, b, c, lut, info))
    return runs


def build_audio(A, dur, mood, seed, wav):
    cues = sorted(A["onsets"] + [c / FPS for c in A["cuts"]] + A["pops"])
    ded = []
    for c in cues:
        if not ded or c - ded[-1] > 0.25: ded.append(c)
    L, R, beats, bpm = music.make(dur, mood, ded, seed)
    m = Mix(dur); n = len(m.L)
    m.L += L[:n] * 0.85; m.R += R[:n] * 0.85
    m.add(s_pop(), 0.02, 0.5)
    cutt = [c / FPS for c in A["cuts"]]
    for c in cutt: m.add(s_whoosh(0.3, 600, 6000), c - 0.17, 0.22, pan=0.2 if int(c * 10) % 2 else -0.2)
    last_cue = ded[-1] if ded else None
    for c in ded:
        if c < 0.3: continue
        if last_cue is not None and c == last_cue and c > dur - 5:
            m.add(s_ding_fanfare(), c + 0.03, 0.34); m.add(s_sparkle(5, 0.6), c + 0.3, 0.13)
        else:
            m.add(s_pop(), c + 0.03, 0.5)
    for i, t in enumerate(A["ticks"]):
        if min([abs(t - c) for c in ded] + [9]) < 0.2: continue
        m.add(s_pop(700, 1500, 0.06), t + 0.02, 0.3, pan=0.15 * (-1) ** i)
    m.write(wav, peak_db=-1.5)
    # loudness to about -15 LUFS
    s = subprocess.run(["ffmpeg", "-i", wav, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    I = float(re.findall(r"I:\s+(-?[0-9.]+) LUFS", s)[-1])
    with wave.open(wav) as w: x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
    g = 10 ** ((-15 - I) / 20)
    x = np.tanh(x * g / 0.89) * 0.89
    with wave.open(wav, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x * 32767).astype("<i2").tobytes())
    return dict(bpm=round(bpm, 2), cues=[round(c, 2) for c in ded], ticks=[round(t, 2) for t in A["ticks"]], lufs_before=I)


def render(path, outp, mood, seed):
    A = analyse(path); N = A["N"]; dur = N / FPS
    runs = plan_light(A)
    wav = outp.replace(".mp4", ".wav")
    info = build_audio(A, dur, mood, seed, wav)
    mask = np.zeros((H, W), bool)
    mk = np.array(Image.open(A_DIR + "mask.png").convert("L")) > 128
    mask[CARD[1]:CARD[1] + CARD[3], CARD[0]:CARD[0] + CARD[2]] = mk
    lut_at = {}
    for a, b, c, lut, _ in runs:
        for i in range(a, b): lut_at[i] = (c, lut)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={FPS},scale={W}:{H}:in_range=tv:out_range=pc,format=rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                            "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p,unsharp=5:5:0.35:3:3:0.0",
                            "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-profile:v", "high", "-g", "30",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                            "-c:a", "aac", "-b:a", "256k", "-ar", str(SR), "-movflags", "+faststart", "-shortest", outp], stdin=subprocess.PIPE)
    cuts = set(A["cuts"]); prev = None; fade_from = None; fade_i = 0
    for i in range(N):
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3: break
        f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        if i in lut_at:
            c, lut = lut_at[i]
            if c == 1: f = lut[f]
            else:
                f = f.copy(); f[mask] = lut[f[mask]]
        if i in cuts and prev is not None:
            fade_from = prev; fade_i = 0
        out = f
        if fade_from is not None:
            k = (fade_i + 1) / 4.0
            out = (fade_from.astype(np.float32) * (1 - k) + f.astype(np.float32) * k).astype(np.uint8)
            fade_i += 1
            if fade_i >= 3: fade_from = None
        enc.stdin.write(out.tobytes()); prev = f
    enc.stdin.close(); enc.wait(); dec.wait()
    info["light"] = [(round(a / FPS, 1), round(b / FPS, 1), "full" if c == 1 else "card", i) for a, b, c, _, i in runs]
    info["cuts"] = [round(c / FPS, 2) for c in A["cuts"]]
    return info

A_DIR = A
if __name__ == "__main__":
    inf = render(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
    print(json.dumps(inf))
