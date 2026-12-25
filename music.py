"""Original cute background music, made by code (no samples, no copyright). Locks to a tempo + phase so beats land on the cuts."""
import numpy as np
from kit import SR, s_kick, s_hat, s_clap, _bp, rng as _r

NOTE = {"C": 261.63, "D": 293.66, "E": 329.63, "F": 349.23, "G": 392.0, "A": 440.0, "Bb": 466.16}
MAJ = [0, 2, 4, 5, 7, 9, 11]
PROGS = {"sweet": [0, 4, 5, 3], "bouncy": [0, 5, 3, 4], "dreamy": [3, 0, 4, 5], "story": [0, 3, 5, 4]}
MOODS = {  # base bpm, key, progression, drum weight, melody density
    "cute":   dict(bpm=120, key="F", prog="sweet",  drums=1.0, mel=0.55),
    "build":  dict(bpm=116, key="G", prog="story",  drums=1.0, mel=0.5),
    "fails":  dict(bpm=104, key="C", prog="bouncy", drums=0.9, mel=0.6),
    "gentle": dict(bpm=100, key="D", prog="dreamy", drums=0.6, mel=0.45),
}

def _t(d): return np.arange(int(d * SR)) / SR
def pluck(f, d=0.9):           # kalimba-ish
    t = _t(d)
    return (np.sin(2*np.pi*f*t) * np.exp(-t*5.5) + 0.28*np.sin(2*np.pi*3*f*t) * np.exp(-t*16) + 0.12*np.sin(2*np.pi*5.4*f*t) * np.exp(-t*30)) * np.minimum(1, t*400)
def bell(f, d=1.2):            # glockenspiel-ish
    t = _t(d)
    return (np.sin(2*np.pi*f*t) + 0.4*np.sin(2*np.pi*2.76*f*t)*np.exp(-t*7) + 0.15*np.sin(2*np.pi*5.4*f*t)*np.exp(-t*14)) * np.exp(-t*4.5) * np.minimum(1, t*600)
def bass(f, d=0.5):
    t = _t(d)
    return (np.sin(2*np.pi*f*t) + 0.25*np.sin(2*np.pi*2*f*t)) * np.exp(-t*5) * np.minimum(1, t*200)
def pad(fs, d):
    t = _t(d); x = np.zeros_like(t)
    for f in fs:
        for det in (0.997, 1.003):
            x += np.sin(2*np.pi*f*det*t) + 0.2*np.sin(2*np.pi*2*f*det*t)
    a = int(0.12 * SR)
    env = np.ones_like(t); env[:a] = np.linspace(0, 1, a); env[-a:] = np.linspace(1, 0, a)
    return x * env / (2 * len(fs))
def rim():
    t = _t(0.05)
    return (np.sin(2*np.pi*1700*t) + 0.5*np.sin(2*np.pi*2600*t)) * np.exp(-t*120)

def deg(key, d, octave=0):
    """scale degree (can be <0 or >6) -> frequency"""
    o, i = divmod(d, 7)
    return NOTE[key] * 2 ** ((MAJ[i] + 12 * (o + octave)) / 12)

def fit_tempo(cues, base_bpm, dur, span=7):
    """Pick bpm + phase so cues land near beats."""
    cues = [c for c in cues if 0.3 < c < dur - 0.2]
    best = (1e9, base_bpm, 0.0)
    if not cues: return base_bpm, 0.0
    for bpm in np.arange(base_bpm - span, base_bpm + span + 0.01, 0.25):
        b = 60 / bpm
        for ph in np.arange(0, b, 0.01):
            e = 0
            for c in cues:
                x = ((c - ph) / b) % 1.0; e += min(x, 1 - x) ** 2
            e = e / len(cues) + 0.00002 * abs(bpm - base_bpm)
            if e < best[0]: best = (e, bpm, ph)
    return float(best[1]), float(best[2])

def make(dur, mood="cute", cues=(), seed=1, bpm=None, phase=None, end_at=None):
    """Returns (L, R, beat_times). Music starts at t=0 and resolves at the end."""
    M = MOODS[mood]; rs = np.random.default_rng(seed)
    if bpm is None: bpm, phase = fit_tempo(cues, M["bpm"], dur)
    b = 60 / bpm; key = ["F", "G", "C", "D", "A", "Bb"][seed % 6]; prog = PROGS[M["prog"]]
    n = int((dur + 2) * SR); L = np.zeros(n); R = np.zeros(n)
    def add(s, t, g=1.0, pan=0.0):
        if t < 0: return
        a = int(t * SR); e = min(a + len(s), n)
        if e <= a: return
        L[a:e] += s[:e-a] * g * (1 - max(pan, 0)); R[a:e] += s[:e-a] * g * (1 + min(pan, 0))
    t0 = phase - b * np.ceil(phase / b) if phase > 0 else 0.0   # first beat at or before 0
    nbeats = int(np.ceil((dur - t0) / b))
    end_beat = nbeats - 1 - ((nbeats - 1) % 2)                  # final hit on a strong beat near the end
    while t0 + end_beat * b > dur - 0.9 and end_beat > 4: end_beat -= 2
    beats = [t0 + i * b for i in range(nbeats)]
    arp_shapes = [[0, 2, 4, 7, 4, 2, 4, 7], [0, 4, 2, 4, 7, 4, 2, 4], [0, 2, 4, 2, 7, 4, 2, 4]]
    shape = arp_shapes[seed % 3]
    rhythms = [[1,0,1,1,0,1,0,0], [1,0,0,1,1,0,1,0], [1,1,0,1,0,0,1,0], [1,0,1,0,1,1,0,0]]
    mel_prev = 9
    for i in range(end_beat):
        t = beats[i]; bar = i // 4; bib = i % 4
        root = prog[bar % 4]
        full = bar >= 1                                        # bar 0 = light intro
        if bib == 0:
            add(pad([deg(key, root, -1), deg(key, root + 2, -1), deg(key, root + 4, -1)], 4 * b + 0.1), t, 0.10)
        for h in (0, 1):                                       # eighth notes
            te = t + h * b / 2; k = bib * 2 + h
            add(pluck(deg(key, root + shape[k], 0)), te, 0.20, pan=0.25 if k % 2 else -0.25)
            add(s_hat(), te, (0.05 if h == 0 else 0.03) * M["drums"])
        if full:
            if bib in (0, 2): add(s_kick(), t, 0.42 * M["drums"])
            if bib in (1, 3): add(rim() if mood == "fails" else s_clap(), t, (0.16 if mood == "fails" else 0.13) * M["drums"])
            if bib == 0: add(bass(deg(key, root, -2)), t, 0.36)
            if bib == 2: add(bass(deg(key, root, -2)), t + b / 2, 0.26)
            if bar % 2 == 1 or rs.random() < M["mel"] - 0.3:   # melody answers every other bar
                rh = rhythms[(seed + bar) % 4]
                for h in (0, 1):
                    if rh[bib * 2 + h]:
                        chord = [root + 7, root + 9, root + 11, root + 14]
                        if bib == 0 and h == 0: mel = min(chord, key=lambda c: abs(c - mel_prev))
                        else:
                            mel = mel_prev + int(rs.choice([-2, -1, 1, 2, 0], p=[.2, .25, .25, .2, .1]))
                            mel = int(np.clip(mel, 7, 16))
                            if mel % 7 in (3, 6): mel += 1 if rs.random() < .5 else -1   # stay pentatonic
                        mel_prev = mel
                        add(bell(deg(key, mel, 0)), t + h * b / 2, 0.15, pan=0.1)
    # ending: tonic chord + bell run
    te = beats[end_beat]
    add(s_kick(), te, 0.42 * M["drums"]); add(bass(deg(key, 0, -2), 1.2), te, 0.4)
    add(pad([deg(key, 0, -1), deg(key, 2, -1), deg(key, 4, -1)], min(1.6, dur - te + 0.3)), te, 0.14)
    for j, d in enumerate((0, 2, 4, 7)):
        add(pluck(deg(key, d, 0), 1.4), te + j * 0.07, 0.24); add(bell(deg(key, d + 7, 0), 1.4), te + j * 0.07, 0.12)
    return L, R, beats, bpm
