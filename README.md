# 🎬 fwllis video kit

The Python toolkit behind the [@fwllis](https://www.youtube.com/@fwllis) Shorts: pastel frames, cute text, cover thumbnails, and **original background music made entirely by code** (no samples, no copyright issues).

## ✨ Tools
| File | What it does |
|---|---|
| `kit.py` | shared graphics + sound helpers: rounded white clip frames on pastel backgrounds, big outlined text pills, emoji, sound effects (pops, whooshes, ticks, chimes) |
| `music.py` | procedural music: chords, melody, drums in a mood (`cute`, `build`, `fails`, `gentle`), locked to a tempo so beats land on the cuts |
| `upgrade.py` | takes a finished video, fixes lighting on real footage, adds soft dissolves on hard cuts, and lays a full sound design on top. `python3 upgrade.py in.mp4 out.mp4 cute 1` |
| `covers.py` | 1080×1920 cover thumbnails that also look right in the TikTok 3:4 grid crop |
| `touch-up/trim_pauses_find.py` + `trim_pauses_apply.py` | auto-cuts silences > 0.6 s from talking clips |
| `touch-up/touchup_video_v2.1.py` | talking-clip colour + face touch-up with OpenCV |

`assets/` = the frame, mask, tag, backgrounds and stickers the kit uses. Font: [Fredoka](https://fonts.google.com/specimen/Fredoka) (SIL OFL).

## 🚀 Setup
```bash
pip install numpy pillow opencv-python
# needs ffmpeg + ffprobe on your PATH, and Noto Color Emoji for emoji text
```

## 🧠 What I learned
Frame-by-frame video processing with numpy + ffmpeg pipes, audio synthesis (oscillators, envelopes, filters), beat-syncing, and designing a consistent visual style in code.

## License
Code: MIT. Fredoka font: SIL Open Font License.
