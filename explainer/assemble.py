"""Join chapters; add subtitles and chapter markers: python assemble.py <media_dir>"""
import json, glob, re, subprocess, sys
import numpy as np, soundfile as sf
from narration import N
M = sys.argv[1].replace("\\", "/")
NAMES = {"C0Intro": "Overview", "C1Problem": "The problem", "C2SubKV": "Version one: SubKV", "C3Reality": "Reality check", "C4Field": "Competing methods",
         "C5Tool": "The measuring tool", "C6Where": "Finding 1: where", "C7How": "Finding 2: how", "C8What": "Finding 3: what", "C9Handover": "What you inherit"}
def ts(t): return f"{int(t//3600):02}:{int(t//60%60):02}:{int(t%60):02},{int(t%1*1000):03}"
# The soundtrack is built here from the narration files: Manim's own audio mix can drop clips on re-render.
SR = 24000; track = np.zeros(0, dtype=np.float32)
off, srt, meta, lst, n = 0, [], ";FFMETADATA1\ntitle=STARK handover briefing\n", [], 0
for sc, name in NAMES.items():
    v = glob.glob(f"{M}/videos/*/1080p30/{sc}.mp4")[0]; lst.append(f"file '{v}'")
    d = float(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration", "-of", "csv=p=0", v]))
    for k, t, dur in json.load(open(f"audio/marks_{sc}.json")):
        w, sr = sf.read(f"audio/{k}.wav", dtype="float32"); assert sr == SR
        i = round((off + t) * SR); track = np.pad(track, (0, max(0, i + len(w) - len(track)))); track[i:i + len(w)] += w
        parts = []
        for s in re.split(r"(?<=[.?!]) (?=[A-Z])", N[k]):     # sentences, then lines of <= 84 characters
            cur = ""
            for w in s.split():
                if len(cur) + len(w) > 83: parts.append(cur); cur = w
                else: cur = (cur + " " + w).strip()
            parts.append(cur)
        tot = sum(map(len, parts)); a = off + t
        for p in parts:
            b = a + dur * len(p) / tot; n += 1; srt.append(f"{n}\n{ts(a)} --> {ts(b)}\n{p}\n"); a = b
    meta += f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(off*1000)}\nEND={int((off+d)*1000)}\ntitle={name}\n"; print(ts(off)[3:8], name); off += d
sf.write(f"{M}/track.wav", np.pad(track, (0, max(0, round(off * SR) - len(track)))), SR)
open("STARK_explainer.srt", "w", encoding="utf-8").write("\n".join(srt)); open(f"{M}/meta.txt", "w").write(meta); open(f"{M}/list.txt", "w").write("\n".join(lst))
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{M}/list.txt", "-i", "STARK_explainer.srt", "-i", f"{M}/meta.txt", "-i", f"{M}/track.wav", "-map", "0:v", "-map", "3:a", "-map", "1", "-map_metadata", "2", "-map_chapters", "2",
                "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-af", "loudnorm=I=-16:TP=-1.5", "-ar", "48000", "-c:s", "mov_text", "-movflags", "+faststart", "STARK_explainer.mp4"], check=True)
