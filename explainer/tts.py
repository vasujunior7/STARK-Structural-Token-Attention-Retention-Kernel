"""Local narration: python tts.py <kokoro_model_dir>. Writes audio/*.wav and audio/durations.json."""
import json, os, re, sys, hashlib
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
from narration import N
SAY = [(r"SubKV", "Sub K V"), (r"SnapKV", "Snap K V"), (r"KVzip", "K V zip"), (r"LU-KV", "L U K V"),
       (r"\bKV\b", "K V"), (r"H2O", "H two O"), (r"HotpotQA", "Hotpot Q A"), (r"\bSTARK\b", "Stark"),
       (r"README", "read me"), (r"\bYi\b", "Yee"), (r"Qwen", "Chwen"), (r"8B", "eight B"),
       (r"Louvain", "Loovan"), (r"key-value", "key value")]
d = sys.argv[1]; os.makedirs("audio", exist_ok=True)
k = Kokoro(f"{d}/kokoro-v1.0.onnx", f"{d}/voices-v1.0.bin")
p = "audio/durations.json"; D = json.load(open(p)) if os.path.exists(p) else {}
for key, t in N.items():
    for a, b in SAY: t = re.sub(a, b, t)
    h = hashlib.md5(t.encode()).hexdigest()
    if D.get(key, {}).get("h") == h: continue
    w, sr = k.create(t, voice="af_heart", speed=1.0, lang="en-us")
    sf.write(f"audio/{key}.wav", w, sr); D[key] = {"h": h, "s": len(w) / sr}
json.dump(D, open(p, "w"))
print(round(sum(D[x]["s"] for x in N) / 60, 2), "min")
