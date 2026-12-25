"""Live session through lbw-web, then /api/describe; prints fps of the stream and the answer."""
import json, threading, time, httpx
B = "http://127.0.0.1:7860/lbw"
frames = []
t0 = time.time()
first = {}
def stream():
    with httpx.stream("POST", f"{B}/api/session", json={"scene": "03"}, timeout=None) as r:
        print("session", r.status_code, flush=True)
        buf = ""
        for ch in r.iter_text():
            buf += ch
            while "\n\n" in buf:
                line, buf = buf.split("\n\n", 1)
                if '"frame"' in line:
                    frames.append(time.time())
                    first.setdefault("t", time.time() - t0)
                if len(frames) > 400:
                    return
threading.Thread(target=stream, daemon=True).start()
while len(frames) < 120 and time.time() - t0 < 900:
    time.sleep(0.5)
n = len(frames)
fps = (n - 1) / (frames[-1] - frames[0]) if n > 1 else 0
print(f"first frame {first.get('t', -1):.2f} s, {n} frames, {fps:.1f} fps", flush=True)
for i in range(2):
    s = time.time()
    r = httpx.post(f"{B}/api/describe", timeout=120)
    print(f"describe {r.status_code} {time.time() - s:.2f} s: {r.text}", flush=True)
print("stop", httpx.post(f"{B}/api/stop", timeout=30).text)
