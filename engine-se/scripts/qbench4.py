"""qbench4.py <port> <out.json> <model>: decode, concurrency sweep and prefill timing against a local vLLM engine (stdlib only).
identity: one fixed greedy prompt, 200 tokens, full text kept (compared between arms).
decode: 4 streamed completions of 600 tokens (greedy, EOS ignored), rate = (tokens - 1) / (last chunk - first chunk).
sweep: c concurrent streams of 300 tokens for c in 2..64, two rounds each, aggregate rate = tokens / wall time.
prefill: about 2k and 16k prompt tokens, max_tokens 1, 3 samples each."""
import json, os, sys, time, threading, urllib.request, statistics, uuid, hashlib

port, out, M = sys.argv[1], sys.argv[2], sys.argv[3]
URL = f"http://127.0.0.1:{port}/v1/completions"


def stream(prompt, n):
    body = {"model": M, "prompt": prompt, "max_tokens": n, "min_tokens": n, "temperature": 0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = None; txt = []
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices") and d["choices"][0].get("text"):
                last = time.perf_counter(); first = first or last; txt.append(d["choices"][0]["text"])
    return {"ttft": first - t0, "span": last - first, "usage": usage, "text": "".join(txt)}


res = {"decode": [], "sweep": {}, "prefill": []}
stream("Hello.", 50)  # warm-up
idt = stream("Question: Explain in detail how a transistor works.\nAnswer:", 200)["text"]
res["identity_text"] = idt; res["identity_sha"] = hashlib.sha256(idt.encode()).hexdigest()[:16]
print("identity", res["identity_sha"], repr(idt[:60]), flush=True)
P = "Write a long, detailed essay about the history of computing, from the abacus to modern GPUs.\n\n"
for i in range(4):
    r = stream(f"[{uuid.uuid4()}] " + P, 600); r["text"] = r["text"][:200]
    r["tok_s"] = (r["usage"]["completion_tokens"] - 1) / r["span"]; res["decode"].append(r)
    print("decode", i, round(r["tok_s"], 2), flush=True)

for c in [int(x) for x in os.getenv('SWEEP_CS', '2 4 8 16 32 48 64').split()]:
    res["sweep"][c] = []
    for rnd in range(int(os.getenv('ROUNDS', '2'))):
        rs = [None] * c
        def w(i): rs[i] = stream(f"[{uuid.uuid4()}] " + P, 300)
        t0 = time.perf_counter(); th = [threading.Thread(target=w, args=(i,)) for i in range(c)]
        [t.start() for t in th]; [t.join() for t in th]; el = time.perf_counter() - t0
        res["sweep"][c].append(sum(r["usage"]["completion_tokens"] for r in rs) / el)
    print("c", c, [round(x, 1) for x in res["sweep"][c]], flush=True)

FILL = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
for reps in (() if os.getenv('NOPF') else (130, 1040)):
    for i in range(3):
        r = stream(f"[{uuid.uuid4()}] " + FILL * reps, 1)
        pt = r["usage"]["prompt_tokens"]; res["prefill"].append({"prompt_tokens": pt, "ttft": r["ttft"], "tok_s": pt / r["ttft"]})
        print("prefill", pt, round(pt / r["ttft"]), flush=True)

json.dump(res, open(out, "w"), indent=1)
d = [r["tok_s"] for r in res["decode"]]
pf = {}
for r in res["prefill"]:
    pf.setdefault(r["prompt_tokens"], []).append(r["tok_s"])
print("RESULT id=%s c=1 median %.2f (min %.2f max %.2f) tok/s; sweep %s; prefill %s" % (
    res["identity_sha"], statistics.median(d), min(d), max(d),
    " ".join(f"c{c}={max(v):.0f}" for c, v in res["sweep"].items()),
    "; ".join(f"{k} tok: {max(v):.0f} tok/s" for k, v in pf.items())))
