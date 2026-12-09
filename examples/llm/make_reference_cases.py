"""Record llama.cpp's greedy continuations with top-5 log-probabilities (the reference for the bench's
--reference-test and later the GPU forward pass).

llama.cpp must run in f32, or its own rounding (8-bit activations, f16 KV cache: ~0.3 nats) hides our
errors. Make an F32 copy of the model first (dequantizing is exact), then record:

    llama-quantize --allow-requantize models/Qwen3-0.6B-Q8_0.gguf qwen3-f32.gguf F32
    python examples/llm/make_reference_cases.py --server=PATH/llama-server.exe --model=qwen3-f32.gguf --out=FILE.json

Starts llama-server on a local port (f32 KV cache, no flash attention), asks for greedy completions, stops it.
"""
import argparse
import json
import subprocess
import time
import urllib.request

PORT = 18089
N_PREDICT = 24

CHAT = "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

PROMPTS = [
    CHAT.format(system="You are Vela Okonkwo, a hauler pilot in a space game. Answer in one short sentence.",
                user="Where can I sell iron ore around here?"),
    CHAT.format(system="You are a pirate captain. Be rude and brief.", user="Please don't shoot, I'm just a miner!"),
    "The capital of France is",
    "Station log, day 41: the reactor",
]


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True, help="llama-server executable")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    server = subprocess.Popen([args.server, "-m", args.model, "--port", str(PORT), "-c", "1024", "-t", "4",
                               "-fa", "off", "-ctk", "f32", "-ctv", "f32", "--log-disable"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health")
                break
            except Exception:
                time.sleep(1)
        cases = []
        for prompt in PROMPTS:
            d = post("/completion", {"prompt": prompt, "n_predict": N_PREDICT, "temperature": 0, "n_probs": 5,
                                     "cache_prompt": False})
            steps = [{"id": p["id"], "top": [[t["id"], t["logprob"]] for t in p["top_logprobs"]]}
                     for p in d["completion_probabilities"]]
            cases.append({"prompt": prompt, "content": d["content"], "steps": steps})
            print(repr(d["content"]))
    finally:
        server.terminate()
        server.wait()
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cases, f, ensure_ascii=False, indent=1)
    print(f"{len(cases)} cases -> {args.out}")


if __name__ == "__main__":
    main()
