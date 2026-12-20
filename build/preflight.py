#!/usr/bin/env python3
"""
Phase II preflight: capture the exact machine and model state BEFORE any
scientific inference, so the run can be reproduced or shown to be
irreproducible.

Phase I omitted processor, memory and accelerator details from its manifest.
That gap is closed here: this script records them, and the run refuses to
start if the manifest cannot be written.

It makes NO inference calls against the benchmark. It only asks Ollama what
it is serving and asks the operating system what it is running on.
"""
import json, subprocess, platform, hashlib, sys, os, urllib.request, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import protocol as P          # the single source of every frozen constant

OLLAMA = os.environ.get("OLLAMA_HOST", P.OLLAMA_DEFAULT)
MODELS = P.MODELS


def sh(cmd):
    """Run a shell command and return its output, or None if unavailable."""
    try:
        return subprocess.run(cmd, shell=True, capture_output=True,
                              text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None


def api(path, payload=None):
    url = f"{OLLAMA}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def hardware():
    """What the run actually executed on. Absent values stay absent."""
    nv = sh("nvidia-smi --query-gpu=name,memory.total,driver_version "
            "--format=csv,noheader")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_model": sh("awk -F: '/model name/{print $2; exit}' /proc/cpuinfo"),
        "cpu_count_logical": os.cpu_count(),
        "memory_total": sh("awk '/MemTotal/{print $2\" \"$3}' /proc/meminfo"),
        "gpu": nv,
        "python": sys.version.split()[0],
        "kernel": sh("uname -r"),
        "ollama_cli_version": sh("ollama --version"),
        "disk_free_workdir": shutil.disk_usage(ROOT).free,
    }


def main():
    out = {"ollama_host": OLLAMA, "hardware": hardware(), "models": {},
           "protocol": {k: getattr(P, k) for k in dir(P) if k.isupper()}}
    try:
        tags = {m["name"]: m for m in api("/api/tags").get("models", [])}
    except Exception as e:
        sys.exit(f"PREFLIGHT FAIL: cannot reach Ollama at {OLLAMA}: {e}")

    missing = []
    for m in MODELS:
        if m not in tags:
            missing.append(m)
            continue
        info = api("/api/show", {"model": m})
        d = info.get("details", {})
        out["models"][m] = {
            # Pin by DIGEST, not by tag: a tag can be repointed at new weights.
            "digest": tags[m].get("digest"),
            "size_bytes": tags[m].get("size"),
            "modified_at": tags[m].get("modified_at"),
            "family": d.get("family"),
            "parameter_size": d.get("parameter_size"),
            "quantization_level": d.get("quantization_level"),
            # Phase I could not hold system context constant across models
            # because two of them ship a system line. Record it rather than
            # pretend it is absent.
            "ships_system_prompt": bool(info.get("system")),
            "system_prompt": info.get("system"),
            "template_sha256": hashlib.sha256(
                (info.get("template") or "").encode()).hexdigest(),
            # Ollama moved this between versions: newer builds expose it under
            # model_info["general.context_length"], older ones under
            # details["context_length"]. Phase I captured it from details and
            # this field came back null on the first Phase II preflight, so we
            # read both and record which source answered. Never guessed.
            "context_length": (
                (info.get("model_info") or {}).get("general.context_length")
                or d.get("context_length")),
            "context_length_source": (
                "model_info" if (info.get("model_info") or {}).get(
                    "general.context_length") is not None
                else ("details" if d.get("context_length") is not None
                      else "NOT_REPORTED")),
        }
    if missing:
        sys.exit(f"PREFLIGHT FAIL: models not pulled: {missing}")

    # Hash the frozen inputs so the manifest ties the run to this item set.
    for name in ("data/items.jsonl", "data/selected_records.json",
                 "data/source_records.json", "build/oracle.py",
                 "build/generate_items.py", "build/scorer.py",
                 "build/select_records.py", "build/run_confirm.py",
                 "build/protocol.py", "build/analyze.py",
                 "build/check_items.py", "build/test_oracle.py",
                 "build/test_scorer.py", "build/preflight.py"):
        p = os.path.join(ROOT, name)
        if os.path.exists(p):
            out.setdefault("input_digests", {})[name] = hashlib.sha256(
                open(p, "rb").read()).hexdigest()

    json.dump(out, open(os.path.join(ROOT, "provenance_preflight.json"), "w"),
              indent=1, sort_keys=True)
    print(json.dumps(out, indent=1, sort_keys=True))
    sysless = [m for m, v in out["models"].items() if not v["ships_system_prompt"]]
    print(f"\nmodels with a shipped system prompt : "
          f"{[m for m in MODELS if m not in sysless]}")
    print(f"models without one                  : {sysless}")
    print("PREFLIGHT: PASS")


if __name__ == "__main__":
    main()
