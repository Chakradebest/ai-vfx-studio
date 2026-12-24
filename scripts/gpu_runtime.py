"""Write studio/gpu/gpu_runtime.json: the NVIDIA PyTorch wheels from uv.lock for the current system.

Run it before packaging. Addresses and SHA-256 values come from the lock file, sizes from the servers.
"""

import json
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = {"win32": "win_amd64"}  # not offered on Linux: nobody has tested it in the package there


def main() -> None:
    out = ROOT / "studio/gpu/gpu_runtime.json"
    if sys.platform not in TAG:
        out.unlink(missing_ok=True)
        return
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    torch = next(p for p in lock if p["name"] == "torch" and "+cu" in p["version"])
    by: dict[str, list] = {}
    for p in lock:
        by.setdefault(p["name"], []).append(p)

    def wanted(d: dict) -> bool:
        m = d.get("marker", "")
        return d["name"].startswith(("nvidia-", "cuda-")) and ("sys_platform" not in m or f"sys_platform == '{sys.platform}'" in m)

    todo, seen, visited = [d for d in torch["dependencies"] if wanted(d)], {"torch": torch}, set()
    while todo:
        d = todo.pop()
        key = (d["name"], tuple(d.get("extra", [])))
        if key in visited:
            continue
        visited.add(key)
        p = next(q for q in by[d["name"]] if d.get("version") in (None, q["version"]))
        if p["name"] != "cuda-toolkit":  # an empty package that only lists others
            seen[p["name"]] = p
        more = p.get("dependencies", []) + [x for e in d.get("extra", []) for x in p.get("optional-dependencies", {}).get(e, [])]
        todo += [x for x in more if wanted(x)]
    rows = []
    for p in seen.values():
        w = [w for w in p["wheels"] if "musllinux" not in w["url"] and (TAG[sys.platform] in w["url"] or "none-any" in w["url"])
             and ("cp312-cp312-" in w["url"] or "py3-none" in w["url"])]
        if len(w) != 1:
            raise SystemExit(f"{p['name']}: {len(w)} wheels match")
        url = w[0]["url"]
        size = w[0].get("size") or int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30).headers["Content-Length"])
        rows.append({"name": f"{p['name']} {p['version']}", "url": url, "sha256": w[0]["hash"].removeprefix("sha256:"), "size": size})
    out.write_text(json.dumps(rows, indent=1))
    sys.stdout.write(f"{len(rows)} packages, {sum(r['size'] for r in rows) / 1e9:.2f} GB\n")


if __name__ == "__main__":
    main()
