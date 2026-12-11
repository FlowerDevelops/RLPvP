#!/usr/bin/env python3
"""Download PaperMC server jar from the official Paper API.
Does NOT distribute the jar; it downloads from https://api.papermc.io/.

Usage:
  python3 download_paper.py --version 1.21.4 --out server/paper.jar
  python3 download_paper.py --version 1.21.4 --out server/  # auto-names

API docs: https://api.papermc.io/docs/swagger-ui/index.html
"""
import argparse, json, os, sys, urllib.request

API = "https://api.papermc.io/v2"

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent":"pvprl/0.1 (training server setup)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="Minecraft version (e.g. 1.21.4). Must be available on Paper API.")
    ap.add_argument("--build", default="latest", help="Build number or 'latest'")
    ap.add_argument("--out", default=".", help="Output file or directory")
    args = ap.parse_args()

    # Find build
    if args.build == "latest":
        meta = json.loads(get(f"{API}/projects/paper/versions/{args.version}/builds"))
        builds = meta.get("builds", [])
        if not builds:
            print(f"No Paper builds found for version {args.version}", file=sys.stderr)
            sys.exit(1)
        build = builds[-1]
        build_num = build["build"]
    else:
        build_num = int(args.build)
        build = json.loads(get(f"{API}/projects/paper/versions/{args.version}/builds/{build_num}"))

    download_name = build["downloads"]["application"]["name"]
    url = f"{API}/projects/paper/versions/{args.version}/builds/{build_num}/downloads/{download_name}"
    sha256 = build["downloads"]["application"]["sha256"]

    out = args.out
    if os.path.isdir(out):
        out = os.path.join(out, download_name)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    print(f"Downloading {download_name} (MC {args.version}, build {build_num})")
    print(f"From: {url}")
    data = get(url)
    import hashlib
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        print(f"SHA256 mismatch! expected {sha256} got {got}", file=sys.stderr)
        sys.exit(2)
    with open(out, "wb") as f:
        f.write(data)
    os.chmod(out, 0o755)
    print(f"Saved: {out} ({len(data)} bytes, sha256 ok)")

if __name__ == "__main__":
    main()
