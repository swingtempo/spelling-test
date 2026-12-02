import os
import sys

import requests

r = requests.get(
    "https://api.github.com/repos/espeak-ng/espeak-ng/git/trees/master?recursive=1", timeout=30)
if r.status_code != 200:
    print("tree fetch failed:", r.status_code)
    sys.exit(1)
saved = 0
for t in r.json()["tree"]:
    p = t["path"]
    if p.startswith("src/") and p.endswith((".c", ".h")):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        rr = requests.get(f"https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/{p}", timeout=30)
        if rr.status_code == 200:
            open(p, "w", encoding="utf-8").write(rr.text)
            saved += 1
print("saved", saved)
