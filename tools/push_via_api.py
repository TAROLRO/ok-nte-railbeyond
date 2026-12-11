# -*- coding: utf-8 -*-
"""通过 GitHub REST API 推送本地已提交的文件（git 协议在本机被重置时的兜底）。

使用 Git Data API：blob -> tree -> commit -> ref。
只推送 CHANGELOG.md / UPLOAD.md / manifest.json / rail_beyond_profile.json /
rail_beyond_task.py 这 5 个相对远端 HEAD 有变更的文件。
"""
import base64
import json
import os
import subprocess

REPO = "TAROLRO/ok-nte-railbeyond"
FILES = [
    "CHANGELOG.md",
    "UPLOAD.md",
    "manifest.json",
    "rail_beyond_profile.json",
    "rail_beyond_task.py",
]
MSG = "Fix conductor search after station clear (v1.1.1)"
ENV = dict(os.environ)
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
    ENV.pop(k, None)


def api(method, path, payload=None):
    args = ["gh", "api", "--method", method,
            "repos/%s/%s" % (REPO, path)]
    if payload is not None:
        raw = json.dumps(payload, ensure_ascii=False)
        args += ["--input", "-"]
    r = subprocess.run(args, input=(raw if payload is not None else None),
                       capture_output=True, text=True, encoding="utf-8", env=ENV)
    if r.returncode != 0:
        raise RuntimeError("API %s %s failed: %s" % (method, path, r.stderr.strip()[:400]))
    return json.loads(r.stdout) if r.stdout.strip() else {}


def main():
    head = api("GET", "git/ref/heads/main")["object"]["sha"]
    print("remote head", head)
    commit = api("GET", "git/commits/" + head)
    base_tree = commit["tree"]["sha"]

    tree_items = []
    for name in FILES:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), name
        )
        with open(path, "rb") as f:
            content = f.read()
        blob = api("POST", "git/blobs", {
            "content": base64.b64encode(content).decode("ascii"),
            "encoding": "base64",
        })
        tree_items.append({
            "path": name,
            "mode": "100644",
            "type": "blob",
            "sha": blob["sha"],
        })
        print("blob", name, blob["sha"][:10])

    tree = api("POST", "git/trees", {
        "base_tree": base_tree,
        "tree": tree_items,
    })
    new_commit = api("POST", "git/commits", {
        "message": MSG,
        "tree": tree["sha"],
        "parents": [head],
    })
    print("new commit", new_commit["sha"])

    api("PATCH", "git/refs/heads/main", {"sha": new_commit["sha"], "force": False})
    print("main updated")

    api("POST", "git/refs", {
        "ref": "refs/tags/v1.1.1",
        "sha": new_commit["sha"],
    })
    print("tag v1.1.1 created at", new_commit["sha"])


if __name__ == "__main__":
    main()
