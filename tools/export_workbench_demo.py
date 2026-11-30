"""Export recorded native workbench examples for a static host."""

import json
import shutil

from serve_workbench import ROOT, Workbench


def main():
    workbench = Workbench()
    bootstrap = workbench.bootstrap()
    examples = {}
    for query in bootstrap["suggestions"]:
        for k in (3, 5, 10, 20):
            for probe in range(workbench.index.nlist + 1):
                result = workbench.search(
                    {"query": query, "mode": "ivf" if probe else "exact",
                     "k": k, "nprobe": max(probe, 1)}
                )
                result["hits"] = [[hit["id"], hit["score"]] for hit in result["hits"]]
                examples.setdefault(query, {})[f"{k}:{probe}"] = result

    frontend = ROOT / "frontend"
    payload = {"bootstrap": bootstrap, "benchmarks": workbench.benchmarks(),
               "examples": examples}
    (frontend / "demo.json").write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    shutil.copyfile(ROOT / "assets/system-architecture.svg", frontend / "architecture.svg")


if __name__ == "__main__":
    main()
