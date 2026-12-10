"""Regenerate README.md results table from results/*.json."""
import json, glob, re
rows = sorted((json.load(open(f)) for f in glob.glob("results/*.json")), key=lambda r: r["n"])
tbl = "| n | square side s | picture |\n|---|---|---|\n" + "\n".join(
    f"| {r['n']} | {r['s']:.8f} | ![{r['n']}](results/{r['n']}.png) |" for r in rows)
head = open("README.head.md").read()
open("README.md", "w").write(head + "\n## Best results found\n\n" + tbl + "\n")
