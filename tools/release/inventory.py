"""Inventory local license declarations; never infer redistribution permission."""

import argparse
import json

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def inventory():
    rows = []
    for path in sorted((ROOT / "conf/plan").glob("*.yaml")):
        config = yaml.safe_load(path.read_text())
        card = config.get("card", {})
        if not card:
            continue
        implementation = card.get("implementation", {})
        if isinstance(implementation, str):
            implementation = {"url": implementation}
        declaration = str(
            implementation.get("license", card.get("license", "not-recorded"))
        )
        text = declaration.lower()
        status = "declaration-needs-verification"
        if any(
            word in text
            for word in ["non-commercial", "noncommercial", "research-only"]
        ):
            status = "restricted-needs-review"
        elif any(
            word in text
            for word in [
                "no-license",
                "no license",
                "not-declared",
                "unspecified",
                "unavailable",
                "not-recorded",
            ]
        ):
            status = "unresolved"
        rows.append(
            {
                "config": path.relative_to(ROOT).as_posix(),
                "family": card.get("family", config.get("id")),
                "objective": card.get("objective"),
                "source_url": implementation.get("url"),
                "source_revision": implementation.get(
                    "revision", card.get("source_revision")
                ),
                "declared_code_license": declaration,
                "review_status": status,
                "code_redistribution": "not-cleared-by-this-inventory",
                "weights_redistribution": "not-reviewed",
            }
        )
    return {
        "scope": "Local model-card declarations only; not upstream license verification or release approval.",
        "models": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = inventory()
    encoded = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path = ROOT / "docs/third-party-inventory.json"
    if args.check:
        if not path.exists() or path.read_text() != encoded:
            raise SystemExit("Inventory is stale; run tools/release/inventory.py")
    else:
        path.write_text(encoded)
    from collections import Counter

    print(dict(Counter(r["review_status"] for r in data["models"])))


if __name__ == "__main__":
    main()
