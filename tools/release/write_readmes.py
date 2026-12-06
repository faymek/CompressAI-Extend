"""Render English weight-repository model cards from declared configurations."""

import json
import re

from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from compressai.model_config import expand_multi_run, load_config

ROOT = Path(__file__).resolve().parents[2]


def url(value):
    return isinstance(value, str) and urlsplit(value).scheme in {"https", "http"}


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def operating_parameters(config, label):
    """Read actual numerical controls from the resolved model-card point."""
    point = config.get("point") or {}
    runtime = point.get("runtime") or {}
    metadata = {**config.get("card", {}), **point, **point.get("card", {})}
    result = {}
    for key in (
        "lambda",
        "beta",
        "quality",
        "model_qp",
        "qp_shift",
        "q_scale",
        "cumulative_levels",
        "prefix_streams",
    ):
        value = metadata.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[key] = value
    for key, value in runtime.items():
        if key == "lmb":
            result["lambda"] = value
        elif key == "index":
            result["rate_index"] = value
        elif key == "q_index" and config.get("id") == "dcvc-uf-intra":
            result["QP"] = value
        elif key != "quality_index" or "quality" not in result:
            result[key] = value
    if "lambda" in result and "quality" in result and "quality" not in runtime:
        del result["quality"]
    if not result:
        match = re.fullmatch(r"(?:mse-|msssim-)?q(\d+)", label)
        if match:
            result["quality"] = int(match.group(1))
    return result


def parameter_text(points):
    points = list({json.dumps(p, sort_keys=True): p for p in points if p}.values())
    if not points:
        return "Not documented"

    def name(key):
        return "λ" if key == "lambda" else key

    def value(v):
        return format(v, ".12g") if isinstance(v, (int, float)) else str(v)

    def one(p):
        return ", ".join(f"{name(k)} = {value(v)}" for k, v in p.items())

    if len(points) <= 8:
        return "; ".join(one(p) for p in points)
    keys = set().union(*(p.keys() for p in points))
    if keys == {"lambda"}:
        return "λ ∈ {" + ", ".join(value(p["lambda"]) for p in points) + "}"
    if keys == {"prefix_index", "postprocess"}:
        grouped = {}
        for point in points:
            grouped.setdefault(point["postprocess"], []).append(point["prefix_index"])
        sections = []
        for mode, indices in grouped.items():
            indices = sorted(set(indices))
            text = (
                f"{indices[0]}–{indices[-1]}"
                if indices == list(range(indices[0], indices[-1] + 1))
                else "{" + ", ".join(map(str, indices)) + "}"
            )
            sections.append(f"postprocess = {mode}: prefix_index = {text}")
        return "; ".join(sections)
    return "; ".join(one(p) for p in points)


def write_coverage(methods):
    path = ROOT / "docs/model-test-coverage.md"
    if not path.exists() or not methods:
        return
    rows = [
        "| Method | Checkpoints | Author weights | Code terms | Weight redistribution |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for method in methods.values():
        weight_terms = (
            "Conditional: bundled-package terms"
            if method["weight_status"] == "conditional-bundled-package-license"
            else "Scope unconfirmed"
        )
        rows.append(
            f"| {cell(method['id'])} | {method['checkpoint_count']} | "
            f"[Release]({method['author_weights']}) | "
            f"{cell(method['code_license'])} | {weight_terms} |"
        )
    text = re.sub(
        r"(?<=<!-- publication-coverage:start -->).*?(?=<!-- publication-coverage:end -->)",
        "\n\n" + "\n".join(rows) + "\n\n",
        path.read_text(),
        flags=re.S,
    )
    path.write_text(text)


def write_readmes():
    coverage_path = ROOT / "docs/model-test-coverage.json"
    coverage = json.loads(coverage_path.read_text()) if coverage_path.exists() else {}
    reviews = {
        method["id"]: method
        for method in coverage.get("redistribution_review", {}).get("methods", [])
    }
    write_coverage(reviews)
    output = ROOT / "weight-release"
    release_path = output / "manifest.json"
    release_metadata = (
        json.loads(release_path.read_text()) if release_path.exists() else {}
    )
    source_repo = "https://github.com/faymek/CompressAI-Extend"
    source_revision = release_metadata.get("code_revision") or "master"
    source_files = f"{source_repo}/blob/{source_revision}"
    manifest = json.loads((ROOT / "build/weight-release-manifest.json").read_text())
    layout = json.loads((ROOT / "conf/weight-release-layout.json").read_text())[
        "folders"
    ]
    references, configs = defaultdict(list), {}
    point_parameters = {}
    model_parameters = {}
    loading_recipes = {}
    for path in sorted((ROOT / "conf/plan").glob("*.yaml")):
        c = load_config(path)
        if not c.get("card"):
            continue
        key = path.name
        configs[key] = c
        points = (
            expand_multi_run(c)
            if c.get("multi_run")
            else [(c.get("run_id", "default"), c)]
        )
        for label, point in points:
            count = point["card"].get("model_profile", {}).get("parameters")
            model_parameters[(key, str(label))] = (
                count.get(str(label)) if isinstance(count, dict) else count
            )
            point_parameters[(key, str(label))] = operating_parameters(
                point, str(label)
            )
            loading_recipes[(key, str(label))] = {
                "label": str(label),
                "model_id": point.get("id"),
                "run_id": point.get("run_id"),
                "model": point["model"],
                "runtime": (point.get("point") or {}).get("runtime", {}),
            }
            source = point.get("load", {}).get("path")
            if source:
                references[source].append((key, str(label)))
    groups = defaultdict(list)
    for entry in manifest["files"]:
        groups[entry["file"].split("/")[0]].append(entry)
    index = []
    root_lines = [
        "---",
        "tags:",
        "- image-compression",
        "- learned-compression",
        "- pytorch",
        "---",
        "",
        "# CompressAI-Extend — Pretrained Image Compression Models",
        "",
        "Pretrained state dictionaries for the image-compression methods supported by CompressAI-Extend.",
        "",
        "## Model collection",
        "",
        "| Method | Publication | Objectives | Checkpoints | Size (GiB) |",
        "|---|---|---|---:|---:|",
    ]
    for folder, entries in sorted(groups.items()):
        family = entries[0]["source"].split("/")[1]
        config_keys = sorted({k for e in entries for k, _ in references[e["source"]]})
        cards = [configs[k]["card"] for k in config_keys]
        paper_card = next((card for card in cards if card.get("paper")), cards[0])
        paper = paper_card.get("paper")
        objectives = sorted(
            {c.get("objective", c.get("metric", "unspecified")).upper() for c in cards}
        )
        publication, method = folder.split("-", 1)
        publication = re.sub(r"(\D+)(\d{2})$", r"\1 20\2", publication)
        if isinstance(paper, dict) and paper.get("venue") and paper.get("year"):
            publication = f"{paper['venue']} {paper['year']}"
        entries.sort(
            key=lambda e: re.sub(
                r"q(\d+)", lambda match: f"q{int(match.group(1)):06d}", e["file"]
            )
        )
        total = sum(e["bytes"] for e in entries)
        root_lines.append(
            f'| [{method}]({folder}/README.md) | {publication} | {", ".join(objectives)} | {len(entries)} | {total / 2**30:.3f} |'
        )
        title = (
            paper.get("title", paper_card["name"])
            if isinstance(paper, dict)
            else paper_card["name"]
        )
        if family == "iwave":
            title = "End-to-End Optimized Versatile Image Compression With Wavelet-Like Transform"
        paper_url = (
            paper.get("url")
            if isinstance(paper, dict)
            else paper
            if url(paper)
            else None
        )
        evidence = layout[family]["evidence"]
        if not paper_url and url(evidence) and "github.com" not in evidence:
            paper_url = evidence
        codes = []
        for card in cards:
            implementation = card.get("implementation", {})
            code = (
                implementation.get("url")
                if isinstance(implementation, dict)
                else implementation
            )
            if url(code) and code not in codes:
                codes.append(code)
        title_field = f"[{title}]({paper_url})" if paper_url else title
        code_field = "; ".join(f"[{code}]({code})" for code in codes) or "Not specified"
        lines = [
            f"# {method}",
            "",
            "## Paper and code",
            "",
            f"- **Publication:** {publication}",
            f"- **Title:** {title_field}",
            f"- **Code:** {code_field}",
        ]
        lines += [
            "",
            "## Checkpoints",
            "",
            "| Checkpoint | Objective | Operating point | Parameters (M) | Size (MiB) |",
            "|---|---|---|---:|---:|",
        ]
        for e in entries:
            refs = references[e["source"]]
            names = sorted({k for k, _ in refs})
            labels = sorted({label for _, label in refs})
            objective = (
                ", ".join(
                    sorted(
                        {
                            configs[k]["card"]
                            .get(
                                "objective",
                                configs[k]["card"].get("metric", "unspecified"),
                            )
                            .upper()
                            for k in names
                        }
                    )
                )
                or "Not specified"
            )
            parameters = [point_parameters[(key, label)] for key, label in refs]
            display_labels = parameter_text(parameters)
            filename = e["file"].split("/", 1)[1]
            counts = sorted({model_parameters[ref] for ref in refs} - {None})
            count_text = ", ".join(f"{count / 1e6:.2f}" for count in counts)
            lines.append(
                f'| [{filename}]({filename}) | {objective} | {cell(display_labels or "Not specified")} | {count_text} | {e["bytes"] / 2**20:.2f} |'
            )
            index.append(
                {
                    "default_operating_point": loading_recipes[refs[0]]["label"],
                    "file": e["file"],
                    "bytes": e["bytes"],
                    **({"sha256": e["sha256"]} if e.get("sha256") else {}),
                    "objective": objective,
                    "configurations": names,
                    "operating_points": parameters,
                    "configuration_labels": labels,
                    "loading": [loading_recipes[(key, label)] for key, label in refs],
                }
            )
        lines += ["", "## Load from Hugging Face"]
        example = next(
            (
                (e, references[e["source"]][0])
                for e in entries
                if references[e["source"]]
            ),
            None,
        )
        if example:
            entry, (key, label) = example
            lines += [
                "",
                "```python",
                "from compressai.hub import from_pretrained",
                "",
                "model = from_pretrained(",
                '    "faymek/CompressAI-Extend",',
                f'    "{entry["file"]}",',
                '    device="cuda",',
                '    revision="weights-v0.1.0-rc1",',
                ")",
                "```",
                "",
            ]
            if len(references[entry["source"]]) > 1:
                other_key, other_label = references[entry["source"]][1]
                setting = parameter_text([point_parameters[(other_key, other_label)]])
                lines += ["", f'For {setting}, use `operating_point="{other_label}"`.']
        notes = []
        unsupported = [
            e["file"].split("/", 1)[1] for e in entries if not references[e["source"]]
        ]
        if unsupported:
            notes.append(
                "Hub loading is unavailable for "
                + ", ".join(f"`{name}`" for name in unsupported)
                + "."
            )
        groups_required = sorted(
            {
                c["runtime"]["uv_group"]
                for c in cards
                if c.get("runtime", {}).get("uv_group", "none") != "none"
            }
        )
        if groups_required:
            notes.append(
                "Dependency groups: "
                + ", ".join(f"`{g}`" for g in groups_required)
                + "."
            )
        if family == "lalic":
            notes.append(cards[0]["runtime"]["cuda_support"])
        if family == "iwave":
            notes.append(
                "Affine and non-affine files use separate model variants. Full-dataset evaluation is incomplete."
            )
        if family == "dpict":
            notes.append(
                "Full-curve evaluation is incomplete; see the "
                f"[evaluation coverage]({source_files}/docs/model-test-coverage.md#configuration-specific-boundaries)."
            )
        if family.startswith("mlicpp"):
            notes.append(
                "`legacy-2023/`: September 2023 release. `updated/`: corrected checkpoint release."
            )
        if family == "dcvc-uf":
            notes.append(
                "Intra-image codec only; inter-frame video coding is not included."
            )
        gap_rows = []
        for k in config_keys:
            reproduction = configs[k]["card"].get("reproduction", {})
            issues = list(reproduction.get("known_issues", []))
            if reproduction.get("known_rate_estimate_limitation"):
                issues.append(reproduction["known_rate_estimate_limitation"])
            for issue in issues:
                if not isinstance(issue, dict):
                    continue
                for dataset, measured in issue.get("affected_datasets", {}).items():
                    if "observed_relative_gap_percent" in measured:
                        settings = ", ".join(
                            parameter_text([point_parameters[(k, label)]])
                            for label in issue.get("labels", [])
                            if (k, label) in point_parameters
                        )
                        gap_rows.append(
                            (
                                settings or "Not documented",
                                dataset,
                                measured["observed_relative_gap_percent"],
                            )
                        )
                    else:
                        for label, values in measured.items():
                            if (
                                isinstance(values, dict)
                                and "observed_relative_gap_percent" in values
                            ):
                                settings = parameter_text(
                                    [point_parameters.get((k, label), {})]
                                )
                                gap_rows.append(
                                    (
                                        settings,
                                        dataset,
                                        values["observed_relative_gap_percent"],
                                    )
                                )
        if notes or gap_rows:
            if notes:
                lines += ["", "## Notes", ""]
                lines += ["- " + note for note in notes]
            if gap_rows:
                lines += [
                    "",
                    "## Estimated/actual rate gap",
                    "",
                    "| Operating point | Dataset | Gap (%) |",
                    "|---|---|---:|",
                ]
                lines += [
                    f"| {cell(point)} | {cell(dataset)} | {gap:.3f} |"
                    for point, dataset, gap in gap_rows
                ]
        licenses = []
        for card in cards:
            impl = card.get("implementation", {})
            declaration = (
                impl.get("license", card.get("license"))
                if isinstance(impl, dict)
                else card.get("license")
            )
            if declaration and declaration not in licenses:
                licenses.append(declaration)

        def license_name(declaration):
            text = declaration.lower()
            if "non-commercial" in text or "noncommercial" in text:
                return "Research and non-commercial use only"
            if any(
                word in text
                for word in [
                    "no-license",
                    "no root license",
                    "unavailable",
                    "unspecified",
                    "not-declared",
                ]
            ):
                return "Not specified in the referenced source release"
            if "bsd-style" in text:
                return "BSD-style terms with separate patent and third-party notices"
            if declaration.startswith("MIT-"):
                return "MIT"
            return declaration

        review = reviews.get(folder)
        lines += ["", "## License", ""]
        if review:
            lines.append("Source code: " + review["code_license"] + ".")
            lines += [
                "",
                f"Original weights: [author release]({review['author_weights']}).",
            ]
            if review["weight_status"] == "conditional-bundled-package-license":
                lines += [
                    "",
                    "Weight redistribution: conditional on the reference-package "
                    "[COPYING](COPYING) terms; no separate model-specific grant was found.",
                ]
            else:
                lines += ["", "Weight redistribution: license scope unconfirmed."]
            if review.get("runtime_license_note"):
                lines += ["", review["runtime_license_note"]]
        else:
            if licenses:
                lines.append(
                    "Source code: " + "; ".join(license_name(v) for v in licenses) + "."
                )
            if codes:
                lines += ["", f"Weight terms: see the [author release]({codes[0]})."]
        lines.append("")
        (output / folder / "README.md").write_text(
            re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
        )
    root_lines += [
        "",
        "Hugging Face upload is pending.",
        "",
        "## Usage",
        "",
        f"Follow the [installation guide]({source_files}/Readme.md#install). "
        "The LALIC example below also requires the `lic-lalic` "
        f"[dependency group]({source_files}/docs/lic-runtime-environments.md).",
        "",
        "```python",
        "from compressai.hub import from_pretrained",
        "",
        "model = from_pretrained(",
        '    "faymek/CompressAI-Extend",',
        '    "CVPR25-LALIC/mse-l0018.caext.pth",',
        '    device="cuda",',
        '    revision="weights-v0.1.0-rc1",',
        ")",
        "```",
        "",
        'Options: `device="cuda"` for GPU execution, `revision="<commit-hash>"` for a fixed release, and `operating_point` for shared-weight rate settings. Omitting `operating_point` selects the first published setting.',
        "",
        "Each checkpoint contains only a PyTorch state dictionary. The [manifest](manifest.json) defines the model, operating points and SHA-256 checksum.",
        "",
        "## Licenses",
        "",
        "Source-code and weight terms are listed in each method directory and its linked author release.",
        "",
        "## Citation",
        "",
        "Please cite the original publications for the models you use, and cite CompressAI when using the underlying library:",
        "",
        "```bibtex",
        "@article{begaint2020compressai,",
        "  title={CompressAI: a PyTorch library and evaluation platform for end-to-end compression research},",
        "  author={B{\\'e}gaint, Jean and Racap{\\'e}, Fabien and Feltman, Simon and Pushparaja, Akshay},",
        "  journal={arXiv preprint arXiv:2011.03029},",
        "  year={2020}",
        "}",
        "```",
        "",
    ]
    if release_metadata.get("code_revision"):
        root_lines[root_lines.index("## Usage") : root_lines.index("## Usage")] = [
            "",
            "Compatible CompressAI-Extend source: "
            f"[{release_metadata['code_revision']}]({source_repo}/tree/{source_revision}).",
            "",
        ]
    (output / "README.md").write_text("\n".join(root_lines))
    manifest_path = output / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    previous.update({"format": "compressai-extend/state-dict-v1", "checkpoints": index})
    manifest_path.write_text(json.dumps(previous, indent=2) + "\n")

    print(
        f"Wrote {len(groups) + 1} English README files and a public checkpoint index."
    )


if __name__ == "__main__":
    write_readmes()
