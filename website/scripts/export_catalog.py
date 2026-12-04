"""Export current cards, reviewed coverage and existing aggregate R-D data.

No model execution, checkpoint reads or independent result-validation workflow.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from scipy.interpolate import PchipInterpolator


# Formal paper titles where the source card uses an implementation label.
# Each key is the primary publication URL, also exported as the Paper link.
PAPER_TITLES = {
    "https://doi.org/10.1109/TPAMI.2020.3026003":
        "End-to-End Optimized Versatile Image Compression With Wavelet-Like Transform",
    "https://arxiv.org/abs/2405.12631":
        "Efficient Learned Wavelet Image and Video Coding",
    "https://arxiv.org/abs/2303.05744":
        "QVRF: A Quantization-error-aware Variable Rate Framework for Learned Image Compression",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_curves(path, row, coverage, controls, protocol, aggregation):
    result = json.loads(path.read_text())
    recorded = row["full_dataset_evaluation"]
    labels, datasets = recorded["labels"], recorded["datasets"]
    if not labels or not datasets or not set(labels) <= result.get("points", {}).keys():
        return None
    curves = []
    for dataset in datasets:
        points = []
        for label in labels:
            value = result["points"][label].get("datasets", {}).get(dataset, {})
            actual = value.get("actual", {})
            metrics = actual.get("metrics", {})
            expected = coverage["dataset_image_counts"][dataset]
            if actual.get("num_images") != expected or len(actual.get("records", [])) != expected:
                return None
            if actual.get("failures") or any(r.get("error") for r in actual.get("records", [])):
                return None
            measured = {"bpp": metrics.get("payload_bpp"), "psnr": metrics.get("psnr"), "ms_ssim": metrics.get("ms_ssim")}
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in measured.values()):
                return None
            estimate = value.get("estimate", {}).get("metrics", {}).get("payload_bpp")
            if estimate is not None and not math.isfinite(estimate):
                return None
            points.append(dict(label=label, operatingPoint=controls.get(label, label), **measured,
                               estimated_bpp=estimate, images=expected,
                               rateWarning=value.get("rate_consistency", {}).get("passed") is False))
        curves.append(dict(dataset=dataset, protocol=protocol, aggregation=aggregation, points=points))
    return curves


def read_documented_point(source, row, coverage, controls, protocol, aggregation):
    """Read an accepted single-point actual benchmark from its recorded document."""
    recorded = row["full_dataset_evaluation"]
    if recorded["status"] != "actual-only" or len(recorded["labels"]) != 1:
        return None
    evidence = recorded["evidence"]
    path = source / evidence["file"]
    heading = f"## {evidence['section']}\n"
    text = path.read_text()
    if heading not in text:
        return None
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    marker = "### Fixed actual-coding benchmark\n"
    if marker not in section:
        return None
    table = section.split(marker, 1)[1].split("\n### ", 1)[0]
    if "| Dataset | Images | Actual payload bpp | PSNR (dB) | MS-SSIM |" not in table:
        return None
    datasets = {}
    for line in table.splitlines():
        columns = [v.strip() for v in line.strip().strip("|").split("|")]
        if len(columns) == 5 and columns[0] in recorded["datasets"]:
            dataset, images, bpp, psnr, ms_ssim = columns
            values = dict(bpp=float(bpp), psnr=float(psnr), ms_ssim=float(ms_ssim))
            if int(images) != coverage["dataset_image_counts"][dataset] or not all(math.isfinite(v) for v in values.values()):
                return None
            label = recorded["labels"][0]
            point = dict(label=label, operatingPoint=controls.get(label, label), **values,
                         estimated_bpp=None, images=int(images), rateWarning=False)
            datasets[dataset] = dict(dataset=dataset, protocol=protocol, aggregation=aggregation, points=[point])
    if set(datasets) != set(recorded["datasets"]):
        return None
    return [datasets[d] for d in recorded["datasets"]], dict(result=evidence["file"], sha256=sha256(path),
               section=evidence["section"], scope="documented accepted full-dataset aggregate")


def bd_rate(anchor, points):
    """Average relative rate over the shared PSNR interval, without extrapolation."""
    reference = sorted(anchor, key=lambda p: p["psnr"])
    measured = sorted(points, key=lambda p: p["psnr"])
    for curve in (reference, measured):
        if len(curve) < 2 or any(not math.isfinite(p[k]) for p in curve for k in ("psnr", "bpp")):
            return None
        if any(p["bpp"] <= 0 for p in curve) or any(a["psnr"] >= b["psnr"] for a, b in zip(curve, curve[1:])):
            return None
    low = max(reference[0]["psnr"], measured[0]["psnr"])
    high = min(reference[-1]["psnr"], measured[-1]["psnr"])
    if high <= low:
        return None
    integrals = []
    for curve in (reference, measured):
        interpolator = PchipInterpolator([p["psnr"] for p in curve], [math.log(p["bpp"]) for p in curve], extrapolate=False)
        integrals.append(float(interpolator.integrate(low, high)))
    percent = math.expm1((integrals[1] - integrals[0]) / (high - low)) * 100
    return dict(percent=percent, psnrRange=[low, high])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "catalog.json")
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    from compressai.model_config import expand_multi_run, load_config
    from tools.release.write_readmes import operating_parameters, parameter_text

    coverage_path = source / "docs/model-test-coverage.json"
    coverage = json.loads(coverage_path.read_text())
    manifest_path = source / "weight-release/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    selected = {r["config"]: r for r in coverage["configurations"]}
    waiting = {r["config"]: r for r in coverage["without_publishable_checkpoints"]}
    reviews = {m["id"]: m for m in coverage["redistribution_review"]["methods"]}
    assets = {}
    for entry in manifest["checkpoints"]:
        for config_name in entry["configurations"]:
            assets.setdefault("conf/plan/" + config_name, []).append(entry)
    result_paths = {}
    for path in sorted((source / "results").glob("*.json")):
        result = json.loads(path.read_text())
        result_paths.setdefault(result.get("card"), []).append(path)
    reference_path = source / "results/image/kodak/vtm.json"
    reference = json.loads(reference_path.read_text())["results"]
    anchor = [dict(bpp=rate, psnr=psnr) for rate, psnr in zip(reference["bpp"], reference["psnr-rgb"], strict=True)]
    models = []
    for path in sorted((source / "conf/plan").glob("*.yaml")):
        config = load_config(path)
        card = config.get("card")
        if not card:
            continue
        relative = path.relative_to(source).as_posix()
        row = selected.get(relative)
        group = row["publication_group"] if row else None
        review = reviews.get(group, {})
        impl = card.get("implementation", {})
        impl = {"url": impl} if isinstance(impl, str) else impl
        paper = card.get("paper", {})
        paper = {"url": paper} if isinstance(paper, str) else paper
        paper_url = paper.get("url", "")
        if not str(paper_url).startswith("https://"):
            paper_url = ""
        if paper.get("venue") and paper.get("year"):
            release = f"{paper['venue']} {paper['year']}"
        elif group:
            prefix = group.split("-", 1)[0]
            release = re.sub(r"(\D+)(\d{2})$", r"\1 20\2", prefix)
        else:
            release = " ".join(str(paper.get(k, "")) for k in ["venue", "year"]).strip()
        year = paper.get("year")
        if year is None:
            match = re.search(r"20\d{2}", release)
            year = int(match.group()) if match else None
        publication_date = str(paper.get("date") or year or "")
        rep = card.get("reproduction", {})
        measured = row["full_dataset_evaluation"] if row else {}
        points = expand_multi_run(config) if config.get("multi_run") else [(config.get("run_id", "default"), config)]
        controls = {str(label): parameter_text([operating_parameters(point, str(label))]) for label, point in points}
        profile = card.get("model_profile", {}).get("parameters")
        objective = card.get("objective")
        if not objective:
            run_id = str(config.get("run_id", ""))
            objective = "mse" if run_id.startswith("mse-") else "ms-ssim" if run_id.startswith("msssim-") else "unspecified"
        model = dict(id=path.stem, name=card.get("name", path.stem), family=card.get("family", config["id"]),
                     method=group.split("-", 1)[1] if group else card.get("family", config["id"]).upper(),
                     publicationGroup=group, release=release, publicationYear=year,
                     publicationDate=publication_date, objective=objective,
                     status=rep.get("status", "configured"), parameters=profile,
                     license=review.get("code_license", impl.get("license", card.get("license", "Not specified"))),
                     codeStatus=review.get("code_status", "not-reviewed"), weightStatus=review.get("weight_status", "no-selected-weights"),
                     authorWeights=review.get("author_weights", ""), checkpointCount=len(assets.get(relative, [])),
                     operatingPointCount=len(row["operating_points"]) if row else 0,
                     paper=paper_url, paperTitle=PAPER_TITLES.get(paper_url) or paper.get("title") or card.get("name", path.stem), implementation=impl.get("url", ""), config=relative,
                     configSha256=sha256(path), sourceEquivalence=rep.get("source_equivalence", "not recorded"),
                     coverageStatus=measured.get("status", waiting.get(relative, {}).get("status", "configured")),
                     coverageNotes=row.get("notes", "") if row else waiting.get(relative, {}).get("reason", ""),
                     officialComparison=row.get("official_comparison", "") if row else "",
                     knownIssues=[i.get("id", "Known issue") if isinstance(i, dict) else str(i) for i in rep.get("known_issues", [])],
                     curves=[])
        if measured.get("evidence"):
            model["coverageEvidence"] = measured["evidence"]
        # Partial/diagnostic records retain their status without promotion.
        if row and measured.get("status") in {"complete", "complete-with-rate-exceptions", "actual-only"}:
            protocol = config.get("eval", {}).get("actual_coding_protocol", "entropy-payload")
            if protocol == "standard":
                protocol = "entropy-payload"
            aggregation = config.get("eval", {}).get("aggregation", "per-image-macro-average")
            for result_path in result_paths.get(relative, []):
                curves = read_curves(result_path, row, coverage, controls, protocol, aggregation)
                if curves:
                    model["curves"] = curves
                    model["evidence"] = dict(result=result_path.name, sha256=sha256(result_path),
                                             scope="preparation-artifact full-dataset evaluation")
                    break
            if not model["curves"]:
                documented = read_documented_point(source, row, coverage, controls, protocol, aggregation)
                if documented:
                    model["curves"], model["evidence"] = documented
        if objective == "mse":
            kodak = next((c for c in model["curves"] if c["dataset"] == "Kodak"), None)
            comparison = bd_rate(anchor, kodak["points"]) if kodak else None
            if comparison is not None:
                model["bdRate"] = comparison
        models.append(model)
    catalog = dict(bdRateReference=dict(name="VTM", dataset="Kodak", metric="RGB-PSNR", objective="mse",
                                         interpolation="PCHIP", interval="shared PSNR range", source=reference_path.relative_to(source).as_posix(),
                                         sha256=sha256(reference_path), points=anchor), generatedAt=datetime.now(timezone.utc).isoformat(),
                   sourceRevision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
                   sourceHasChanges=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=source)),
                   coverageSha256=sha256(coverage_path), publicationManifestSha256=sha256(manifest_path),
                   publication=dict(checkpointCount=len(manifest["checkpoints"]), methodCount=len(reviews),
                                    configurationCount=len(selected), operatingPointCount=coverage["publication"]["operating_point_count"],
                                    uploaded=coverage["publication"].get("upload_status") == "uploaded"),
                   validationScope="Existing reviewed coverage and complete finite result aggregates. No checkpoint rereads, new model runs or source-equivalence claims.", models=models)
    text = json.dumps(catalog, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    assert all(marker not in text for marker in ["/home/", "/data/cluster/", "file://"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(text)
    temporary.replace(args.output)
    print(f"Exported {len(models)} configurations, {sum(bool(m['curves']) for m in models)} with curves; {len(manifest['checkpoints'])} local checkpoints. No uploads.")


if __name__ == "__main__":
    main()
