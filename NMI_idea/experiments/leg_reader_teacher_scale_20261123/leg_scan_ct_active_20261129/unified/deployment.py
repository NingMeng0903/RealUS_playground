"""Freeze and evaluate the unified student once on validation and two deployment domains."""

from __future__ import annotations

import argparse
from copy import copy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from . import policy_env as env
from ct_capture import BONE_FILE, DEFAULT_MODEL_PATH, JUNCTION_FILE, SKIN_FILE, manifest_splits, sha256

BASE = Path(__file__).resolve().parents[1]
FORMAT = "unified_student_validation_v1"
RELEASE = "unified_policy_deployment_v1"
TASKS = ("full", "cued")
ARMS = ("without_cue", "with_cue")
POLICIES = frozenset(("direct", "fixed_review", "belief_mpc", "proxy", "student"))


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def claim_path(protocol, stage):
    # Anchor single use to the declared family split, across renamed models
    # and alternate output directories.
    directory = BASE / "sealed_validation"
    return directory / f"unified_{protocol['split_manifest']['sha256']}.{stage}_started"


def pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path)}


def checked(record):
    path = Path(record["path"])
    if sha256(path) != record["sha256"]:
        raise PermissionError(f"Frozen input changed: {path}")
    return path


def source_files():
    shared = ("ct_capture.py", "stress_geometry.py", "blender_adapter.py",
              "ct_topology.py", "native_wall.py",
              "physical_v3/capture_physical.py", "physical_v4_cued/capture_local.py")
    experiments = BASE.parents[1]
    atlas = experiments / "anatomical_gps_unified_20261126"
    external = (atlas / "reader/harmonic_pullback.py", atlas / "sim/smplx_dynamic_atlas.py")
    return sorted((BASE / "unified").glob("*.py")) + [BASE / name for name in shared] + list(external)


def ct_case_panel(source, split, seed, per_parent):
    """Commit cases using only split metadata, before opening held geometry."""
    entries = []
    severe = split == "stress_test"
    specimen_ids = source.groups["case_seeds_by_parent"]
    for task in TASKS:
        for parent in source.groups[split]:
            variants = len(specimen_ids[str(parent)])
            rng = np.random.default_rng([seed, parent, 17889])
            for i in range(per_parent):
                tape = int(rng.integers(0, 2**32, dtype=np.uint64))
                shape = int(rng.integers(100, 400))
                mode = ("intact", "occluded", "target_absent", "other_absent")[(i + parent) % 4]
                request = ((parent // 3 + i) % 3 if task == "full" else (parent // 3 + i // 4) % 2)
                entries.append(env.Case(parent, i % variants, shape, tape, task, mode,
                                        (i + parent) % 3, request, severe))
    return list(np.random.default_rng([seed, 33119]).permutation(entries))


def planned_native_cases(seed, count):
    """Independent tapes on one reviewed model, crossed with all planned tasks."""
    from .policy_env import Case

    native_parent = 62029
    rng = np.random.default_rng([seed, native_parent, 552193])
    for task in TASKS:
        for i in range(count):
            tape = int(rng.integers(0, 2**32, dtype=np.uint64))
            mode = ("intact", "occluded")[i % 2]
            corridor = (i // 2) % 3
            request = corridor if task == "full" else (i // 6) % 2
            yield Case(native_parent, 0, i, tape, task, mode, corridor, request)


def policy_panel(weights, teacher, mpc, reader, budget, device):
    from .policy_analysis import Direct, FixedReview, load_mpc
    from .policy_learning import NeuralPolicy, load_models

    actor, _, student_record = load_models(weights, reader, budget, device)
    proxy, expert, _ = load_models(teacher, reader, budget, device)
    if expert is None:
        raise ValueError("Expected the final joint teacher and public proxy checkpoint")
    return {"student": NeuralPolicy(actor), "proxy": NeuralPolicy(proxy),
            "belief_mpc": load_mpc(mpc, reader, budget, device),
            "direct": Direct(), "fixed_review": FixedReview()}, student_record


def read_workflow(reader_path, teacher_gate, weights, teacher, mpc, budget, device):
    from .policy_analysis import require_teacher_gate
    from .reader import load_frozen_reader
    from .teacher import reader_release_ready, reader_round

    reader = load_frozen_reader(reader_path, require_gate=True, device=device)
    if ("round" in reader.manifest or "release_ready" in reader.manifest) and not reader_release_ready(reader):
        raise PermissionError("Deployment requires a reader marked release_ready")
    require_teacher_gate(teacher_gate, teacher, mpc, reader, stage=3,
                         expected_round=reader_round(reader), final_release=True,
                         expected_total_rounds=reader.manifest.get("total_rounds"),
                         expected_budget=budget)
    panel, details = policy_panel(weights, teacher, mpc, reader, budget, device)
    details["reader_round"] = reader_round(reader)
    return reader, panel, details


def verify_student(details, student, student_gate, evaluation_path, teacher, teacher_gate, mpc, reader, manifest):
    from .capture import development_partitions
    from .policy_analysis import compare, gate

    development = read(student_gate)
    fit = development_partitions(manifest)["fit"]
    from .teacher import reader_round
    if (details.get("stage") != 4 or details.get("phase") != "online" or details.get("task") != "both"
            or details.get("reader_round") != reader_round(reader)
            or any(details.get(name, 0) <= 0 for name in ("iteration", "offline_tapes", "fresh_tapes", "updates"))
            or details.get("teacher_hash") != sha256(teacher) or details.get("mpc_hash") != sha256(mpc)
            or details.get("teacher_gate") != sha256(teacher_gate) or details.get("fit_parents") != fit):
        raise PermissionError("Expected a completed online Stage 4 student bound to the refreshed teacher")
    identity = {"student": sha256(student), "reader": reader.fingerprint,
                "teacher": sha256(teacher), "mpc": sha256(mpc), "teacher_gate": sha256(teacher_gate),
                "evaluation": sha256(evaluation_path)}
    artifacts = development.get("artifacts", {})
    if any(artifacts.get(key) != value for key, value in identity.items()):
        raise PermissionError("Development gate is not bound to the exact student and comparison panel")
    evaluation = read(evaluation_path)
    if compare(evaluation["rows"], seed=details["seed"]) != evaluation["comparisons"]:
        raise PermissionError("Stage 4 comparison failed to reproduce from the frozen development rows")
    recomputed = gate(evaluation, "student", comparators=("belief_mpc",))
    found = {(row["task"], row["arm"]) for row in recomputed["strata"]}
    if (development.get("stage") != 4 or development.get("source") != "tune_development"
            or development.get("fit_parents") != fit
            or not development.get("passed") or not recomputed["passed"] or development["strata"] != recomputed["strata"]
            or found != {(task, arm) for task in TASKS for arm in ARMS}
            or {row["parent"] for row in evaluation["rows"]} != set(manifest_splits(manifest)["tune"])):
        raise PermissionError("Stage 4 must pass both tasks and cue arms on the development cohort")


def freeze(args):
    budget = env.Budget(args.seconds, args.distance_mm)
    manifest = Path(args.manifest).resolve(strict=True)
    groups = manifest_splits(manifest)
    if groups["geometry_sha256"] != sha256(JUNCTION_FILE):
        raise PermissionError("The CT source must match the original split manifest")
    reader, _, details = read_workflow(args.reader, args.teacher_gate, args.student, args.teacher,
                                       args.mpc, budget, args.device)
    student_gate = args.student_gate or args.student.with_name("student_gate.json")
    evaluation = args.student_evaluation or args.student.with_name("evaluation.json")
    verify_student(details, args.student, student_gate, evaluation, args.teacher,
                   args.teacher_gate, args.mpc, reader, manifest)
    # Construct the validation assignment without touching any Blender asset.
    ct = env.SurfaceSource(manifest)
    validation = ct_case_panel(ct, "validate", args.validation_seed, args.ct_per_parent)
    extreme = ct_case_panel(ct, "stress_test", args.severe_seed, args.ct_per_parent)
    native = list(planned_native_cases(args.native_seed, args.native_per_task))
    reader_dir = Path(args.reader).resolve(strict=True)
    document = {
        "format": FORMAT, "decision": "FROZEN_FOR_SINGLE_VALIDATION",
        "student": pin(args.student), "teacher": pin(args.teacher), "teacher_gate": pin(args.teacher_gate),
        "student_gate": pin(student_gate), "student_development_evaluation": pin(evaluation),
        "mpc": pin(args.mpc), "split_manifest": pin(manifest),
        "reader_dir": str(reader_dir), "reader_fingerprint": reader.fingerprint,
        "source": [pin(path) for path in source_files()],
        "ct_inputs": [pin(path) for path in (JUNCTION_FILE, SKIN_FILE, BONE_FILE, Path(DEFAULT_MODEL_PATH))],
        "action_contract": env.action_contract(budget), "device": args.device,
        "ct_cases_per_parent": args.ct_per_parent, "native_cases_per_task": args.native_per_task,
        "validation_seed": args.validation_seed, "validation_cases": [asdict(case) for case in validation],
        "validation_parents": sorted(groups["validate"]),
        "severe_seed": args.severe_seed, "severe_cases": [asdict(case) for case in extreme],
        "severe_parents": sorted(groups["stress_test"]),
        "native_seed": args.native_seed, "native_cases": [asdict(case) for case in native],
        # These paths are frozen as strings. The files are opened only after release.
        "native_paths": {name: str(Path(value).absolute()) for name, value in (
            ("stages", args.native_stages), ("geometry", args.native_geometry),
            ("lines", args.native_lines), ("relations", args.native_relations),
        )},
        "arms": list(ARMS), "policies": sorted(POLICIES),
        "bootstrap_draws": 4000, "confidence": .95, "risk_limit": .20, "min_coverage": .25,
    }
    write_once(args.out, document)


def frozen_workflow(path):
    doc = read(path)
    if doc["format"] != FORMAT or doc["decision"] != "FROZEN_FOR_SINGLE_VALIDATION":
        raise PermissionError("Expected a unified frozen validation protocol")
    if [str(path.resolve()) for path in source_files()] != [entry["path"] for entry in doc["source"]]:
        raise PermissionError("Unified evaluation source file set changed")
    for reference in (*doc["source"], *doc["ct_inputs"]):
        checked(reference)
    budget = env.Budget(**doc["action_contract"]["budget"])
    if env.action_contract(budget) != doc["action_contract"]:
        raise PermissionError("Public acquisition contract changed")
    manifest = checked(doc["split_manifest"])
    ct = env.SurfaceSource(manifest)
    for split, prefix in (("validate", "validation"), ("stress_test", "severe")):
        cases = ct_case_panel(ct, split, doc[f"{prefix}_seed"], doc["ct_cases_per_parent"])
        if doc[f"{prefix}_cases"] != [asdict(case) for case in cases]:
            raise PermissionError("Frozen CT cases differ from the committed family and tape schedule")
    native = planned_native_cases(doc["native_seed"], doc["native_cases_per_task"])
    if doc["native_cases"] != [asdict(case) for case in native]:
        raise PermissionError("Frozen Blender cases differ from the committed tape schedule")
    reader, panel, details = read_workflow(
        doc["reader_dir"], checked(doc["teacher_gate"]), checked(doc["student"]),
        checked(doc["teacher"]), checked(doc["mpc"]), budget, doc["device"],
    )
    if reader.fingerprint != doc["reader_fingerprint"] or set(panel) != POLICIES:
        raise PermissionError("Frozen policy panel or Reader changed")
    verify_student(details, checked(doc["student"]), checked(doc["student_gate"]),
                   checked(doc["student_development_evaluation"]), checked(doc["teacher"]),
                   checked(doc["teacher_gate"]), checked(doc["mpc"]), reader, manifest)
    return doc, manifest, reader, panel, budget


def ratio_upper(counts, confidence, replicates, rng):
    """Conditional delivery risk under parent resampling, with separate sensitivity."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=0)
    if totals[1] <= 0:
        return None
    sampled = counts[rng.integers(len(counts), size=(replicates, len(counts)))].sum(axis=1)
    usable = sampled[sampled[:, 1] > 0]
    if not len(usable):
        return None
    parents_delivering = int((counts[:, 1] > 0).sum())
    parents_with_error = int((counts[:, 0] > 0).sum())
    sensitive = (1. if parents_with_error == parents_delivering else
                 float(beta.ppf(confidence, parents_with_error + 1, parents_delivering - parents_with_error)))
    simulated = float(np.quantile(usable[:, 0] / usable[:, 1], confidence))
    return {"upper": simulated, "conditional_risk": float(totals[0] / totals[1]),
            "parent_any_error_upper": sensitive, "bootstrap_degenerate": bool(np.ptp(usable[:, 0] / usable[:, 1]) == 0.),
            "numerator": int(totals[0]), "denominator": int(totals[1]),
            "delivering_parents": parents_delivering}


def panel_rows(result, cases):
    by_case = {case.uid: case for case in cases}
    indexed = {}
    for row in result["rows"]:
        key = row["case_key"], row["arm"], row["policy"]
        case = by_case.get(key[0])
        if (case is None or key in indexed or key[1] not in ARMS or key[2] not in POLICIES
                or asdict(case) != row["case"] or case.parent != row["parent"] or case.task != row["task"]):
            raise ValueError("Output does not match the frozen case/arm/policy assignment")
        indexed[key] = row
    expected = {(case.uid, arm, policy) for case in cases for arm in ARMS for policy in POLICIES}
    if indexed.keys() != expected:
        raise ValueError("An assigned episode was omitted or duplicated")
    return indexed


def gate_results(result, cases, doc):
    confidence, repeats = doc["confidence"], doc["bootstrap_draws"]
    rng = np.random.default_rng([doc["validation_seed"], 273553])
    indexed = panel_rows(result, cases)
    strata = []
    for task in TASKS:
        task_cases = [case for case in cases if case.task == task]
        parents = sorted({case.parent for case in task_cases})
        for arm in ARMS:
            outcome = "strict_joint" if task == "full" else "prefix_mm"
            gains, risks, side_risks = [], [], []
            requested = side_eligible = side_present = side_delivered = 0
            for parent in parents:
                matches = [case for case in task_cases if case.parent == parent]
                student = [indexed[case.uid, arm, "student"] for case in matches]
                mpc = [indexed[case.uid, arm, "belief_mpc"] for case in matches]
                gains.append(np.mean([float(a[outcome]) - float(b[outcome]) for a, b in zip(student, mpc)]))
                risks.append([sum(row["wrong"] for row in student), sum(row["accepted"] for row in student)])
                requested += sum(row["requested"] for row in student)
                side = [(case, row) for case, row in zip(matches, student) if row["side_adjudicable"]]
                side_eligible += len(side)
                wrong = sum(row["side_wrong"] for _, row in side)
                decisions = sum(bool(row["side_correct"] or row["side_wrong"]) for _, row in side)
                side_risks.append([wrong, decisions])
                side_present += sum(row["side_present"] for _, row in side)
                side_delivered += sum(row["side_present"] and row["side_decision"] == "delivery" for _, row in side)
            gains = np.asarray(gains)
            sampled = gains[rng.integers(len(parents), size=(repeats, len(parents)))].mean(axis=1)
            tail = (1. - confidence) / 2.
            bounds = np.quantile(sampled, [tail, 1. - tail]).tolist()
            main = ratio_upper(risks, confidence, repeats, rng)
            side = ratio_upper(side_risks, confidence, repeats, rng) if task == "full" else None
            main_coverage = float(sum(n for _, n in risks) / requested) if requested else 0.
            side_coverage = float(side_delivered / side_present) if side_present else 0.
            passed = (bounds[0] > 0 and main is not None and main["upper"] <= doc["risk_limit"]
                      and main_coverage >= doc["min_coverage"]
                      and (task != "full" or side is not None and side["upper"] <= doc["risk_limit"]
                           and side_coverage >= doc["min_coverage"]))
            strata.append(dict(task=task, arm=arm, outcome=outcome, parents=parents, cases=len(task_cases),
                               student_minus_mpc=float(gains.mean()), interval_95=bounds,
                               main_coverage=main_coverage, main_risk=main, side_eligible=side_eligible,
                               side_present=side_present, side_delivery_attempts_on_present=side_delivered,
                               side_coverage=side_coverage if side_eligible else None, side_risk=side,
                               passed=bool(passed)))
    return strata


def validate(args):
    from .policy_analysis import evaluate

    freeze_path = Path(args.freeze)
    doc, manifest, reader, panel, budget = frozen_workflow(freeze_path)
    source = env.SurfaceSource(manifest)
    cases = [env.Case(**entry) for entry in doc["validation_cases"]]
    if set(case.parent for case in cases) != set(source.groups["validate"]) or any(case.severe for case in cases):
        raise PermissionError("Validation must use every reserved nominal validation family")
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    lock = claim_path(doc, "validation")
    lock.parent.mkdir(parents=True, exist_ok=True)
    write_once(lock, {"freeze": pin(freeze_path), "stage": "validation"})
    args.out_dir.mkdir(parents=True, exist_ok=False)
    result = evaluate(source, reader, cases, panel, budget, seed=doc["validation_seed"])
    strata = gate_results(result, cases, doc)
    report = args.out_dir / "validation.json"
    write_once(report, {"freeze": pin(freeze_path), "passed": all(record["passed"] for record in strata),
                        "strata": strata, "evaluation": result})
    if all(record["passed"] for record in strata):
        write_once(args.out_dir / "deployment_release.json", {
            "format": RELEASE, "decision": "DEPLOYMENT_RELEASED",
            "freeze": pin(freeze_path), "validation": pin(report),
            "domains": ["extreme_ct", "native_blender"],
        })


class NativeTape(env.Tape):
    """Sample a native wall edge by mesh/vertex address, independent of action order."""

    def __init__(self, rng, sweeper):
        super().__init__(rng, sweeper.geometry)
        self.sweeper = sweeper
        self.persistent = {}

    def event(self, site, t):
        base = super().event(site, t)
        tick = int(round(float(t) * 1000.)) % (2**32)
        addresses = self.sweeper.index_to_edge
        jitter = np.empty((len(addresses), 5))
        draws = np.empty((len(addresses), 2))
        for i, (mesh, a, b) in enumerate(addresses):
            wall = int(mesh), min(int(a), int(b)), max(int(a), int(b))
            if wall not in self.persistent:
                fixed = np.random.default_rng([self.field_key, *wall, 442351])
                self.persistent[wall] = fixed.standard_normal(5)
            sample = np.random.default_rng([self.field_key, *wall, site, tick, 82163])
            jitter[i] = .74 * self.persistent[wall] + .67 * sample.standard_normal(5)
            draws[i] = sample.random(2)
        return (jitter, draws, *base[2:])


class NativeDomain:
    def __init__(self, adapter, archive):
        self.adapter = adapter
        self.template = adapter.NativeSweeper(archive, fixture=False)
        self.support = [self.template.query_supported(query) for query in adapter.QUERY_OPTIONS]

    def start(self, case, reader, budget, *, cue):
        # Wall names stay behind the renderer. Each episode starts with empty
        # provenance indices; physical jitter uses the immutable wall vertices.
        sweeper = copy(self.template)
        sweeper.wall_edges, sweeper.index_to_edge = {}, []
        engine = self.adapter.NativePhysicalGeometry(sweeper)
        engine.make_tape = lambda rng: NativeTape(rng, sweeper)
        return NativeEpisode(case, sweeper, reader, budget, offer_cue=cue, engine=engine,
                             candidate_supported=case.task == "full" and self.support[case.request])

    def grade_candidate(self, rows):
        groups = {}
        for row in rows:
            if row["task"] != "full":
                continue
            query = row["request"]
            row["side_named_adjudication"] = "uncertified_archive_correspondence"
            row["side_archive_correspondence"] = self.adapter.STATUS[query]
            row["side_geometric_candidate_supported"] = bool(self.support[query])
            groups.setdefault((query, row["arm"], row["policy"]), []).append(row)
        result = []
        for (query, arm, policy), assigned in sorted(groups.items()):
            known = [row["geometric_candidate_match"] for row in assigned
                     if row.get("geometric_candidate_match") is not None]
            decisions = {decision: sum(row["side_decision"] == decision for row in assigned)
                         for decision in ("abstain", "delivery", "absent")}
            result.append(dict(query=query, arm=arm, policy=policy, assigned=len(assigned),
                               archive_status=self.adapter.STATUS[query], decisions=decisions,
                               geometric_candidate_assessed=len(known), geometric_candidate_matches=sum(known)))
        return result


class ExtremeCTDomain(env.SurfaceSource):
    def __init__(self, manifest):
        super().__init__(manifest)
        self.warp_diagnostics = {}

    def scene(self, case):
        scene = super().scene(case)
        key = f"{case.parent}/{case.specimen}/{case.shape}"
        self.warp_diagnostics.setdefault(key, scene.stress_info)
        return scene


class NativeEpisode(env.SurfaceEpisode):
    """Keep the normal task and public decode, but withhold clinical side grading."""

    def __init__(self, *args, candidate_supported, **kwargs):
        self.candidate_supported = candidate_supported
        super().__init__(*args, **kwargs)

    def side_delivery(self, output):
        return False, False, "abstain"

    def state_record(self):
        row = super().state_record()
        row["side_adjudicable"] = False
        if self.case.task != "full" or not self.history:
            return row
        prediction = self.prediction()
        decoded = self.reader.decision(prediction)
        withheld = bool(env.as_numpy(decoded["absent_accepted"])[0, self.query_site, 1])
        offered_delivery = bool(env.as_numpy(decoded["accepted"])[0, self.query_site, 1]) and not withheld
        correspondence = None
        if self.candidate_supported and offered_delivery and row["started"]:
            correspondence, _, _ = super().side_delivery(decoded)
        row.update(
            side_decision="absent" if withheld else "delivery" if offered_delivery else "abstain",
            geometric_candidate_match=correspondence,
        )
        return row


def require_deployment(path):
    doc = read(path)
    if doc.get("format") != RELEASE or doc.get("decision") != "DEPLOYMENT_RELEASED":
        raise PermissionError("Final validation has not released unified deployment")
    freeze_path, report = checked(doc["freeze"]), read(checked(doc["validation"]))
    protocol = read(freeze_path)
    lock = claim_path(protocol, "validation")
    if read(lock).get("freeze") != pin(freeze_path):
        raise PermissionError("Release does not match the single recorded validation")
    validation = report.get("evaluation", {})
    strata = gate_results(validation, [env.Case(**case) for case in protocol["validation_cases"]], protocol)
    if report.get("freeze") != pin(freeze_path) or strata != report.get("strata") or not all(row["passed"] for row in strata):
        raise PermissionError("Validation does not satisfy the locked parent-paired criteria")
    return freeze_path


def deploy(args):
    from .policy_analysis import evaluate

    release_path = Path(args.release)
    freeze_path = require_deployment(release_path)
    doc, manifest, reader, panel, budget = frozen_workflow(freeze_path)
    lock = claim_path(doc, "deployment")
    if args.out_dir.exists() or lock.exists():
        raise FileExistsError(args.out_dir if args.out_dir.exists() else lock)

    # This is the first import of archived native renderer code and the first
    # read of any native Blender files in this workflow.
    import blender_adapter as adapter

    paths = doc["native_paths"]
    archive = adapter.load_reviewed_sources(*(Path(paths[name]) for name in ("stages", "geometry", "lines", "relations")))
    native = NativeDomain(adapter, archive)
    write_once(lock, {"release": pin(release_path), "stage": "deployment"})
    args.out_dir.mkdir(parents=True, exist_ok=False)
    ct = ExtremeCTDomain(manifest)
    cases = [env.Case(**entry) for entry in doc["severe_cases"]]
    if set(case.parent for case in cases) != set(doc["severe_parents"]) or not all(case.severe for case in cases):
        raise PermissionError("Deployment requires the original reserved extreme CT families")
    extreme = evaluate(ct, reader, cases, panel, budget, seed=doc["severe_seed"])
    panel_rows(extreme, cases)
    write_once(args.out_dir / "extreme_ct.json",
               {"release": pin(release_path), "warp_diagnostics": ct.warp_diagnostics, "evaluation": extreme})

    native_cases = [env.Case(**entry) for entry in doc["native_cases"]]
    result = evaluate(native, reader, native_cases, panel, budget, seed=doc["native_seed"])
    panel_rows(result, native_cases)
    native_side = native.grade_candidate(result["rows"])
    # A single native model supplies within-model paired scan summaries only.
    for comparison in result["comparisons"]:
        if comparison["task"] == "full":
            comparison["primary"] = "all_stations"
        for key, measure in comparison["measures"].items():
            measure["lo"] = measure["hi"] = None
            if key == "strict_joint" or key.startswith("side_"):
                measure["mean"] = None
    for summary in result["summaries"]:
        for key in summary["mean"]:
            if key == "strict_joint" or key.startswith("side_"):
                summary["mean"][key] = None
    for row in result["rows"]:
        for key in ("strict_joint", "side_present", "side_correct", "side_wrong", "side_visible_correct"):
            row[key] = None
    write_once(args.out_dir / "native_blender.json", {
        "release": pin(release_path), "source": archive.metadata, "anatomy_count": 1,
        "paired_tapes": len(native_cases), "inference_scope": "within_model_only",
        "clinical_named_side_certified": False, "native_side_candidates": native_side, "evaluation": result,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    freeze_parser = commands.add_parser("freeze", help="Lock the final student, panel, and validation procedure")
    for name in ("reader", "teacher", "teacher-gate", "student", "mpc", "out",
                 "native-stages", "native-geometry", "native-lines", "native-relations"):
        freeze_parser.add_argument(f"--{name}", type=Path, required=True)
    freeze_parser.add_argument("--student-gate", type=Path)
    freeze_parser.add_argument("--student-evaluation", type=Path)
    freeze_parser.add_argument("--manifest", type=Path, default=BASE / "split_manifest.json")
    freeze_parser.add_argument("--validation-seed", type=int, default=3932571)
    freeze_parser.add_argument("--severe-seed", type=int, default=2494439)
    freeze_parser.add_argument("--native-seed", type=int, default=6429187)
    freeze_parser.add_argument("--ct-per-parent", type=int, default=12)
    freeze_parser.add_argument("--native-per-task", type=int, default=24)
    freeze_parser.add_argument("--seconds", type=float, default=env.Budget.seconds)
    freeze_parser.add_argument("--distance-mm", type=float, default=env.Budget.distance_mm)
    freeze_parser.add_argument("--device", default="cpu")
    freeze_parser.set_defaults(operation=freeze)
    validation = commands.add_parser("validate", help="Run the sealed validation once")
    validation.add_argument("--freeze", type=Path, required=True)
    validation.add_argument("--out-dir", type=Path, required=True)
    validation.set_defaults(operation=validate)
    deployment = commands.add_parser("deploy", help="Run both fully frozen deployments once")
    deployment.add_argument("--release", type=Path, required=True)
    deployment.add_argument("--out-dir", type=Path, required=True)
    deployment.set_defaults(operation=deploy)
    args = parser.parse_args()
    if args.command == "freeze":
        seeds = [args.validation_seed, args.severe_seed, args.native_seed]
        if args.ct_per_parent < 12 or args.native_per_task < 12 or min(seeds) < 0 or len(set(seeds)) != 3:
            parser.error("Require at least twelve assignments per task and distinct nonnegative domain noise seeds")
    args.operation(args)


if __name__ == "__main__":
    main()
