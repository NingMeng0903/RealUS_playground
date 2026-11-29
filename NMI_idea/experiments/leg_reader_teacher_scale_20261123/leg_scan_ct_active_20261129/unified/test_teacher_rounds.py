from types import SimpleNamespace

import numpy as np
import pytest
import torch

from unified.policy_analysis import (
    OUTPUT_METRICS, compare, digest, gate, require_teacher_gate, teacher_route_evidence, write_json,
)
from unified.teacher import reader_round, teacher_round, validate_round_args


class _Reader:
    def __init__(self, manifest):
        self.manifest = manifest


class _Case:
    task = "full"
    parent = 17
    uid = 42


class _Episode:
    case = _Case()
    side_present = True
    side_enabled = True
    elapsed = 4.5
    distance = 12.0
    history = ((0, 0),)
    offer_cue = False
    query_site = 0
    order = np.ones((6, 1), dtype=bool)
    public = {"cue_valid": np.array(False)}
    private = {}

    @staticmethod
    def deliveries():
        return {
            "strict": np.ones(6, dtype=bool),
            "side_correct": True,
            "side_wrong": False,
            "available": np.ones(6, dtype=bool),
        }


def test_reader_round_legacy_and_round_contract():
    assert reader_round(_Reader({"stage": 1})) == 0
    assert reader_round(_Reader({"stage": 3})) == 1
    assert reader_round(_Reader({"round": 2, "stage": 3})) == 2


def test_teacher_round_legacy_and_contract():
    assert teacher_round({"stage": 2}) == 1
    assert teacher_round({"stage": 3}) == 2
    assert teacher_round({"stage": 3, "round": 1}) == 1


def test_teacher_route_evidence_reports_main_and_side():
    report = teacher_route_evidence(_Episode())
    assert report["main_all_six"]
    assert report["physical_main_all_six"]
    assert report["side_outcome"] == "present_correct"
    assert report["physically_observed_sites"] == 6
    assert report["physically_started"]


def test_teacher_route_evidence_does_not_credit_failed_cue():
    class FailedCue(_Episode):
        offer_cue = True
        public = {"cue_valid": np.array(False)}

    report = teacher_route_evidence(FailedCue())
    assert report["cue_failed"]
    assert report["empty_or_failed_cue"]
    assert not report["main_all_six"]
    assert not report["physical_main_all_six"]
    assert report["side_outcome"] == "not_observed"


def test_physical_route_support_is_independent_of_reader_delivery():
    class Ambiguous(_Episode):
        order = np.zeros((6, 2), dtype=int)
        order[0, 0] = 1
        valid = np.ones((6, 2, 3, 2), dtype=bool)
        public = {"valid": valid}
        truth = np.zeros_like(valid)
        truth[0, 0, :2, 0] = True
        truth[0, 1] = True
        private = {"side_target": truth, "near_query_junction": truth, "error_mm": np.zeros(valid.shape)}

        @staticmethod
        def deliveries():
            return {"strict": np.zeros(6, dtype=bool), "available": np.ones(6, dtype=bool)}

    row = teacher_route_evidence(Ambiguous())
    assert not row["main_all_six"]
    assert row["physical_main_all_six"]
    assert row["physical_clean_side_pair"]
    assert row["physical_clean_side_pair_count"] == 1


def test_teacher_route_evidence_distinguishes_absence_abstain():
    class Absent(_Episode):
        side_present = False
        side_enabled = True

        @staticmethod
        def deliveries():
            return {"strict": np.ones(6, dtype=bool), "side_correct": False,
                    "side_wrong": False, "side_decision": "abstain",
                    "available": np.ones(6, dtype=bool)}

    class ExplicitAbsent(Absent):
        @staticmethod
        def deliveries():
            return {"strict": np.ones(6, dtype=bool), "side_correct": True,
                    "side_wrong": False, "side_decision": "absent",
                    "available": np.ones(6, dtype=bool)}

    assert teacher_route_evidence(Absent())["side_outcome"] == "absent_abstain"
    assert teacher_route_evidence(ExplicitAbsent())["side_outcome"] == "absent_correct_explicit"


def test_final_teacher_checks_round_and_replays_gate_from_rows(tmp_path):
    reader = SimpleNamespace(fingerprint="reader-two", manifest={"round": 2, "total_rounds": 2})
    teacher, mpc = tmp_path / "teacher.pt", tmp_path / "belief_mpc.pt"
    eval_path, gate_path = tmp_path / "evaluation.json", tmp_path / "teacher_gate.json"
    budget = {"seconds": 32., "distance_mm": 1120.}
    execution = {"budget": budget}
    meta = dict(stage=3, round=2, total_rounds=2, final_release=True)
    torch.save(dict(**meta, reader=reader.fingerprint, task="both", execution=execution), teacher)
    torch.save(dict(reader=reader.fingerprint, execution=execution), mpc)
    rows = []
    for task in ("full", "cued"):
        for arm in ("with_cue", "without_cue"):
            for parent in range(1, 4):
                for policy in ("teacher", "belief_mpc", "fixed_review"):
                    measured = {key: 0. for key in OUTPUT_METRICS}
                    measured.update(strict_joint=(policy == "teacher"), prefix_mm=5. if policy == "teacher" else 0.)
                    rows.append(dict(**measured, task=task, arm=arm, parent=parent, case_key=parent,
                                     policy=policy, side_adjudicable=task == "full"))
    evidence = dict(rows=rows, comparisons=compare(rows, seed=31))
    write_json(eval_path, evidence)
    report = dict(**meta, **gate(evidence, "teacher"), reader_fingerprint=reader.fingerprint,
                  execution=execution, budget=budget, comparison_seed=31, reduced_projection_kl=True,
                  evaluation_sha256=digest(eval_path),
                  artifacts=dict(teacher=digest(teacher), mpc=digest(mpc), reader=reader.fingerprint))
    write_json(gate_path, report)
    assert require_teacher_gate(gate_path, teacher, mpc, reader, stage=3, expected_round=2,
                                expected_total_rounds=2, expected_budget=budget, final_release=True)["passed"]
    with pytest.raises(PermissionError, match="round"):
        require_teacher_gate(gate_path, teacher, mpc, reader, stage=3, expected_round=1, final_release=True)
    rows[0]["strict_joint"] = False
    write_json(eval_path, evidence)
    write_json(gate_path, {**report, "evaluation_sha256": digest(eval_path)})
    with pytest.raises(PermissionError, match="reproduce"):
        require_teacher_gate(gate_path, teacher, mpc, reader, stage=3, expected_round=2, final_release=True)


@pytest.mark.parametrize(
    "command,round_id,total,final,valid",
    [("fit", 1, 2, False, True), ("refine", 2, 2, False, True),
     ("refine", 2, 2, True, True), ("refine", 1, 1, True, True),
     ("fit", 3, 2, False, False)],
)
def test_round_argument_contract(command, round_id, total, final, valid):
    from types import SimpleNamespace
    args = SimpleNamespace(command=command, round=round_id, total_rounds=total, final=final)
    if valid:
        assert validate_round_args(args) == (round_id, total)
    else:
        with pytest.raises(ValueError):
            validate_round_args(args)
