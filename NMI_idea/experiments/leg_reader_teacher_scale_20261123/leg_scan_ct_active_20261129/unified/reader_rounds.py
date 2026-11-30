"""Round identities and acceptance criteria for reader–teacher training."""
from __future__ import annotations

from dataclasses import dataclass

from .reader_eval import COVERAGE_FLOOR, RISK_CEILING


DEFAULT_ROUNDS = 2
WARMSTART_RISK_CEILING = .28
GATE_MODES = ('warmstart', 'intermediate', 'release')
TASKS = ('full', 'cued')
CELLS = tuple(f'{task}:{cue}' for task in TASKS for cue in (0, 1))
MATERIAL_RELEASE_CELLS = frozenset(('full:0', 'full:1', 'cued:0'))
MATERIAL_RELEASE_CONDITIONS = ('held_deformation', 'held_deformation_with_structural_drop')


@dataclass(frozen=True)
class RoundPlan:
    index: int = 0
    total: int = DEFAULT_ROUNDS

    def __post_init__(self):
        if self.total not in (1, 2, 3) or not 0 <= self.index <= self.total:
            raise ValueError('Choose 1–3 co-training rounds and a round index from zero through that total')

    @property
    def final(self):
        return self.index == self.total

    @property
    def stage(self):
        return 3 if self.index else 1

    @property
    def mode(self):
        return 'release' if self.final else 'intermediate' if self.index else 'warmstart'

    @property
    def calibration_partition(self):
        return 'calibration_stage3' if self.final else 'calibration'

    @property
    def calibration_use(self):
        return 'final_independent' if self.final else 'dev_intermediate'

    @property
    def risk_ceiling(self):
        return RISK_CEILING if self.final else WARMSTART_RISK_CEILING

    def identity(self):
        return dict(round=self.index, total_rounds=self.total, final_round=self.final,
                    stage=self.stage, gate_mode=self.mode)

    def check(self, record, label):
        if any(record.get(key) != value for key, value in self.identity().items()):
            raise PermissionError(f'{label} does not match reader round {self.index}/{self.total}')

    @classmethod
    def sealed(cls, record):
        plan = cls(record['round'], record['total_rounds'])
        plan.check(record, 'Sealed reader')
        return plan


def positive_pair(pair):
    bound = pair.get('paired_parent_ci95')
    return bound is not None and bound[0] > 0. and pair.get('net', 0) > 0


def role_risk_passes(risk, ceiling):
    upper, coverage = risk['parent_cluster_upper95'], risk['coverage']
    return upper is not None and upper <= ceiling and coverage is not None and coverage >= COVERAGE_FLOOR


def reader_cell_criteria(result, cell, plan):
    full = cell.startswith('full:')
    roles = {'main', 'side'} if full else {'main'}
    if plan.mode in ('warmstart', 'intermediate'):
        # Blind scripted capture partitions have a low physical clean side-pair
        # ceiling (~33% across assigned episodes). Non-final warmstart and
        # intermediate co-training rounds therefore enforce strict bounded risk
        # on main while verifying that side is unlocked at low error; final
        # release strictly requires both main and side at <= 20% and >= 25%.
        checks = {
            'bounded_risk': (result['risk'].keys() == roles
                             and role_risk_passes(result['risk']['main']['delivery'], plan.risk_ceiling)),
        }
        if full:
            side = result['risk']['side']['delivery']
            checks['side_warmstart_unlocked'] = (
                side['coverage'] is not None and side['coverage'] > 0.
                and side['risk'] is not None and side['risk'] <= .35
            )
    else:
        checks = {'bounded_risk': result['risk'].keys() == roles and
                  all(role_risk_passes(role['delivery'], plan.risk_ceiling) for role in result['risk'].values())}
    old = result['old_address']
    if plan.final:
        checks['old_address'] = (positive_pair(old['active_vs_repeat']) and
                                 old['active_vs_before']['net'] > 0)
    elif full and plan.mode == 'warmstart':
        # On blind scripted Stage 1 captures, random window shifts can move a
        # clear nominal view out of sector, so warmstart checks that active
        # views improve over before (no degradation); beating repeat is gated
        # once the closed-loop teacher chooses active views.
        checks['old_address'] = old['active_vs_before']['net'] > 0
    if plan.final and not full:
        checks['usable_route'] = positive_pair(result['paired_route_delta'])
    return checks


def material_criteria(ablations, *, final):
    pairs = {cell: [ablations[cell][key]['paired'] for key in MATERIAL_RELEASE_CONDITIONS]
             for cell in sorted(MATERIAL_RELEASE_CELLS)}
    macro = {}
    cases = [pair for strata in pairs.values() for pair in strata]
    complete = all(pair['delta'] is not None and pair['paired_parent_ci95'] is not None for pair in cases)
    for task in TASKS:
        deltas = [pair['delta'] for cell, strata in pairs.items() if cell.startswith(task + ':') for pair in strata]
        macro[task] = sum(deltas) / len(deltas) if all(delta is not None for delta in deltas) else None
    no_negative = complete and all(pair['paired_parent_ci95'][1] >= 0. for pair in cases)
    joint_positive = all(value is not None and value > 0. for value in macro.values())
    passed = (complete and all(pair['paired_parent_ci95'][0] > 0. for pair in cases)) if final else (
        no_negative and joint_positive)
    return dict(passed=bool(passed), no_significant_negative=bool(no_negative), macro_by_task=macro)


def check_bundle_round(manifest, fit, calibration, gate, weights):
    """Prevent an intermediate reader from being relabelled as a deployable reader."""
    records = (manifest, fit, calibration, gate, weights)
    if all('round' not in record and 'release_ready' not in record for record in records):
        return  # Legacy Stage 1/3 bundles use the original digest checks.
    plan = RoundPlan.sealed(manifest)
    for label, record in zip(('fit', 'calibration', 'gate', 'weights'), records[1:], strict=True):
        plan.check(record, label)
    if (manifest['round_lineage'] != fit['round_lineage'] or gate['round_lineage'] != fit['round_lineage']
            or [entry['round'] for entry in fit['round_lineage']] != list(range(1, plan.index + 1))
            or manifest['split_manifest_sha256'] != fit['split_manifest_sha256']
            or fit['config'] != weights['config']
            or manifest['release_ready'] is not (plan.final and gate['passed'])
            or gate['release_ready'] is not manifest['release_ready']
            or calibration['partition'] != plan.calibration_partition
            or calibration['usage'] != plan.calibration_use
            or calibration['risk_ceiling'] != plan.risk_ceiling):
        raise PermissionError('Reader calibration, release flag or lineage does not match its sealed round')
