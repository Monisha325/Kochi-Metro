"""
Tests for MetroOptimizer's constraint model. These use a small synthetic
fleet (not data/trains.json) so each test isolates one constraint and
doesn't depend on, or mutate, the real project data.
"""
import pytest

from optimizer import MetroOptimizer


def make_train(id, mileage=10000, branding_priority=5, rolling_stock=True,
                signalling=True, telecom=True, open_critical=0,
                open_non_critical=0, requires_cleaning=False, position="A01"):
    return {
        "id": id,
        "mileage": mileage,
        "branding_priority": branding_priority,
        "fitness_certificates": {
            "rolling_stock": rolling_stock,
            "signalling": signalling,
            "telecom": telecom,
        },
        "job_cards": {
            "open_critical": open_critical,
            "open_non_critical": open_non_critical,
        },
        "requires_cleaning": requires_cleaning,
        "current_stable_position": position,
    }


SAMPLE_TRAINS = [
    make_train("T01", branding_priority=10),
    make_train("T02", branding_priority=8, telecom=False),       # missing cert -> never in service
    make_train("T03", branding_priority=5, open_critical=1),     # critical job -> forced to IBL
    make_train("T04", branding_priority=6, requires_cleaning=True),
    make_train("T05", branding_priority=9),
]


@pytest.fixture
def optimizer(monkeypatch):
    monkeypatch.setattr(MetroOptimizer, "load_data", lambda self: [dict(t) for t in SAMPLE_TRAINS])
    return MetroOptimizer(overrides=[])


def test_unfit_train_never_assigned_to_service(optimizer):
    result = optimizer.solve(required_trains=2)
    service_ids = {t["id"] for t in result["solution"]["service"]}
    assert "T02" not in service_ids


def test_critical_job_card_forces_ibl(optimizer):
    result = optimizer.solve(required_trains=2)
    ibl_ids = {t["id"] for t in result["solution"]["ibl"]}
    assert "T03" in ibl_ids


def test_single_assignment_per_train(optimizer):
    result = optimizer.solve(required_trains=2)
    sol = result["solution"]
    all_ids = [t["id"] for t in sol["service"] + sol["standby"] + sol["ibl"]]
    assert sorted(all_ids) == sorted(t["id"] for t in SAMPLE_TRAINS)
    assert len(all_ids) == len(set(all_ids))


def test_required_trains_count_is_respected(optimizer):
    result = optimizer.solve(required_trains=2)
    assert len(result["solution"]["service"]) == 2


def test_override_force_bypasses_fitness_constraint(monkeypatch):
    monkeypatch.setattr(MetroOptimizer, "load_data", lambda self: [dict(t) for t in SAMPLE_TRAINS])
    overrides = [{"train_id": "T02", "action": "service", "force": True}]
    optimizer = MetroOptimizer(overrides=overrides)
    result = optimizer.solve(required_trains=2)
    service_ids = {t["id"] for t in result["solution"]["service"]}
    assert "T02" in service_ids


def test_override_without_force_does_not_bypass_fitness(monkeypatch):
    monkeypatch.setattr(MetroOptimizer, "load_data", lambda self: [dict(t) for t in SAMPLE_TRAINS])
    overrides = [{"train_id": "T02", "action": "service", "force": False}]
    optimizer = MetroOptimizer(overrides=overrides)
    result = optimizer.solve(required_trains=2)
    # service_var forced to 1 by the override AND fitness_constraint forces it
    # to 0 -> contradictory constraints -> infeasible.
    assert result["status"] == "Infeasible"


def test_ibl_capacity_is_a_real_hard_limit(monkeypatch):
    # 6 trains all need IBL (critical job cards) but ibl_capacity defaults to 5
    trains = [make_train(f"C{i}", open_critical=1) for i in range(6)]
    monkeypatch.setattr(MetroOptimizer, "load_data", lambda self: trains)
    optimizer = MetroOptimizer(overrides=[])
    result = optimizer.solve(required_trains=0)
    assert result["status"] == "Infeasible"


def test_ibl_capacity_allows_up_to_the_limit(monkeypatch):
    trains = [make_train(f"C{i}", open_critical=1) for i in range(5)]
    monkeypatch.setattr(MetroOptimizer, "load_data", lambda self: trains)
    optimizer = MetroOptimizer(overrides=[])
    result = optimizer.solve(required_trains=0)
    assert result["status"] == "Optimal"
    assert len(result["solution"]["ibl"]) == 5
