from pathlib import Path
from types import SimpleNamespace
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from QD import GridElite, QualityDiversity
from Solutions import Population
from weightedSUM_GA import Weighted_Sum_GA


class Candidate:
    def copy(self):
        return Candidate()


def _metrics(qualities, preserves_class):
    count = len(qualities)
    return SimpleNamespace(
        jaccard_loss=torch.tensor(qualities),
        jaccard_similarity=1.0 - torch.tensor(qualities),
        quality=torch.tensor(qualities),
        confidence=torch.tensor([0.5] * count),
        salient_overlap=torch.tensor([0.1] * count),
        dispersion=torch.tensor([0.5] * count),
        predicted_labels=torch.tensor([0] * count),
        preserves_class=torch.tensor(preserves_class),
        saliency_maps=torch.zeros(count, 1, 1),
    )


def test_parent_weights_favor_higher_quality():
    qd = QualityDiversity({"qd_grid": (2, 2), "device": "cpu"})
    entries = [
        GridElite((0, 0), Candidate(), {"quality": 0.1}, torch.empty(0)),
        GridElite((1, 1), Candidate(), {"quality": 0.9}, torch.empty(0)),
    ]
    low_weight, high_weight = qd._parent_weights(entries)

    assert high_weight > low_weight * 10


def test_higher_quality_replaces_incumbent_without_class_constraint():
    qd = QualityDiversity({"qd_grid": (10, 10), "device": "cpu"})
    qd._insert([Candidate(), Candidate()], _metrics([0.1, 0.9], [True, False]))

    incumbent = qd.archive[(5, 5)]
    assert not incumbent.scores["preserves_class"]
    assert float(incumbent.scores["quality"]) > 0.89


def test_best_elite_is_selected_by_maximum_quality():
    qd = QualityDiversity({"qd_grid": (10, 10), "device": "cpu"})
    qd.archive[(0, 0)] = GridElite(
        (0, 0),
        Candidate(),
        {"quality": 0.1, "preserves_class": True},
        torch.empty(0),
    )
    qd.archive[(1, 1)] = GridElite(
        (1, 1),
        Candidate(),
        {"quality": 0.9, "preserves_class": False},
        torch.empty(0),
    )

    assert qd._best_elite() is qd.archive[(1, 1)]


def test_ga_selection_uses_objective_without_class_constraint():
    ga = Weighted_Sum_GA({"device": "cpu"})
    candidates = [Candidate(), Candidate()]
    population = Population(candidates, None)
    metrics = _metrics([0.8, 0.2], [True, False])
    objective = torch.tensor([0.8, 0.2])

    best, scores = ga._select_best(population, metrics, objective)

    assert best is not candidates[1]
    assert scores["preserves_class"] is False
    assert abs(float(scores["weighted_loss"]) - 0.2) < 1e-6
