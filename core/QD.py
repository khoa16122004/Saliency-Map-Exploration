import random
from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from operators import generate_offspring, init_population
from Solutions import Population
from weightedSUM_GA import SearchResult


@dataclass
class GridElite:
    cell: tuple
    candidate: object
    scores: dict
    saliency_map: torch.Tensor


class QualityDiversity:
    """Two-descriptor MAP-Elites archive over sparse perturbation maps."""

    def __init__(self, params):
        self.params = params
        self.device = torch.device(
            params.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.grid_shape = tuple(params.get("qd_grid", (10, 10)))
        if len(self.grid_shape) != 2 or min(self.grid_shape) < 1:
            raise ValueError("qd_grid must contain two positive dimensions")
        self.archive = {}
        self.init_pixel_probs = None

    def _cell(self, faithfulness, confidence):
        faithfulness_descriptor = torch.clamp((faithfulness + 1.0) / 2.0, 0.0, 1.0)
        descriptors = (faithfulness_descriptor, confidence.clamp(0.0, 1.0))
        return tuple(
            min(int(float(value) * size), size - 1)
            for value, size in zip(descriptors, self.grid_shape)
        )

    def _scores(self, metrics, index):
        return {
            "jaccard_loss": metrics.jaccard_loss[index],
            "jaccard_similarity": metrics.jaccard_similarity[index],
            "quality": metrics.quality[index],
            "confidence": metrics.confidence[index],
            "faithfulness": metrics.faithfulness[index],
            "weighted_loss": metrics.jaccard_loss[index],
            "predicted_label": metrics.predicted_labels[index],
            "preserves_class": bool(metrics.preserves_class[index].item()),
        }

    def _insert(self, population, metrics):
        inserted = 0
        for index, candidate in enumerate(population):
            scores = self._scores(metrics, index)
            cell = self._cell(scores["faithfulness"], scores["confidence"])
            incumbent = self.archive.get(cell)
            if incumbent is None or scores["quality"] > incumbent.scores["quality"]:
                self.archive[cell] = GridElite(
                    cell=cell,
                    candidate=candidate.copy(),
                    scores=scores,
                    saliency_map=metrics.saliency_maps[index].detach().clone(),
                )
                inserted += 1
        return inserted

    def _evaluate(self, population):
        images = torch.stack(
            [candidate.generate_adv_image() for candidate in population]
        )
        metrics = self.params["fitness"].evaluate(
            images, compute_faithfulness=True
        )
        Population.attach_metrics(population, metrics)
        return metrics

    def _parents(self):
        elites = [entry.candidate for entry in self.archive.values()]
        if not elites:
            raise RuntimeError("QD archive is empty")
        return [
            (random.choice(elites), random.choice(elites))
            for _ in range(self.params["pop_size"])
        ]

    def _best_elite(self):
        elites = list(self.archive.values())
        feasible = [entry for entry in elites if entry.scores["preserves_class"]]
        candidates = feasible or elites
        return max(candidates, key=lambda entry: float(entry.scores["quality"]))

    def attack(self):
        progress = tqdm(
            total=self.params["iterations"],
            desc="QD MAP-Elites",
            unit="gen",
            leave=False,
        )
        population = init_population(
            pop_size=self.params["pop_size"],
            x_tensor=self.params["x_tensor"],
            eps=self.params["eps"],
            p_size=self.params["p_size"],
            zero_prob=self.params["zero_probability"],
            all_pixels=self.params["all_pixels"],
            pixel_probs=self.init_pixel_probs,
        )
        metrics = self._evaluate(population)
        inserted = self._insert(population, metrics)
        history = [
            {
                **self._best_elite().scores,
                "iteration": 0,
                "archive_size": len(self.archive),
                "inserted": inserted,
            }
        ]
        progress.update(1)
        progress.set_postfix(
            archive=len(self.archive),
            coverage=f"{self.coverage():.3f}",
            quality=float(history[-1]["quality"]),
        )

        for iteration in range(1, self.params["iterations"]):
            offspring = generate_offspring(
                parents=self._parents(),
                pc=self.params["pc"],
                pm=self.params["pm"],
                all_pixels=self.params["all_pixels"],
                zero_prob=self.params["zero_probability"],
            )
            metrics = self._evaluate(offspring)
            inserted = self._insert(offspring, metrics)
            history.append(
                {
                    **self._best_elite().scores,
                    "iteration": iteration,
                    "archive_size": len(self.archive),
                    "inserted": inserted,
                }
            )
            progress.update(1)
            progress.set_postfix(
                archive=len(self.archive),
                coverage=f"{self.coverage():.3f}",
                inserted=inserted,
                quality=float(history[-1]["quality"]),
            )

        progress.close()
        best = self._best_elite()
        return SearchResult(
            adv_image=best.candidate.generate_adv_image(),
            candidate=best.candidate,
            scores=best.scores,
            history=history,
            elites=[entry.candidate for entry in self.archive.values()],
        )

    def coverage(self):
        return len(self.archive) / (self.grid_shape[0] * self.grid_shape[1])
