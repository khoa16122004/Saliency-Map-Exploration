import random
from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from operators import generate_offspring, init_population
from Solutions import Population
from weightedSUM_GA import SearchResult

# The salient-overlap descriptor concentrates near its random baseline
# (~0.10), so the grid axis spans [0, OVERLAP_DESCRIPTOR_MAX] instead of
# [0, 1]; larger values saturate into the last cell.
OVERLAP_DESCRIPTOR_MAX = 0.2


@dataclass
class GridElite:
    cell: tuple
    candidate: object
    scores: dict
    saliency_map: torch.Tensor


class QualityDiversity:
    """Two-descriptor MAP-Elites archive maximizing candidate quality."""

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
        self.verbose = bool(params.get("verbose", False))

    def _log_candidates(self, iteration, metrics, population):
        if not self.verbose:
            return
        for index in range(len(population)):
            cell = self._cell(
                metrics.salient_overlap[index], metrics.confidence[index]
            )
            tqdm.write(
                f"[QD it={iteration} cand={index}] "
                f"quality={float(metrics.quality[index]):.4f} "
                f"jac_sim={float(metrics.jaccard_similarity[index]):.4f} "
                f"conf={float(metrics.confidence[index]):.4f} "
                f"overlap={float(metrics.salient_overlap[index]):.4f} "
                f"disp={float(metrics.dispersion[index]):.4f} "
                f"cell={cell} "
                f"keep_class={bool(metrics.preserves_class[index].item())}"
            )

    def _cell(self, salient_overlap, confidence):
        descriptors = (
            (salient_overlap / OVERLAP_DESCRIPTOR_MAX).clamp(0.0, 1.0),
            confidence.clamp(0.0, 1.0),
        )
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
            "salient_overlap": metrics.salient_overlap[index],
            "dispersion": metrics.dispersion[index],
            "weighted_loss": metrics.jaccard_loss[index],
            "predicted_label": metrics.predicted_labels[index],
            "preserves_class": bool(metrics.preserves_class[index].item()),
        }

    def _insert(self, population, metrics):
        inserted = 0
        for index, candidate in enumerate(population):
            scores = self._scores(metrics, index)
            cell = self._cell(scores["salient_overlap"], scores["confidence"])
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
        metrics = self.params["fitness"].evaluate_solutions(population)
        Population.attach_metrics(population, metrics)
        return metrics

    def _parent_weights(self, entries):
        qualities = [float(entry.scores["quality"]) for entry in entries]
        min_quality = min(qualities)
        max_quality = max(qualities)
        quality_range = max_quality - min_quality
        weights = []
        for entry in entries:
            row, column = entry.cell
            empty_neighbors = 0
            for d_row in (-1, 0, 1):
                for d_column in (-1, 0, 1):
                    if d_row == 0 and d_column == 0:
                        continue
                    neighbor = (row + d_row, column + d_column)
                    if not (
                        0 <= neighbor[0] < self.grid_shape[0]
                        and 0 <= neighbor[1] < self.grid_shape[1]
                    ):
                        continue
                    if neighbor not in self.archive:
                        empty_neighbors += 1
            if quality_range > 1e-12:
                normalized_quality = (
                    float(entry.scores["quality"]) - min_quality
                ) / quality_range
            else:
                normalized_quality = 0.0
            quality_weight = 0.05 + 0.95 * normalized_quality * normalized_quality
            exploration_weight = 1.0 + 0.25 * empty_neighbors / 8.0
            weights.append(quality_weight * exploration_weight)
        return weights

    def _random_solutions(self, count):
        if count <= 0:
            return []
        return init_population(
            pop_size=count,
            x_tensor=self.params["x_tensor"],
            eps=self.params["eps"],
            p_size=self.params["p_size"],
            zero_prob=self.params["zero_probability"],
            all_pixels=self.params["all_pixels"],
            pixel_probs=self.init_pixel_probs,
        )

    def _parents(self):
        entries = list(self.archive.values())
        if not entries:
            raise RuntimeError("QD archive is empty")
        pop_size = self.params["pop_size"]
        weights = self._parent_weights(entries)
        elites = [entry.candidate for entry in entries]

        # When the archive is still sparse, top up the mating pool with fresh
        # random solutions instead of recombining the same few elites.
        random_pool = self._random_solutions(pop_size - len(elites))

        pairs = []
        for _ in range(pop_size):
            first = random.choices(elites, weights=weights, k=1)[0]
            if random_pool and (len(elites) < 2 or random.random() < 0.5):
                second = random.choice(random_pool)
            else:
                second = random.choices(elites, weights=weights, k=1)[0]
            pairs.append((first, second))
        return pairs

    def _best_elite(self):
        return max(
            self.archive.values(),
            key=lambda entry: float(entry.scores["quality"]),
        )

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
        self._log_candidates(0, metrics, population)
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
            self._log_candidates(iteration, metrics, offspring)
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
