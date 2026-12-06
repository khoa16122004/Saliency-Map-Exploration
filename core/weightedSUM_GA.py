from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from operators import build_pixel_sampling_probs, generate_offspring, init_population
from Solutions import Population


@dataclass
class SearchResult:
    adv_image: torch.Tensor
    candidate: object
    scores: dict
    history: list
    elites: list


class Weighted_Sum_GA:
    """Single-objective GA baseline with a class-preservation constraint."""

    def __init__(self, params):
        self.params = params
        self.device = torch.device(
            params.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.lambda_jaccard = float(params.get("lambda_jaccard", 0.5))
        if not 0.0 <= self.lambda_jaccard <= 1.0:
            raise ValueError("lambda_jaccard must be in [0, 1]")
        self.init_pixel_probs = None
        self.verbose = bool(params.get("verbose", False))
        if params.get("operator_strategy", "uniform") == "saliency_guided":
            self.init_pixel_probs = build_pixel_sampling_probs(
                params["fitness"].saliency_true[0],
                params["all_pixels"],
                temperature=params.get("saliency_temperature", 1.0),
            )

    def _objective(self, metrics):
        return (
            self.lambda_jaccard * metrics.jaccard_similarity
            + (1.0 - self.lambda_jaccard) * (1.0 - metrics.confidence)
        )

    def _log_candidates(self, iteration, metrics, objective):
        if not self.verbose:
            return
        for index in range(objective.numel()):
            tqdm.write(
                f"[GA l={self.lambda_jaccard:g} it={iteration} cand={index}] "
                f"loss={float(objective[index]):.4f} "
                f"jac_sim={float(metrics.jaccard_similarity[index]):.4f} "
                f"conf={float(metrics.confidence[index]):.4f} "
                f"faith={float(metrics.faithfulness[index]):.4f} "
                f"keep_class={bool(metrics.preserves_class[index].item())}"
            )

    def _evaluate_population(self, population):
        images = torch.stack(
            [solution.generate_adv_image() for solution in population.population]
        )
        metrics = self.params["fitness"].evaluate(
            images, compute_faithfulness=True
        )
        Population.attach_metrics(population.population, metrics)
        return metrics, self._objective(metrics)

    def _select_best(self, population, metrics, objective):
        feasible = metrics.preserves_class.nonzero(as_tuple=True)[0]
        candidates = feasible if feasible.numel() else torch.arange(
            len(population.population), device=self.device
        )
        best_pool_position = objective[candidates].argmin()
        index = int(candidates[best_pool_position])
        return population.population[index].copy(), {
            "jaccard_loss": metrics.jaccard_loss[index],
            "jaccard_similarity": metrics.jaccard_similarity[index],
            "quality": metrics.quality[index],
            "confidence": metrics.confidence[index],
            "faithfulness": metrics.faithfulness[index],
            "weighted_loss": objective[index],
            "predicted_label": metrics.predicted_labels[index],
            "preserves_class": bool(metrics.preserves_class[index].item()),
            "lambda_jaccard": self.lambda_jaccard,
        }

    def _is_better(self, scores, global_scores):
        if global_scores is None:
            return True
        if scores["preserves_class"] != global_scores["preserves_class"]:
            return scores["preserves_class"]
        return scores["weighted_loss"] < global_scores["weighted_loss"]

    def _tournament_select(self, pool, objective):
        selected = []
        for _ in range(self.params["pop_size"]):
            contenders = torch.randint(
                len(pool), (min(4, len(pool)),), device=self.device
            )
            selected.append(int(contenders[objective[contenders].argmin()]))
        return selected

    def attack(self):
        progress = tqdm(
            total=self.params["iterations"],
            desc=f"GA lambda={self.lambda_jaccard:g}",
            unit="gen",
            leave=False,
        )
        initial = init_population(
            pop_size=self.params["pop_size"],
            x_tensor=self.params["x_tensor"],
            eps=self.params["eps"],
            p_size=self.params["p_size"],
            zero_prob=self.params["zero_probability"],
            all_pixels=self.params["all_pixels"],
            pixel_probs=self.init_pixel_probs,
        )
        population = Population(initial, self.params["fitness"])
        metrics, objective = self._evaluate_population(population)
        self._log_candidates(0, metrics, objective)
        global_best, global_scores = self._select_best(
            population, metrics, objective
        )
        history = [dict(global_scores, iteration=0)]
        progress.update(1)
        progress.set_postfix(
            quality=float(global_scores["quality"]),
            confidence=float(global_scores["confidence"]),
        )

        for iteration in range(1, self.params["iterations"]):
            parent_pairs = [
                (
                    population.population[int(i)],
                    population.population[int(j)],
                )
                for i, j in torch.randint(
                    len(population.population),
                    (self.params["pop_size"], 2),
                    device=self.device,
                )
            ]
            offspring = generate_offspring(
                parents=parent_pairs,
                pc=self.params["pc"],
                pm=self.params["pm"],
                all_pixels=self.params["all_pixels"],
                zero_prob=self.params["zero_probability"],
            )
            offspring_metrics, offspring_objective = self._evaluate_population(
                Population(offspring, self.params["fitness"])
            )
            self._log_candidates(iteration, offspring_metrics, offspring_objective)
            pool = population.population + offspring
            pool_objective = torch.cat((objective, offspring_objective))
            pool_metrics = Population.merge_metrics(metrics, offspring_metrics)
            selected = self._tournament_select(pool, pool_objective)
            population = Population(
                [pool[index] for index in selected], self.params["fitness"]
            )
            metrics = Population.slice_metrics(pool_metrics, selected)
            objective = pool_objective[selected]

            best, scores = self._select_best(population, metrics, objective)
            if self._is_better(scores, global_scores):
                global_best, global_scores = best, scores
            history.append(dict(global_scores, iteration=iteration))
            progress.update(1)
            progress.set_postfix(
                quality=float(global_scores["quality"]),
                confidence=float(global_scores["confidence"]),
                preserves_class=global_scores["preserves_class"],
            )

        progress.close()
        return SearchResult(
            adv_image=global_best.generate_adv_image(),
            candidate=global_best,
            scores=global_scores,
            history=history,
            elites=population.population + [global_best],
        )
