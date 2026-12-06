from dataclasses import dataclass

import torch


@dataclass
class EvaluationBatch:
    saliency_maps: torch.Tensor
    logits: torch.Tensor
    jaccard_loss: torch.Tensor
    confidence: torch.Tensor
    faithfulness: torch.Tensor
    map_entropy: torch.Tensor
    predicted_labels: torch.Tensor
    preserves_class: torch.Tensor

    @property
    def jaccard_similarity(self):
        return 1.0 - self.jaccard_loss

    @property
    def quality(self):
        return self.jaccard_loss


class QualityDiversityFitness:
    """Metrics for searching saliency-map perturbations while keeping the label."""

    def __init__(
        self,
        model,
        x_tensor,
        normalize,
        y_true,
        explain_method,
        faithfulness_fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
        evaluation_batch_size=8,
        eps=1e-12,
    ):
        fractions = tuple(float(value) for value in faithfulness_fractions)
        if not fractions or not all(0.0 < value <= 1.0 for value in fractions):
            raise ValueError("faithfulness_fractions values must be in (0, 1]")
        if x_tensor.size(0) != 1:
            raise ValueError("QualityDiversityFitness expects one clean image")

        self.model = model
        self.y_true = y_true
        self.normalize = normalize
        self.explain_method = explain_method
        self.faithfulness_fractions = fractions
        self.evaluation_batch_size = int(evaluation_batch_size)
        if self.evaluation_batch_size < 1:
            raise ValueError("evaluation_batch_size must be positive")
        self.eps = eps
        self.saliency_true, clean_logits = self.explain_method(
            self.model, x_tensor, self.normalize, self.y_true
        )
        self.clean_logits = clean_logits.detach()
        self.clean_confidence = self._target_probabilities(clean_logits)
        flat_order = torch.argsort(
            self.saliency_true.flatten(), descending=True, dim=0
        )
        self.faithfulness_pixels = [
            flat_order[: max(1, int(flat_order.numel() * fraction))]
            for fraction in self.faithfulness_fractions
        ]

    def _expanded_target(self, batch_size, device):
        target = self.y_true.to(device=device, dtype=torch.long).flatten()
        return target.expand(batch_size) if target.numel() == 1 else target

    def _target_probabilities(self, logits):
        target = self._expanded_target(logits.size(0), logits.device)
        return torch.softmax(logits, dim=1).gather(
            1, target.unsqueeze(1)
        ).squeeze(1)

    def cal_jaccard_similarity(self, saliency_maps, saliency_true=None):
        candidates = saliency_maps.flatten(start_dim=1)
        reference = self.saliency_true if saliency_true is None else saliency_true
        reference = reference.flatten(start_dim=1)
        if reference.size(0) == 1 and candidates.size(0) > 1:
            reference = reference.expand(candidates.size(0), -1)
        candidates = candidates.clamp_min(0.0)
        reference = reference.clamp_min(0.0)
        intersection = torch.minimum(candidates, reference).sum(dim=1)
        union = torch.maximum(candidates, reference).sum(dim=1)
        return intersection / (union + self.eps)

    def _masked_images(self, images):
        masked_images = []
        for pixels in self.faithfulness_pixels:
            masked = images.clone()
            flat = masked.flatten(start_dim=2)
            flat[:, :, pixels] = 0.0
            masked_images.append(masked)
        return torch.stack(masked_images, dim=1)

    def calculate_faithfulness(self, images, confidence=None):
        if confidence is None:
            with torch.no_grad():
                logits = self.model(self.normalize(images))
            confidence = self._target_probabilities(logits)
        with torch.no_grad():
            masked = self._masked_images(images)
            batch_size, mask_count = masked.shape[:2]
            masked_flat = masked.flatten(start_dim=0, end_dim=1)
            masked_confidences = []
            for start in range(0, masked_flat.size(0), self.evaluation_batch_size):
                masked_logits = self.model(
                    self.normalize(
                        masked_flat[start : start + self.evaluation_batch_size]
                    )
                )
                masked_confidences.append(
                    self._target_probabilities(masked_logits)
                )
        masked_confidence = torch.cat(masked_confidences)
        drops = confidence.unsqueeze(1) - masked_confidence.view(
            batch_size, mask_count
        )
        return drops.mean(dim=1).clamp(0.0, 1.0)

    def cal_map_entropy(self, saliency_maps):
        # Normalized Shannon entropy of the saliency distribution in [0, 1]:
        # low = mass concentrated in few pixels, high = diffuse map.
        flat = saliency_maps.flatten(start_dim=1).clamp_min(0.0)
        probabilities = flat / (flat.sum(dim=1, keepdim=True) + self.eps)
        entropy = -(probabilities * (probabilities + self.eps).log()).sum(dim=1)
        max_entropy = torch.log(
            torch.tensor(float(flat.size(1)), device=flat.device)
        )
        return (entropy / max_entropy).clamp(0.0, 1.0)

    def _evaluate_batch(self, images, compute_faithfulness):
        saliency_maps, logits = self.explain_method(
            self.model, images, self.normalize, self.y_true
        )
        confidence = self._target_probabilities(logits)
        faithfulness = (
            self.calculate_faithfulness(images, confidence)
            if compute_faithfulness
            else torch.zeros_like(confidence)
        )
        predicted_labels = logits.argmax(dim=1)
        target = self._expanded_target(logits.size(0), logits.device)
        jaccard_similarity = self.cal_jaccard_similarity(saliency_maps)
        return EvaluationBatch(
            saliency_maps=saliency_maps.detach(),
            logits=logits.detach(),
            jaccard_loss=(1.0 - jaccard_similarity).detach(),
            confidence=confidence.detach(),
            faithfulness=faithfulness.detach(),
            map_entropy=self.cal_map_entropy(saliency_maps).detach(),
            predicted_labels=predicted_labels.detach(),
            preserves_class=(predicted_labels == target).detach(),
        )

    def evaluate(self, images, compute_faithfulness=True):
        if images.size(0) <= self.evaluation_batch_size:
            return self._evaluate_batch(images, compute_faithfulness)
        batches = [
            self._evaluate_batch(
                images[start : start + self.evaluation_batch_size],
                compute_faithfulness,
            )
            for start in range(0, images.size(0), self.evaluation_batch_size)
        ]
        return EvaluationBatch(
            **{
                field: torch.cat([getattr(batch, field) for batch in batches])
                for field in EvaluationBatch.__dataclass_fields__
            }
        )

class MarginSalinecy_Fitness:
    def __init__(self, model, x_tensor, normalize, y_true, explain_method):
        self.model = model
        self.y_true = y_true
        self.normalize = normalize
        self.explain_method = explain_method
        # print(x_tensor.shape)
        self.saliency_true, _ = self.explain_method(self.model, x_tensor, self.normalize,  self.y_true)
        # print("Saliency map shape: ", self.saliency_true.shape)
        # print("Diff clean: ", self.cal_saliency_loss(self.saliency_true, self.saliency_true))
        # raise
        
    def benchmark(self, xadv_tensors):
        saliency_maps, logits = self.explain_method(self.model, xadv_tensors, self.normalize, self.y_true)
        margin_loss = self.cal_marginloss(logits, self.y_true)
        saliency_loss = self.cal_saliency_loss(saliency_maps, self.saliency_true)
        return margin_loss, saliency_loss, logits
    
        
    def cal_marginloss(self, logits, y_true):
        if y_true.numel() == 1:
            y_true = y_true.expand(logits.size(0))
        true_logits = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        tmp = logits.clone()
        tmp.scatter_(1, y_true.unsqueeze(1), float("-inf"))
        max_other_logits = tmp.max(dim=1).values
        margin = true_logits - max_other_logits

        return margin
    
    
    def cal_saliency_loss(self, saliency_maps, saliency_true, eps=1e-12):
        saliency_maps = saliency_maps.flatten(start_dim=1)
        saliency_true = saliency_true.flatten(start_dim=1)
        if saliency_true.size(0) == 1 and saliency_maps.size(0) > 1:
            saliency_true = saliency_true.expand(saliency_maps.size(0), -1)
        inter = torch.minimum(saliency_maps, saliency_true).sum(dim=1)
        union = torch.maximum(saliency_maps, saliency_true).sum(dim=1)
        soft_iou = inter / (union + eps)
        return soft_iou

# likelihood
class NegativeCrossEntropySaliency_Fitness(MarginSalinecy_Fitness):
    def benchmark(self, xadv_tensors):
        saliency_maps, logits = self.explain_method(self.model, xadv_tensors, self.normalize, self.y_true)
        negative_ce_loss = self.cal_cross_entropy(logits, self.y_true)
        saliency_loss = self.cal_saliency_loss(saliency_maps, self.saliency_true)
        return negative_ce_loss, saliency_loss, logits

    def cal_cross_entropy(self, logits, y_true):
        if y_true.numel() == 1:
            y_true = y_true.expand(logits.size(0))
        log_probs = torch.nn.functional.log_softmax(logits, dim=1)
        negative_ce_loss = log_probs.gather(1, y_true.unsqueeze(1)).squeeze(1) + 1e-12
        return negative_ce_loss
    
    

# Increase Confidence, Decrease Saliency
class ReverseMarginSalinecy_Fitness(MarginSalinecy_Fitness):
    def __init__(self, model, x_tensor, normalize, y_true, explain_method):
        super().__init__(model, x_tensor, normalize, y_true, explain_method)
        
    def benchmark(self, xadv_tensors):
        saliency_maps, logits = self.explain_method(self.model, xadv_tensors, self.normalize, self.y_true)
        margin_loss = -self.cal_marginloss(logits, self.y_true)  # Reverse the margin loss
        saliency_loss = self.cal_saliency_loss(saliency_maps, self.saliency_true)
        return margin_loss, saliency_loss, logits
    
class ReverseNegativeCrossEntropySaliency_Fitness(NegativeCrossEntropySaliency_Fitness):
    def __init__(self, model, x_tensor, normalize, y_true, explain_method):
        super().__init__(model, x_tensor, normalize, y_true, explain_method)
        
    def benchmark(self, xadv_tensors):
        saliency_maps, logits = self.explain_method(self.model, xadv_tensors, self.normalize, self.y_true)
        negative_ce_loss = -self.cal_cross_entropy(logits, self.y_true)  # Reverse the negative cross-entropy loss
        saliency_loss = self.cal_saliency_loss(saliency_maps, self.saliency_true)
        return negative_ce_loss, saliency_loss, logits
    
    
# MSE function
class MarginLosssMSESaliency_Fitness(MarginSalinecy_Fitness):
    def __init__(self, model, x_tensor, normalize, y_true, explain_method):
        super().__init__(model, x_tensor, normalize, y_true, explain_method)

        with torch.no_grad():
            logits = self.model(self.normalize(x_tensor))
            self.true_logits = logits.clone().detach()
            
    def benchmark(self, xadv_tensors):
        saliency_map, logits = self.explain_method(self.model, xadv_tensors, self.normalize, self.y_true)
        mse_logit_loss = self.cal_mse_logit_loss(logits, self.true_logits)
        saliency_loss = self.cal_mse_saliency_loss(saliency_map, self.saliency_true)
        return mse_logit_loss, saliency_loss, logits
    
    def cal_mse_logit_loss(self, logits, true_logits):
        if true_logits.size(0) == 1 and logits.size(0) > 1:
            true_logits = true_logits.expand(logits.size(0), -1)
        # Compare full-logit vectors between adv and clean samples.
        mse_logit_loss = torch.mean((logits - true_logits) ** 2, dim=1)
        return mse_logit_loss

    def cal_mse_saliency_loss(self, saliency_maps, saliency_true):
        saliency_maps = saliency_maps.flatten(start_dim=1)
        saliency_true = saliency_true.flatten(start_dim=1)
        if saliency_true.size(0) == 1 and saliency_maps.size(0) > 1:
            saliency_true = saliency_true.expand(saliency_maps.size(0), -1)
        mse_saliency_loss = -torch.mean((saliency_maps - saliency_true) ** 2, dim=1)
        return mse_saliency_loss


            
            