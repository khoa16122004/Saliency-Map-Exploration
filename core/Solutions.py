from typing import Any
import numpy as np
import torch




class Population:
    def __init__(self, solutions: list, fitness_function: Any):
        self.population = solutions
        self.fronts = None
        self.fitness = fitness_function

    def evaluate(self):
        imgs_adv = torch.stack(
            [pi.generate_adv_image() for pi in self.population],
            dim=0
        )
        # print("imgs_adv shape: ", imgs_adv.shape)
        margin_losses, saliency_losses, logits =  self.fitness.benchmark(imgs_adv)
        for idx, pi in enumerate(self.population):
            pi.margin_loss = margin_losses[idx]
            pi.saliency_loss = saliency_losses[idx]
            pi.l0 = pi.l0_distance(imgs_adv[idx])
            pi.pred_label = logits[idx].argmax().item()
            y_true_item = self.fitness.y_true[0].item() if self.fitness.y_true.numel() == 1 else self.fitness.y_true[idx].item()
            pi.is_adversarial = pi.pred_label != y_true_item
            
        return margin_losses, saliency_losses, logits

    @staticmethod
    def attach_metrics(solutions, metrics):
        for index, solution in enumerate(solutions):
            solution.jaccard_loss = metrics.jaccard_loss[index]
            solution.quality = metrics.quality[index]
            solution.confidence = metrics.confidence[index]
            solution.salient_overlap = metrics.salient_overlap[index]
            solution.dispersion = metrics.dispersion[index]
            solution.saliency_map = metrics.saliency_maps[index].detach().clone()
            solution.pred_label = int(metrics.predicted_labels[index].item())
            solution.is_adversarial = not bool(metrics.preserves_class[index].item())

    @staticmethod
    def merge_metrics(first, second):
        merged = {}
        for name in first.__dataclass_fields__:
            merged[name] = torch.cat((getattr(first, name), getattr(second, name)))
        return type(first)(**merged)

    @staticmethod
    def slice_metrics(metrics, indices):
        values = {}
        for name in metrics.__dataclass_fields__:
            values[name] = getattr(metrics, name)[indices]
        return type(metrics)(**values)
        

            




class Solution:
    def __init__(self, pixels, values, x, p_size):
        self.pixels = pixels  # list of Integers
        self.values = values 
        self.x = x  # (w x w x 3)
        self.fitnesses = []
        self.is_adversarial = None
        # x is expected to be (1, 3, H, W); use W for linear pixel indexing.
        self.w = x.shape[-1]
        self.delta = len(self.pixels)
        self.domination_count = None
        self.dominated_solutions = None
        self.rank = None
        self.crowding_distance = None

        self.loss = None
        self.pred_label = -1
        self.p_size = p_size

    def copy(self):
        # Lightweight copy: clone only the genome. The clean image tensor is
        # never written in place (generate_adv_image clones it), so sharing
        # it avoids deep-copying a full image per offspring.
        clone = Solution.__new__(Solution)
        clone.__dict__ = dict(self.__dict__)
        clone.pixels = self.pixels.clone()
        clone.values = self.values.clone()
        return clone

    def euc_distance(self, img):
        return np.sum((img - self.x.copy()) ** 2)

    def l0_distance(self, img):
        base = self.x.squeeze(0)
        # Count pixels where at least one channel changed.
        return (img != base).any(dim=0).sum()

    def generate_adv_image(self):
        x_adv = self.x.clone().squeeze(0) # 3 x w x h
        x_adv_ = x_adv.permute(1, 2, 0) # w x h x 3
        # self.value: 50 x 3
        rows = self.pixels // self.w
        cols = self.pixels % self.w

        # x_adv_[rows, cols] += self.values * self.p_size
        x_adv_[rows, cols] -= self.values * self.p_size
        x_adv_ = x_adv_.clamp_(0.0, 1.0)
        x_adv = x_adv_.permute(2, 0, 1) # 3 x w x h

        return x_adv

    
