"""Testa immagine di ST1: predice le 8 emozioni dalle sole feature (congelate) del quadro."""
import torch.nn as nn


class ImageHead(nn.Module):
    """
    logit_emozioni = W · feature_immagine + b   (regressione logistica multiclasse)
    Nel modello multimodale questi logit si sommano a quelli del testo (late fusion).
    """
    def __init__(self, dim, n_classes):
        super().__init__()
        self.linear = nn.Linear(dim, n_classes)
        nn.init.zeros_(self.linear.weight)  # all'inizio l'immagine non conta: resta solo il bias

    def forward(self, image_features):
        """Restituisce i logit (batch, 8) delle emozioni per ogni immagine."""
        return self.linear(image_features)
