"""Testa di ST3: predice la quota di annotatori positivi di una coppia (quadro, lingua) dalle sole feature dell'immagine."""
import torch.nn as nn

class ST3Head(nn.Module):
    """
    Modello per la predizione della quota di annotatori positivi di una coppia (quadro, lingua).
    logit = w_lingua · feature_immagine + b_lingua
    Il bias è la tendenza della lingua a essere positiva
    """
    def __init__(self, n_languages, dim):
        super().__init__()
        self.weights = nn.Embedding(n_languages, dim)  # un vettore di pesi per lingua
        self.bias = nn.Embedding(n_languages, 1)       # un bias per lingua
        nn.init.zeros_(self.weights.weight)            # all'inizio l'immagine non conta: resta solo il bias

    def forward(self, image_features, language):
        """Restituisce il logit della quota positiva predetta(p_positive) per ogni coppia (quadro, lingua)."""
        return (self.weights(language) * image_features).sum(-1) + self.bias(language).squeeze(-1)