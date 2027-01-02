"""Testa di ST3: predice la quota di annotatori positivi di una coppia (quadro, lingua) dalle sole feature dell'immagine."""
import torch.nn as nn

class ST3Head(nn.Module):
    """
    Modello per la predizione della quota di annotatori positivi di una coppia (quadro, lingua).
    logit = w_lingua · feature_immagine + b_lingua
    Il bias è la tendenza della lingua a essere positiva

    Con hidden > 0 la testa diventa un MLP: feature_immagine passa prima per Linear(dim, hidden) -> ReLU
    -> Dropout, condiviso da tutte le lingue, e w_lingua si applica al vettore nascosto. Con hidden = 0 è lineare.
    """
    def __init__(self, n_languages, dim, hidden=0, dropout=0.1):
        super().__init__()
        self.mlp = None
        if hidden:
            self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout))
            dim = hidden
        self.weights = nn.Embedding(n_languages, dim)  # un vettore di pesi per lingua
        self.bias = nn.Embedding(n_languages, 1)       # un bias per lingua
        nn.init.zeros_(self.weights.weight)            # all'inizio l'immagine non conta: resta solo il bias

    def forward(self, image_features, language):
        """Restituisce il logit della quota positiva predetta(p_positive) per ogni coppia (quadro, lingua)."""
        if self.mlp is not None:
            image_features = self.mlp(image_features)
        return (self.weights(language) * image_features).sum(-1) + self.bias(language).squeeze(-1)