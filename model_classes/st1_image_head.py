"""Testa immagine di ST1: predice le 8 emozioni dalle sole feature (congelate) del quadro, eventualmente per lingua."""
import torch
import torch.nn as nn


class ImageHead(nn.Module):
    """
    Condivisa:   logit = W · x + b                               (stessi pesi per tutte le lingue)
    Per lingua:  logit = W · x + b  +  W_lingua · x + b_lingua    (W_lingua: quanto quella lingua si discosta)

    La parte per lingua parte da zero e il weight decay la tiene vicina a zero: una lingua con
    pochi dati (Emakhuwa, 1.734 caption) resta vicina alla testa condivisa, una con tanti dati
    e un profilo diverso (Kyrgyz, 40% disgust) se ne allontana. Nel modello multimodale questi
    logit si sommano a quelli del testo (late fusion).

    Con hidden > 0 la testa diventa un MLP: x passa prima per Linear(dim, hidden) -> ReLU -> Dropout,
    e le formule sopra si applicano al vettore nascosto h invece che a x. Con hidden = 0 è lineare.
    """
    def __init__(self, dim, n_classes, n_languages=None, hidden=0, dropout=0.1):
        super().__init__()
        self.mlp = None
        if hidden:
            self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout))
            dim = hidden
        self.shared = nn.Linear(dim, n_classes)
        nn.init.zeros_(self.shared.weight)  # all'inizio l'immagine non conta: resta solo il bias
        self.per_language = n_languages is not None
        if self.per_language:
            self.language_weight = nn.Parameter(torch.ones(n_languages, n_classes, dim))
            self.language_bias = nn.Parameter(torch.zeros(n_languages, n_classes))

    def forward(self, image_features, language=None):
        """Restituisce i logit (batch, 8) per ogni (immagine, lingua); language serve solo nella versione per lingua."""
        if self.mlp is not None:
            image_features = self.mlp(image_features)
        logits = self.shared(image_features)
        if self.per_language:
            # una lingua alla volta: le righe di quella lingua passano per i suoi pesi
            offset = torch.zeros_like(logits)
            for lang in language.unique():
                rows = language == lang
                offset[rows] = image_features[rows] @ self.language_weight[lang].T + self.language_bias[lang]
            logits = logits + offset
        return logits
