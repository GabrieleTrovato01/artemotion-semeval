"""Testa di ST2: predice la quota positiva di una lingua nascosta (target) di un quadro, dalle lingue rivelate dello stesso quadro."""
import torch
import torch.nn as nn


class ST2Head(nn.Module):
    """
    logit(q) = prior_t + b_t + c_t · media_s(r_s) + media_s(A[t, s] · r_s)

    - prior_t: logit della quota positiva media della lingua target nel train (fisso, non si allena)
    - r_s:     "sorpresa" di ogni lingua rivelata s: logit della sua quota (lisciata) meno il logit del
               suo prior. Positiva se quella cultura ha trovato questo quadro più positivo del solito
    - b_t:     correzione del prior del target
    - c_t:     quanto la sorpresa media delle lingue rivelate si trasferisce al target
    - A[t,s]:  correzione per ogni coppia di lingue: quanto la sorpresa di s conta in più (o in meno)
               per t, cioè quanto le due culture giudicano i quadri allo stesso modo
    - w_t · x: (solo se image_dim > 0) termine dell'immagine come in ST3: un vettore di pesi per lingua
               target sulle feature congelate del quadro

    All'inizio b, c, A e w sono 0: la testa parte dal prior del target, e il training impara quanto le
    lingue rivelate di quel quadro (e, se c'è, la sua immagine) lo spostano.
    """
    def __init__(self, n_languages, image_dim=0):
        super().__init__()
        self.image_weight = None
        if image_dim:
            self.image_weight = nn.Parameter(torch.zeros(n_languages, image_dim))  # w_t
        self.bias = nn.Parameter(torch.zeros(n_languages))                     # b_t
        self.mean_weight = nn.Parameter(torch.zeros(n_languages))              # c_t
        self.pair_weight = nn.Parameter(torch.zeros(n_languages, n_languages))  # A[t, s]

    def forward(self, prior_target, surprises, revealed, target, image=None, image_features=None):
        """Logit della quota positiva del target.

        prior_target: (batch,) logit del prior della lingua target
        surprises:    (batch, lingue) sorpresa di ogni lingua, 0 dove la lingua non è rivelata
        revealed:     (batch, lingue) 1 se la lingua è rivelata per quel quadro, altrimenti 0
        target:       (batch,) indice della lingua target
        image:        (batch,) riga del quadro in image_features (solo con l'immagine)
        image_features: (n_quadri, d) feature congelate di tutti i quadri
        """
        count = revealed.sum(1).clamp(min=1)
        mean_surprise = (surprises * revealed).sum(1) / count
        pair_surprise = (self.pair_weight[target] * surprises * revealed).sum(1) / count
        logit = prior_target + self.bias[target] + self.mean_weight[target] * mean_surprise + pair_surprise
        if self.image_weight is not None:
            # (n_quadri, lingue): ogni quadro per ogni lingua, poi si prende la coppia (quadro, target) dell'esempio;
            # così non si copia il vettore dell'immagine per ognuno dei ~100.000 esempi
            logit = logit + (image_features @ self.image_weight.T)[image, target]
        return logit
