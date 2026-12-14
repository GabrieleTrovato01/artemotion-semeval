"""Classificatore di testo di ST1: encoder pre-addestrato (mmBERT o XLM-R) con sopra un layer lineare a 8 classi."""
import torch.nn as nn
from transformers import AutoModel


class TextClassifier(nn.Module):
    """
    caption -> encoder -> media dei vettori dei token -> dropout -> Linear(hidden, 8) -> logit delle 8 emozioni
    Durante il fine-tuning si allenano sia l'encoder sia il layer lineare.
    """
    def __init__(self, model_id, n_classes, dropout=0.1):
        super().__init__()
        # use_kernels=False: transformers non scarica kernel ottimizzati dall'Hub a ogni
        # train()/eval(); senza internet quel download fa crashare il training
        self.encoder = AutoModel.from_pretrained(model_id, use_kernels=False)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        """Restituisce i logit (batch, 8) delle emozioni per ogni caption."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # mean pooling: media dei vettori dei soli token veri, il padding non conta
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return self.classifier(self.dropout(pooled))