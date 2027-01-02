"""Modello end-to-end di ST1: encoder di testo e/o di immagine, congelabili, + testa MLP."""
import torch
import torch.nn as nn
from transformers import AutoModel


class ST1MultimodalModel(nn.Module):
    """
    caption -> encoder di testo    -> embedding della caption (mean pooling o [CLS]) --+
    quadro  -> encoder di immagine -> embedding del quadro (pooler_output) ------------+--> concat -> testa MLP -> 8 logit
    lingua  -> embedding della lingua (opzionale, aggiunta nostra) --------------------+

    Testa MLP: num_hidden_layers blocchi Linear(d, d) -> ReLU -> Dropout,
    con d = dimensione della concatenazione, poi Linear(d, 8).
    Con text_encoder=None è un modello solo immagine, con vision_encoder=None solo testo.
    Ogni encoder si congela con freeze_text / freeze_vision.
    """

    def __init__(self, n_classes, text_encoder=None, vision_encoder=None, n_languages=None, num_hidden_layers=2,
                 dropout=0.1, language_dim=32, text_pooling="mean", freeze_text=False, freeze_vision=False,
                 gradient_checkpointing=False):
        super().__init__()
        assert text_encoder or vision_encoder, "serve almeno un encoder"
        in_dim = 0

        self.text_model = None
        if text_encoder:
            # use_kernels=False: come in TextClassifier, niente download di kernel dall'Hub a ogni train()/eval()
            self.text_model = AutoModel.from_pretrained(text_encoder, use_kernels=False)
            if gradient_checkpointing:  # meno memoria sulla GPU (le attivazioni si ricalcolano nel backward), più lento
                self.text_model.gradient_checkpointing_enable()
            in_dim += self.text_model.config.hidden_size
        self.text_pooling = text_pooling

        self.vision_model = None
        if vision_encoder:
            full = AutoModel.from_pretrained(vision_encoder)
            if gradient_checkpointing:  # va attivato sul modello completo: la sola parte visiva non ha il metodo
                full.gradient_checkpointing_enable()
            # CLIP e SigLIP contengono anche un encoder di testo: si tiene solo la parte visiva
            self.vision_model = getattr(full, "vision_model", full)
            in_dim += self.vision_model.config.hidden_size

        self.language_embedding = None
        if n_languages is not None:
            # la lingua conta: Kyrgyz ha il 40% di disgust, altre lingue quasi nessuno
            self.language_embedding = nn.Embedding(n_languages, language_dim)
            in_dim += language_dim

        self.classifier = nn.Sequential()
        for i in range(num_hidden_layers):
            self.classifier.add_module(f"hidden_{i}", nn.Linear(in_dim, in_dim))
            self.classifier.add_module(f"relu_{i}", nn.ReLU())
            self.classifier.add_module(f"dropout_{i}", nn.Dropout(dropout))
        self.classifier.add_module("output", nn.Linear(in_dim, n_classes))

        self.freeze_text = freeze_text and self.text_model is not None
        self.freeze_vision = freeze_vision and self.vision_model is not None
        if self.freeze_text:
            self.text_model.requires_grad_(False)
        if self.freeze_vision:
            self.vision_model.requires_grad_(False)

    def train(self, mode=True):
        """Come nn.Module.train, ma un encoder congelato resta in eval: il suo dropout resta spento."""
        super().train(mode)
        if self.freeze_text:
            self.text_model.eval()
        if self.freeze_vision:
            self.vision_model.eval()
        return self

    def encode_text(self, input_ids, attention_mask):
        """Embedding (batch, text_dim) di ogni caption: media dei soli token veri, oppure il token [CLS]."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_text):
            hidden = self.text_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.text_pooling == "cls":
            return hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1)

    def encode_image(self, pixel_values):
        """Embedding (batch, vision_dim) di ogni quadro: pooler_output ([CLS] normalizzato per CLIP, attention pooling per SigLIP)."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_vision):
            return self.vision_model(pixel_values=pixel_values).pooler_output

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, language=None):
        """Restituisce i logit (batch, 8) delle emozioni per ogni (caption, quadro, lingua)."""
        parts = []
        if self.text_model is not None:
            parts.append(self.encode_text(input_ids, attention_mask))
        if self.vision_model is not None:
            parts.append(self.encode_image(pixel_values))
        if self.language_embedding is not None:
            parts.append(self.language_embedding(language))
        return self.classifier(torch.cat(parts, dim=-1))
