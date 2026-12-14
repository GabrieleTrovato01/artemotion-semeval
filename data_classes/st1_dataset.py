"""Dataset di ST1: le caption con la loro emozione, tokenizzate a batch con padding dinamico."""
import torch
from torch.utils.data import Dataset


class CaptionDataset(Dataset):
    """Una caption per elemento, con l'indice della sua emozione (0..7) se è nota."""

    def __init__(self, captions, labels=None):
        self.captions = [str(c) for c in captions]
        self.labels = None if labels is None else list(labels)

    def __len__(self):
        """Numero di caption."""
        return len(self.captions)

    def __getitem__(self, i):
        """Restituisce (caption, label); label è -1 per le caption senza emozione (file di test)."""
        return self.captions[i], (-1 if self.labels is None else self.labels[i])


def make_collate(tokenizer, max_length):
    """Crea la funzione che trasforma una lista di (caption, label) in tensori per il modello.

    Il padding arriva solo alla caption più lunga del batch, non a max_length: con caption
    di 20-30 token il training è molto più veloce.
    """
    def collate(batch):
        captions, labels = zip(*batch)
        tokens = tokenizer(list(captions), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return tokens["input_ids"], tokens["attention_mask"], torch.tensor(labels)
    return collate
