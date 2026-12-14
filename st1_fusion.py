"""ST1, run multimodale: testa immagine sulle feature congelate + late fusion con il modello di testo già allenato.

Punteggio multimodale = log_softmax(logit_testo) + alpha * log_softmax(logit_immagine)
Weight decay della testa immagine e alpha si scelgono sul macro-F1 del val.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoTokenizer

from data_classes.artemotion import EMOTIONS, load_annotations
from model_classes.st1_image_head import ImageHead
from model_classes.text_classifier import TextClassifier
from st1_train_text import checkpoint_path, class_weights, predict_logits
from utils import append_results, load_image_features, set_seed, st1_macro_f1


def emotion_counts(captions, image_index, n_images, n_classes):
    """Matrice (n_immagini, 8): quante caption del training danno ogni emozione a ogni quadro."""
    counts = torch.zeros(n_images, n_classes)
    image = torch.tensor(captions["image_name"].map(image_index).values)
    label = torch.tensor(captions["label"].values)
    counts.index_put_((image, label), torch.ones(len(captions)), accumulate=True)
    return counts


def train_image_head(features, counts, weights, weight_decay, lr, epochs, device):
    """Allena una ImageHead su tutti i quadri insieme (full batch) e la restituisce.

    La loss è la cross-entropy pesata di tutte le caption del training: ogni quadro conta tante
    volte quante sono le sue caption con quell'emozione, invece di ripetere la stessa immagine
    migliaia di volte.
    """
    head = ImageHead(features.shape[1], counts.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    x, target = features.to(device), counts.to(device) * weights.to(device)  # target pesato per classe
    for _ in range(epochs):
        log_probs = F.log_softmax(head(x), dim=1)
        loss = -(target * log_probs).sum() / target.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return head


def fuse(text_logits, image_logits, alpha):
    """Late fusion: somma delle log-probabilità di testo e immagine, con l'immagine pesata da alpha."""
    return F.log_softmax(text_logits, dim=1) + alpha * F.log_softmax(image_logits, dim=1)


def load_text_model(model_id, device):
    """Carica tokenizer e modello di testo dal checkpoint salvato da st1_train_text.py."""
    checkpoint = torch.load(checkpoint_path(model_id), map_location="cpu")
    model = TextClassifier(model_id, len(EMOTIONS))
    model.load_state_dict(checkpoint["state_dict"])
    return AutoTokenizer.from_pretrained(model_id), model.to(device)


def main():
    """Prova ogni coppia (weight decay, alpha) sul val e salva la testa immagine migliore con il suo alpha."""
    cfg = yaml.safe_load(open("config/config.yaml"))
    st1 = cfg["st1"]
    set_seed(cfg["training"]["seed"])
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"

    df = load_annotations(cfg["data"]["root"])
    train = df[df["split"].isin(cfg["data"]["train_splits"])]
    val = df[df["split"] == "val"].reset_index(drop=True)
    features, image_index = load_image_features(cfg["data"]["features_dir"], st1["image_encoders"])

    # logit del testo sul val: si calcolano una volta sola, il modello di testo non cambia più
    tokenizer, text_model = load_text_model(st1["text_encoder"], device)
    val_text = predict_logits(text_model, tokenizer, val["caption"], st1["max_length"], 2 * st1["batch_size"], device)
    val["pred"] = val_text.argmax(1).numpy()
    text_f1 = st1_macro_f1(val)
    print(f"solo testo: macro-F1 val {text_f1:.4f}")

    counts = emotion_counts(train, image_index, len(image_index), len(EMOTIONS))
    weights = class_weights(train["label"].values, len(EMOTIONS))
    val_image = torch.tensor(val["image_name"].map(image_index).values)
    best = None
    for weight_decay in st1["image_weight_decays"]:
        assert st1["image_lr"] * weight_decay < 1, "con AdamW lr * weight_decay deve restare sotto 1"
        set_seed(cfg["training"]["seed"])
        head = train_image_head(features, counts, weights, weight_decay, st1["image_lr"], st1["image_epochs"], device)
        with torch.no_grad():
            image_logits = head(features[val_image].to(device)).cpu()
        val["pred"] = image_logits.argmax(1).numpy()
        print(f"weight_decay={weight_decay}: solo immagine {st1_macro_f1(val):.4f}")
        for alpha in st1["alphas"]:
            val["pred"] = fuse(val_text, image_logits, alpha).argmax(1).numpy()
            f1 = st1_macro_f1(val)
            print(f"  alpha={alpha}: multimodale {f1:.4f} ({f1 - text_f1:+.4f} sul testo)")
            append_results(cfg["training"]["results_csv"], {
                "task": "st1_multimodal", "encoders": st1["text_encoder"] + " | " + "+".join(st1["image_encoders"]),
                "weight_decay": weight_decay, "lr": st1["image_lr"], "epochs": st1["image_epochs"], "alpha": alpha,
                "val_macro_f1": f1, "val_macro_f1_text": text_f1,
            })
            if best is None or f1 > best[0]:
                best = (f1, weight_decay, alpha, head)

    f1, weight_decay, alpha, head = best
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "image_encoders": st1["image_encoders"],
                "weight_decay": weight_decay, "alpha": alpha}, "checkpoints/st1_image.pt")
    print(f"migliore: weight_decay={weight_decay}, alpha={alpha}, macro-F1 {f1:.4f} "
          f"({f1 - text_f1:+.4f} sul testo) -> checkpoints/st1_image.pt")


if __name__ == "__main__":
    main()
