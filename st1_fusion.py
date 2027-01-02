"""ST1, run multimodale: testa immagine sulle feature congelate + late fusion con i modelli di testo già allenati.

Testo = media delle log-probabilità dei modelli in st1.text_ensemble (uno solo = nessun ensemble)
Punteggio multimodale = log_softmax(testo) + alpha * log_softmax(logit_immagine)
La testa immagine è condivisa o per lingua (config: st1.image_head) e si allena solo sul train;
weight decay e alpha si scelgono sul macro-F1 del val.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoTokenizer

from data_classes.artemotion import EMOTIONS, load_annotations
from model_classes.st1_image_head import ImageHead
from model_classes.text_classifier import TextClassifier
from st1_train_text import class_weights, predict_logits
from utils import append_results, load_image_features, set_seed, st1_macro_f1


def pair_counts(captions, image_index, language_index, n_classes):
    """Raggruppa le caption del training per coppia (quadro, lingua).

    Restituisce l'indice dell'immagine e della lingua di ogni coppia e la matrice (n_coppie, 8)
    con quante caption di quella lingua danno ogni emozione a quel quadro.
    """
    pairs = captions.groupby(["image_name", "language"])["label"].apply(list).reset_index()
    counts = torch.zeros(len(pairs), n_classes)
    for row, labels in enumerate(pairs["label"]):
        counts[row] += torch.bincount(torch.tensor(labels), minlength=n_classes)
    image = torch.tensor(pairs["image_name"].map(image_index).values)
    language = torch.tensor(pairs["language"].map(language_index).values)
    return image, language, counts


def train_image_head(features, image, language, counts, weights, n_languages, weight_decay, lr, epochs, device, hidden=0):
    """Allena una ImageHead su tutte le coppie (quadro, lingua) insieme (full batch) e la restituisce.

    La loss è la cross-entropy pesata di tutte le caption del training: ogni coppia conta tante
    volte quante sono le sue caption con quell'emozione, invece di ripetere la stessa immagine
    migliaia di volte. Con n_languages=None la testa è condivisa fra tutte le lingue.
    """
    head = ImageHead(features.shape[1], counts.shape[1], n_languages, hidden).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    x, language = features[image].to(device), language.to(device)
    target = counts.to(device) * weights.to(device)  # target pesato per classe
    for _ in range(epochs):
        log_probs = F.log_softmax(head(x, language), dim=1)
        loss = -(target * log_probs).sum() / target.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return head


def fuse(text_logits, image_logits, alpha):
    """Late fusion: somma delle log-probabilità di testo e immagine, con l'immagine pesata da alpha."""
    return F.log_softmax(text_logits, dim=1) + alpha * F.log_softmax(image_logits, dim=1)


def load_text_model(model_id, checkpoint, device):
    """Carica tokenizer e modello di testo da un checkpoint salvato da st1_train_text.py."""
    state = torch.load(checkpoint, map_location="cpu")
    model = TextClassifier(model_id, len(EMOTIONS))
    model.load_state_dict(state["state_dict"])
    return AutoTokenizer.from_pretrained(model_id), model.to(device)


def text_ensemble_logits(st1, captions, device):
    """Log-probabilità del testo per ogni caption: media dei modelli in st1.text_ensemble.

    Ogni modello dà le sue 8 log-probabilità, si fa la media (= media geometrica delle probabilità).
    Restituisce anche le log-probabilità di ogni singolo modello, per confrontarli.
    """
    single = []
    for member in st1["text_ensemble"]:
        tokenizer, model = load_text_model(member["encoder"], member["checkpoint"], device)
        logits = predict_logits(model, tokenizer, captions, st1["max_length"], 2 * st1["batch_size"], device)
        single.append(F.log_softmax(logits, dim=1))
        del model  # libera la GPU prima di caricare il modello successivo
        torch.cuda.empty_cache()
    return torch.stack(single).mean(0), single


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

    # testo sul val: si calcola una volta sola, i modelli di testo non cambiano più
    val_text, single = text_ensemble_logits(st1, val["caption"], device)
    for member, log_probs in zip(st1["text_ensemble"], single):
        val["pred"] = log_probs.argmax(1).numpy()
        print(f"solo testo, {member['checkpoint']}: macro-F1 val {st1_macro_f1(val):.4f}")
    val["pred"] = val_text.argmax(1).numpy()
    text_f1 = st1_macro_f1(val)
    print(f"solo testo, ensemble di {len(single)} modelli: macro-F1 val {text_f1:.4f}")

    languages = sorted(train["language"].unique())
    language_index = {lang: i for i, lang in enumerate(languages)}
    n_languages = len(languages) if st1["image_head"] == "per_language" else None
    print(f"testa immagine: {st1['image_head']}")
    image, language, counts = pair_counts(train, image_index, language_index, len(EMOTIONS))
    weights = class_weights(train["label"].values, len(EMOTIONS))
    val_image = torch.tensor(val["image_name"].map(image_index).values)
    val_language = torch.tensor(val["language"].map(language_index).values)
    best = None
    for weight_decay in st1["image_weight_decays"]:
        assert st1["image_lr"] * weight_decay < 1, "con AdamW lr * weight_decay deve restare sotto 1"
        set_seed(cfg["training"]["seed"])
        head = train_image_head(features, image, language, counts, weights, n_languages,
                                weight_decay, st1["image_lr"], st1["image_epochs"], device, st1["image_hidden"])
        head.eval()  # spegne il dropout dell'MLP per la valutazione
        with torch.no_grad():
            image_logits = head(features[val_image].to(device), val_language.to(device)).cpu()
        val["pred"] = image_logits.argmax(1).numpy()
        print(f"weight_decay={weight_decay}: solo immagine {st1_macro_f1(val):.4f}")
        for alpha in st1["alphas"]:
            val["pred"] = fuse(val_text, image_logits, alpha).argmax(1).numpy()
            f1 = st1_macro_f1(val)
            print(f"  alpha={alpha}: multimodale {f1:.4f} ({f1 - text_f1:+.4f} sul testo)")
            append_results(cfg["training"]["results_csv"], {
                "task": "st1_multimodal", "encoders": "+".join(m["encoder"] for m in st1["text_ensemble"]) + " | " + "+".join(st1["image_encoders"]),
                "image_head": st1["image_head"], "hidden": st1["image_hidden"], "weight_decay": weight_decay, "lr": st1["image_lr"],
                "epochs": st1["image_epochs"], "alpha": alpha,
                "val_macro_f1": f1, "val_macro_f1_text": text_f1,
            })
            if best is None or f1 > best[0]:
                best = (f1, weight_decay, alpha, head)

    f1, weight_decay, alpha, head = best
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "image_encoders": st1["image_encoders"], "languages": languages,
                "per_language": n_languages is not None, "weight_decay": weight_decay, "alpha": alpha,
                "hidden": st1["image_hidden"]},
               "checkpoints/st1_image.pt")
    print(f"migliore: weight_decay={weight_decay}, alpha={alpha}, macro-F1 {f1:.4f} "
          f"({f1 - text_f1:+.4f} sul testo) -> checkpoints/st1_image.pt")


if __name__ == "__main__":
    main()
