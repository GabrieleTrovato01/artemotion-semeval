"""ST1, run text-only: fine-tuning di mmBERT sulle caption, early stopping sul macro-F1 del val, salvataggio del modello migliore."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data_classes.artemotion import EMOTIONS, load_annotations
from data_classes.st1_dataset import CaptionDataset, make_collate
from model_classes.text_classifier import TextClassifier
from utils import append_results, set_seed, st1_macro_f1


def class_weights(labels, n_classes):
    """Pesi "balanced" per la cross-entropy: peso_c = N / (n_classi * conteggio_c).

    Rabbia (2%) pesa molto più di contentment (33%), così il modello non impara a ignorare
    le emozioni rare, che nel macro-F1 contano quanto le altre.
    """
    counts = np.bincount(labels, minlength=n_classes)
    return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)


def autocast(device):
    """Mixed precision in bfloat16 sulla GPU (meno memoria, più veloce); niente sulla CPU."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def predict_logits(model, tokenizer, captions, max_length, batch_size, device):
    """Restituisce i logit (n_caption, 8) del modello di testo per una lista di caption.

    Ogni caption distinta viene calcolata una sola volta, quindi due righe con la stessa caption
    ricevono esattamente gli stessi logit. È il controllo del text-only di Codabench: una caption
    e il suo decoy (stessa caption, altra immagine) devono avere la stessa etichetta.
    """
    model.eval()
    captions = pd.Series(captions).astype(str)
    unique = sorted(captions.unique(), key=len)  # caption di lunghezza simile nello stesso batch: meno padding
    loader = DataLoader(CaptionDataset(unique), batch_size=batch_size, collate_fn=make_collate(tokenizer, max_length))
    logits = []
    for input_ids, attention_mask, _ in loader:
        with autocast(device):
            logits.append(model(input_ids.to(device), attention_mask.to(device)).float().cpu())
    index = {caption: i for i, caption in enumerate(unique)}
    return torch.cat(logits)[torch.tensor(captions.map(index).values)]


def main():
    """Allena il modello di testo per al massimo `epochs` epoche, tiene quella con il miglior macro-F1 sul val."""
    cfg = yaml.safe_load(open("config/config.yaml"))
    st1 = cfg["st1"]
    set_seed(cfg["training"]["seed"])
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"

    df = load_annotations(cfg["data"]["root"])
    train = df[df["split"].isin(cfg["data"]["train_splits"])].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    print(f"caption: train {len(train):,} | val {len(val):,} | encoder {st1['text_encoder']}")

    tokenizer = AutoTokenizer.from_pretrained(st1["text_encoder"])
    model = TextClassifier(st1["text_encoder"], len(EMOTIONS)).to(device)
    loader = DataLoader(CaptionDataset(train["caption"], train["label"]), batch_size=st1["batch_size"],
                        shuffle=True, collate_fn=make_collate(tokenizer, st1["max_length"]))
    weights = class_weights(train["label"].values, len(EMOTIONS)).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=st1["lr"], weight_decay=st1["weight_decay"])
    total_steps = st1["epochs"] * len(loader)
    # warmup: il learning rate sale da 0 per i primi passi, poi scende linearmente fino a 0
    scheduler = get_linear_schedule_with_warmup(optimizer, int(st1["warmup_ratio"] * total_steps), total_steps)

    # shortcut: in fase Evaluation (train_splits con val) il val è nel training, quindi l'early stopping
    # non vale: allena per il numero di epoche migliore trovato in Development
    # ogni run salva nel file scritto nel config: cambiare nome evita di sovrascrivere le run precedenti
    best_f1, best_epoch, path = -1.0, 0, Path(st1["text_checkpoint"])
    assert not path.exists(), f"{path} esiste già: cambia text_checkpoint nel config per non sovrascriverlo"
    path.parent.mkdir(exist_ok=True)
    for epoch in range(1, st1["epochs"] + 1):
        model.train()
        start, running = time.time(), 0.0
        for step, (input_ids, attention_mask, labels) in enumerate(loader, 1):
            with autocast(device):
                logits = model(input_ids.to(device), attention_mask.to(device))
            loss = F.cross_entropy(logits.float(), labels.to(device), weight=weights)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # evita passi enormi a inizio training
            optimizer.step()
            scheduler.step()
            running += loss.item()
            if step % 500 == 0:
                print(f"  epoca {epoch} passo {step}/{len(loader)} | loss {running / 500:.4f} | {time.time() - start:.0f}s")
                running = 0.0

        val_logits = predict_logits(model, tokenizer, val["caption"], st1["max_length"], 2 * st1["batch_size"], device)
        val["pred"] = val_logits.argmax(1).numpy()
        f1 = st1_macro_f1(val)
        print(f"epoca {epoch}: macro-F1 val {f1:.4f} ({time.time() - start:.0f}s)")
        append_results(cfg["training"]["results_csv"], {
            "task": "st1_text", "encoders": st1["text_encoder"], "checkpoint": str(path), "epochs": epoch, "lr": st1["lr"],
            "weight_decay": st1["weight_decay"], "batch_size": st1["batch_size"], "val_macro_f1": f1,
        })
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            torch.save({"state_dict": model.state_dict(), "text_encoder": st1["text_encoder"], "epoch": epoch}, path)
            print(f"  nuovo migliore -> {path}")
        elif epoch - best_epoch >= st1["patience"]:
            print(f"nessun miglioramento da {st1['patience']} epoche: stop")
            break

    print(f"migliore: epoca {best_epoch}, macro-F1 val {best_f1:.4f} -> {path}")


if __name__ == "__main__":
    main()
