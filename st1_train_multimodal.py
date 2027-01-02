"""ST1: ST1MultimodalModel, early stopping sul macro-F1 del val.

Quale run fare (testo, immagine o multimodale, encoder congelati o no) lo decide st1.multimodal
nel config; ogni chiave si può cambiare da riga di comando:
    python st1_train_multimodal.py --freeze_text=true --checkpoint=checkpoints/st1_mm__text_frozen.pt
Ogni parte ha il suo learning rate: basso per gli encoder pre-addestrati, più alto per la testa.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoTokenizer, get_linear_schedule_with_warmup

from data_classes.artemotion import EMOTIONS, load_annotations
from data_classes.st1_dataset import MultimodalCaptionDataset, make_multimodal_collate
from model_classes.st1_multimodal_model import ST1MultimodalModel
from st1_train_text import autocast, class_weights
from utils import append_results, set_seed, st1_macro_f1


@torch.no_grad()
def load_pixels(model_id, image_names, images_dir, cache_dir, batch_size=64):
    """Preprocessa una volta sola tutti i quadri per l'encoder `model_id` e restituisce (pixel, image_name -> riga).

    I pixel (n_quadri, 3, H, W) si salvano in float16 in <cache_dir>/pixels__<modello>.pt: al
    training successivo, o in predict.py, si ricaricano senza rileggere le immagini.
    """
    path = Path(cache_dir) / ("pixels__" + model_id.replace("/", "__") + ".pt")
    if path.exists():
        saved = torch.load(path)
        if set(image_names) <= set(saved["image_names"]):
            return saved["pixels"], {name: i for i, name in enumerate(saved["image_names"])}
    processor = AutoImageProcessor.from_pretrained(model_id)
    pixels = []
    for i in range(0, len(image_names), batch_size):
        images = [Image.open(Path(images_dir) / name).convert("RGB") for name in image_names[i:i + batch_size]]
        pixels.append(processor(images=images, return_tensors="pt")["pixel_values"].half())
    pixels = torch.cat(pixels)
    path.parent.mkdir(exist_ok=True)
    torch.save({"image_names": list(image_names), "pixels": pixels}, path)
    return pixels, {name: i for i, name in enumerate(image_names)}


def apply_overrides(mm, argv):
    """Sovrascrive le chiavi di st1.multimodal con gli argomenti --chiave=valore (es. --freeze_text=true)."""
    for arg in argv:
        key, value = arg.removeprefix("--").split("=", 1)
        assert key in mm, f"chiave sconosciuta: {key} (non è in st1.multimodal)"
        mm[key] = yaml.safe_load(value)  # "true" -> True, "null" -> None, "1e-5" -> numero
    return mm


def build_model(mm, n_languages):
    """Crea il modello dalla sezione st1.multimodal del config (n_languages=None: niente embedding della lingua)."""
    return ST1MultimodalModel(
        len(EMOTIONS), text_encoder=mm["text_encoder"], vision_encoder=mm["vision_encoder"],
        n_languages=n_languages, num_hidden_layers=mm["num_hidden_layers"], dropout=mm["dropout"],
        text_pooling=mm["text_pooling"], freeze_text=mm["freeze_text"], freeze_vision=mm["freeze_vision"],
        gradient_checkpointing=mm["gradient_checkpointing"])


def load_text_init(model, checkpoint):
    """Copia nell'encoder di testo i pesi di un modello di st1_train_text.py (già fine-tuned sulle caption)."""
    state = torch.load(checkpoint, map_location="cpu")["state_dict"]
    encoder = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    model.text_model.load_state_dict(encoder)


def parameter_groups(model, mm):
    """Tre gruppi per AdamW, ognuno con il suo lr; gli encoder congelati non ci sono proprio.

    Gli encoder sono già pre-addestrati: un lr alto (come quello della MLP) ne rovinerebbe le feature.
    """
    text = [] if model.text_model is None else [p for p in model.text_model.parameters() if p.requires_grad]
    vision = [] if model.vision_model is None else [p for p in model.vision_model.parameters() if p.requires_grad]
    encoders = {id(p) for p in text + vision}
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in encoders]  # testa MLP ed embedding della lingua
    groups = [(text, mm["text_lr"]), (vision, mm["vision_lr"]), (head, mm["head_lr"])]
    return [{"params": params, "lr": lr} for params, lr in groups if params]


@torch.no_grad()
def predict_logits(model, tokenizer, rows, pixels, max_length, batch_size, device):
    """Restituisce i logit (n_righe, 8) per le righe di rows (colonne caption, image_idx, language_idx)."""
    model.eval()
    dataset = MultimodalCaptionDataset(rows["caption"], rows["image_idx"], rows["language_idx"])
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=make_multimodal_collate(tokenizer, max_length, pixels))
    logits = []
    for input_ids, attention_mask, batch_pixels, language, _ in loader:
        with autocast(device):
            out = model(*to_device(input_ids, attention_mask, batch_pixels, language, device=device))
        logits.append(out.float().cpu())
    return torch.cat(logits)


def to_device(*tensors, device):
    """Sposta i tensori del batch sul device; i None (testo o immagine assenti nella run) restano None."""
    return [None if t is None else t.to(device) for t in tensors]


def add_indices(rows, image_index, language_index):
    """Aggiunge a rows le colonne image_idx e language_idx (image_idx = 0 se il modello non usa immagini)."""
    rows = rows.copy()
    column = "image_name" if "image_name" in rows else "image"  # i file di phase_inputs chiamano la colonna "image"
    if image_index is None:
        rows["image_idx"] = 0
    else:
        assert rows[column].isin(image_index).all(), "mancano i pixel di alcune immagini"
        rows["image_idx"] = rows[column].map(image_index)
    assert rows["language"].isin(language_index).all(), "lingua non vista in training"
    rows["language_idx"] = rows["language"].map(language_index)
    return rows


def main():
    """Allena il modello per al massimo `epochs` epoche e tiene quella con il miglior macro-F1 sul val."""
    cfg = yaml.safe_load(open("config/config.yaml"))
    st1, mm = cfg["st1"], apply_overrides(cfg["st1"]["multimodal"], sys.argv[1:])
    set_seed(cfg["training"]["seed"])
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"

    df = load_annotations(cfg["data"]["root"])
    train = df[df["split"].isin(cfg["data"]["train_splits"])].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    text = "nessuno" if not mm["text_encoder"] else \
        f"{mm['text_encoder']} ({'congelato' if mm['freeze_text'] else 'allenato'}, {mm['text_pooling']})"
    vision = "nessuna" if not mm["vision_encoder"] else \
        f"{mm['vision_encoder']} ({'congelata' if mm['freeze_vision'] else 'allenata'})"
    print(f"caption: train {len(train):,} | val {len(val):,} | testo {text} | immagine {vision}")

    pixels, image_index = None, None
    if mm["vision_encoder"]:
        image_names = sorted(df["image_name"].unique())
        pixels, image_index = load_pixels(mm["vision_encoder"], image_names, Path(cfg["data"]["root"]) / "images",
                                          cfg["data"]["features_dir"])
        print(f"pixel dei quadri: {tuple(pixels.shape)}")
    languages = sorted(train["language"].unique())
    language_index = {lang: i for i, lang in enumerate(languages)}
    train, val = add_indices(train, image_index, language_index), add_indices(val, image_index, language_index)

    model = build_model(mm, len(languages) if mm["per_language"] else None)
    if mm["text_init"] and mm["text_encoder"]:
        load_text_init(model, mm["text_init"])
        print(f"testo inizializzato da {mm['text_init']}")
    model.to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parametri allenati: {n_trainable / 1e6:.1f}M su {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    tokenizer = AutoTokenizer.from_pretrained(mm["text_encoder"]) if mm["text_encoder"] else None
    collate = make_multimodal_collate(tokenizer, st1["max_length"], pixels)
    loader = DataLoader(MultimodalCaptionDataset(train["caption"], train["image_idx"], train["language_idx"], train["label"]),
                        batch_size=mm["batch_size"], shuffle=True, collate_fn=collate)
    weights = class_weights(train["label"].values, len(EMOTIONS)).to(device)

    optimizer = torch.optim.AdamW(parameter_groups(model, mm), weight_decay=mm["weight_decay"])
    total_steps = mm["epochs"] * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(mm["warmup_ratio"] * total_steps), total_steps)

    best_f1, best_epoch, path = -1.0, 0, Path(mm["checkpoint"])
    assert not path.exists(), f"{path} esiste già: cambia st1.multimodal.checkpoint nel config per non sovrascriverlo"
    path.parent.mkdir(exist_ok=True)
    for epoch in range(1, mm["epochs"] + 1):
        model.train()
        start, running = time.time(), 0.0
        for step, (input_ids, attention_mask, batch_pixels, language, labels) in enumerate(loader, 1):
            with autocast(device):
                logits = model(*to_device(input_ids, attention_mask, batch_pixels, language, device=device))
            loss = F.cross_entropy(logits.float(), labels.to(device), weight=weights)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
            if step % 500 == 0:
                print(f"  epoca {epoch} passo {step}/{len(loader)} | loss {running / 500:.4f} | {time.time() - start:.0f}s")
                running = 0.0

        val_logits = predict_logits(model, tokenizer, val, pixels, st1["max_length"], 2 * mm["batch_size"], device)
        val["pred"] = val_logits.argmax(1).numpy()
        f1 = st1_macro_f1(val)
        print(f"epoca {epoch}: macro-F1 val {f1:.4f} ({time.time() - start:.0f}s)")
        append_results(cfg["training"]["results_csv"], {
            "task": "st1_end_to_end", "encoders": f"{mm['text_encoder']} | {mm['vision_encoder']}",
            "checkpoint": str(path), "epochs": epoch, "freeze_text": mm["freeze_text"], "freeze_vision": mm["freeze_vision"],
            "per_language": mm["per_language"], "num_hidden_layers": mm["num_hidden_layers"],
            "text_pooling": mm["text_pooling"], "text_init": mm["text_init"], "lr": mm["head_lr"],
            "text_lr": mm["text_lr"], "vision_lr": mm["vision_lr"], "weight_decay": mm["weight_decay"],
            "batch_size": mm["batch_size"], "val_macro_f1": f1,
        })
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            torch.save({"state_dict": model.state_dict(), "config": mm, "languages": languages, "epoch": epoch}, path)
            print(f"  nuovo migliore -> {path}")
        elif epoch - best_epoch >= mm["patience"]:
            print(f"nessun miglioramento da {mm['patience']} epoche: stop")
            break

    print(f"migliore: epoca {best_epoch}, macro-F1 val {best_f1:.4f} -> {path}")


if __name__ == "__main__":
    main()
