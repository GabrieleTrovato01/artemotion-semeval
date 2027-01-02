"""Scrive lo zip da caricare su Codabench: python predict.py --task st1|st2|st3 --phase dev|test

Nella fase dev valuta anche lo zip con lo scorer ufficiale, che ha il gold del val: per ST1
stampa anche il controllo dei decoy (image_check_p e text_consistency).
"""
import argparse
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import torch
import yaml
from transformers import AutoTokenizer

from data_classes.artemotion import EMOTIONS
from model_classes.st1_image_head import ImageHead
from model_classes.st2_head import ST2Head
from model_classes.st3_head import ST3Head
from st1_fusion import fuse, text_ensemble_logits
from st1_train_multimodal import add_indices, build_model, load_pixels, predict_logits
from st2_train import build_inputs, image_inputs, painting_images, phase_items, predict_shares
from st3_train import predict
from utils import load_image_features


def predict_st3(cfg, phase, device):
    """Predice p_positive per ogni riga di phase_inputs/<phase>/st3_test.csv con la testa salvata."""
    checkpoint = torch.load("checkpoints/st3.pt")
    rows = pd.read_csv(Path(cfg["data"]["root"]) / "phase_inputs" / phase / "st3_test.csv")
    features, image_index = load_image_features(cfg["data"]["features_dir"], checkpoint["encoders"])
    # shortcut: le immagini di test (10 gennaio) devono essere state estratte con extract_features.py
    assert rows["image"].isin(image_index).all(), "mancano le feature di alcune immagini"
    language_index = {lang: i for i, lang in enumerate(checkpoint["languages"])}
    assert rows["language"].isin(language_index).all(), "lingua non vista in training"

    head = ST3Head(len(language_index), features.shape[1], checkpoint.get("hidden", 0)).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    image = torch.tensor(rows["image"].map(image_index).values)
    language = torch.tensor(rows["language"].map(language_index).values)
    predictions = rows[["painting", "language"]].assign(p_positive=predict(head, features, image, language, device))
    return {"predictions.csv": predictions}


def predict_st2(cfg, phase, device):
    """Predice p_positive del target per ogni riga di phase_inputs/<phase>/st2_test.csv, da tutte le lingue rivelate del quadro."""
    rows = pd.read_csv(Path(cfg["data"]["root"]) / "phase_inputs" / phase / "st2_test.csv")
    checkpoint = torch.load("checkpoints/st2.pt")
    language_index = {lang: i for i, lang in enumerate(checkpoint["languages"])}
    used = set(rows["source_language"]) | set(rows["target_language"])
    assert used <= set(language_index), f"lingue non viste in training: {used - set(language_index)}"

    items, pairs = phase_items(rows)
    image_data = None
    if checkpoint.get("image_encoders"):  # i checkpoint vecchi non hanno la chiave: niente immagini
        features, image_index = load_image_features(cfg["data"]["features_dir"], checkpoint["image_encoders"])
        image_data = (features, image_index, painting_images(cfg, phase))
    head = ST2Head(len(language_index), checkpoint.get("image_dim", 0)).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    inputs = (*build_inputs(items, checkpoint["prior_logit"], language_index, cfg["st2"]),
              *image_inputs(items, image_data))
    pairs["p_positive"] = predict_shares(head, inputs, device)
    predictions = rows[["painting", "source_language", "target_language"]].merge(
        pairs, on=["painting", "target_language"], how="left")
    assert len(predictions) == len(rows) and predictions["p_positive"].notna().all()
    return {"predictions.csv": predictions}


def predict_st1(cfg, phase, device):
    """Etichetta ogni riga di phase_inputs/<phase>/st1_test.csv due volte: solo testo e multimodale.

    Il file contiene anche i decoy (stessa caption, altra immagine): si predicono come le altre righe.
    La run multimodale è la late fusion o il modello end-to-end, a seconda di st1.multimodal_run.
    """
    st1 = cfg["st1"]
    rows = pd.read_csv(Path(cfg["data"]["root"]) / "phase_inputs" / phase / "st1_test.csv")
    text_logits, _ = text_ensemble_logits(st1, rows["caption"], device)
    if st1["multimodal_run"] == "end_to_end":
        multimodal = predict_st1_end_to_end(cfg, rows, device)
    else:
        multimodal = predict_st1_late_fusion(cfg, rows, text_logits, device)

    def to_labels(scores):
        """Da punteggi (n, 8) al DataFrame id,label con il nome dell'emozione."""
        return pd.DataFrame({"id": rows["id"], "label": [EMOTIONS[i] for i in scores.argmax(1).tolist()]})
    return {"predictions_text.csv": to_labels(text_logits), "predictions_multimodal.csv": to_labels(multimodal)}


def predict_st1_late_fusion(cfg, rows, text_logits, device):
    """Punteggi multimodali della late fusion: testa immagine salvata da st1_fusion.py + testo, pesata da alpha."""
    checkpoint = torch.load("checkpoints/st1_image.pt")
    features, image_index = load_image_features(cfg["data"]["features_dir"], checkpoint["image_encoders"])
    assert rows["image"].isin(image_index).all(), "mancano le feature di alcune immagini"
    language_index = {lang: i for i, lang in enumerate(checkpoint["languages"])}
    assert rows["language"].isin(language_index).all(), "lingua non vista in training"
    n_languages = len(language_index) if checkpoint["per_language"] else None
    head = ImageHead(features.shape[1], len(EMOTIONS), n_languages, checkpoint.get("hidden", 0)).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    head.eval()  # niente dropout in predizione
    image = torch.tensor(rows["image"].map(image_index).values)
    language = torch.tensor(rows["language"].map(language_index).values)
    with torch.no_grad():
        image_logits = head(features[image].to(device), language.to(device)).cpu()
    return fuse(text_logits, image_logits, checkpoint["alpha"])


def predict_st1_end_to_end(cfg, rows, device):
    """Logit multimodali del modello end-to-end salvato da st1_train_multimodal.py (st1.multimodal.checkpoint)."""
    st1 = cfg["st1"]
    checkpoint = torch.load(st1["multimodal"]["checkpoint"], map_location="cpu")
    mm, languages = checkpoint["config"], checkpoint["languages"]
    model = build_model(mm, len(languages) if mm["per_language"] else None)
    model.load_state_dict(checkpoint["state_dict"])
    pixels, image_index = None, None
    if mm["vision_encoder"]:
        # shortcut: il 10 gennaio i quadri di test vanno messi nella cartella images, poi si rigenera la cache
        pixels, image_index = load_pixels(mm["vision_encoder"], sorted(rows["image"].unique()),
                                          Path(cfg["data"]["root"]) / "images", cfg["data"]["features_dir"])
    rows = add_indices(rows, image_index, {lang: i for i, lang in enumerate(languages)})
    tokenizer = AutoTokenizer.from_pretrained(mm["text_encoder"]) if mm["text_encoder"] else None
    return predict_logits(model.to(device), tokenizer, rows, pixels, st1["max_length"], 2 * mm["batch_size"], device)


def official_score(cfg, task, zip_path):
    """Valuta lo zip con lo scorer ufficiale e il gold del val (benchmark/ nel repo del task), come Codabench."""
    benchmark = Path(cfg["data"]["root"]) / "benchmark"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        zipfile.ZipFile(zip_path).extractall(tmp / "in" / "res")
        (tmp / "in" / "ref").mkdir()
        for file in (benchmark / "dev_reference" / task).iterdir():
            (tmp / "in" / "ref" / file.name).write_bytes(file.read_bytes())
        scorer = benchmark / "scorers" / task / "scoring.py"
        subprocess.run([sys.executable, str(scorer), str(tmp / "in"), str(tmp / "out")], check=True)


def main():
    """Crea submissions/<task>_<phase>.zip con dentro i CSV richiesti dal subtask."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["st1", "st2", "st3"], required=True)
    parser.add_argument("--phase", choices=["dev", "test"], required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open("config/config.yaml"))
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"
    files = {"st1": predict_st1, "st2": predict_st2, "st3": predict_st3}[args.task](cfg, args.phase, device)

    Path("submissions").mkdir(exist_ok=True)
    zip_path = Path("submissions") / f"{args.task}_{args.phase}.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, predictions in files.items():
            archive.writestr(name, predictions.to_csv(index=False))
    print(f"{len(next(iter(files.values())))} righe x {len(files)} file -> {zip_path}")

    if args.phase == "dev":  # nella fase test il gold non c'è
        official_score(cfg, args.task, zip_path)


if __name__ == "__main__":
    main()
