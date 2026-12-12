"""Scrive lo zip da caricare su Codabench: python predict.py --task st3 --phase dev|test"""
import argparse
import zipfile
from pathlib import Path

import pandas as pd
import torch
import yaml

from model_classes.st3_head import ST3Head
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

    head = ST3Head(len(language_index), features.shape[1]).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    image = torch.tensor(rows["image"].map(image_index).values)
    language = torch.tensor(rows["language"].map(language_index).values)
    return rows[["painting", "language"]].assign(p_positive=predict(head, features, image, language, device))


def main():
    """Crea submissions/<task>_<phase>.zip con dentro predictions.csv."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["st3"], required=True)
    parser.add_argument("--phase", choices=["dev", "test"], required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open("config/config.yaml"))
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"
    predictions = predict_st3(cfg, args.phase, device)

    Path("submissions").mkdir(exist_ok=True)
    zip_path = Path("submissions") / f"{args.task}_{args.phase}.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("predictions.csv", predictions.to_csv(index=False))
    print(f"{len(predictions)} righe -> {zip_path}")


if __name__ == "__main__":
    main()