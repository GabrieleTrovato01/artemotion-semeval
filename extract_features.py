"""Estrae le feature dei quadri con encoder di immagini congelati e le salva in features/<modello>.pt.

Gli encoder non vengono allenati (solo 1.658 immagini): le feature si calcolano una volta
e le usano tutti e tre i subtask.
"""
from pathlib import Path

import torch
import yaml
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from data_classes.artemotion import load_annotations


@torch.no_grad()
def extract(model_id, image_names, images_dir, device, batch_size=32):
    """Passa le immagini, a batch, nell'encoder congelato `model_id` e restituisce un tensore (n_immagini, d).

    CLIP e SigLIP: get_image_features (vettore dell'immagine nello spazio condiviso con il testo).
    DINOv3 è solo visivo e non ha get_image_features: si usa il pooler_output, cioè il token [CLS] normalizzato.
    """
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(model_id)
    features = []
    for i in range(0, len(image_names), batch_size):
        images = [Image.open(images_dir / name).convert("RGB") for name in image_names[i:i + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(device)  # tutto ciò che serve al modello
        if hasattr(model, "get_image_features"):
            out = model.get_image_features(**inputs)
        else:
            out = model(**inputs)
        if not torch.is_tensor(out):  # alcune versioni di transformers restituiscono un oggetto output
            out = out.pooler_output
        features.append(out.float().cpu())
    return torch.cat(features)


def main():
    """Per ogni encoder del config estrae le feature di tutti i quadri e le salva in features/<modello>.pt."""
    cfg =yaml.safe_load(open("config/config.yaml"))
    root = Path(cfg["data"]["root"])
    out_dir = Path(cfg["data"]["features_dir"])
    out_dir.mkdir(exist_ok=True)
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"

    # shortcut: solo i quadri di train e val; il 10 gennaio vanno aggiunte le immagini di test
    image_names = sorted(load_annotations(root)["image_name"].unique())
    assert len(image_names) == 1658

    for model_id in cfg["model"]["image_encoders"]:
        path = out_dir / (model_id.replace("/", "__") + ".pt")
        if path.exists():
            print(f"{model_id}: già estratte, salto")
            continue
        features = extract(model_id, image_names, root / "images", device)
        assert features.shape[0] == len(image_names) and torch.isfinite(features).all()
        torch.save({"image_names": image_names, "features": features}, path)
        print(f"{model_id}: {tuple(features.shape)} -> {path}")


if __name__ == "__main__":
    main()