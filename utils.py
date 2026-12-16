"""Funzioni condivise: seed, feature delle immagini, metriche ufficiali e salvataggio dei risultati."""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


def set_seed(seed):
    """Fissa i seed di Python, NumPy e PyTorch (CPU e GPU) per rendere i risultati riproducibili."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_image_features(features_dir, model_ids):
    """Carica le feature dei modelli scelti, le normalizza (norma L2) e le concatena.

    Restituisce la matrice (n_immagini, D) e un dizionario image_name -> riga.
    """
    parts, names = [], None
    for model_id in model_ids:
        saved = torch.load(Path(features_dir) / (model_id.replace("/", "__") + ".pt"))
        assert names is None or saved["image_names"] == names  # stesse immagini, stesso ordine
        names = saved["image_names"]
        parts.append(F.normalize(saved["features"], dim=-1))  # encoder diversi hanno scale diverse
    return torch.cat(parts, dim=1), {name: i for i, name in enumerate(names)}


def log_loss_bits(k, n, q):
    """Log loss ufficiale, in bit per annotatore, di una predizione q per k positivi su n."""
    q = np.clip(q, 0.01, 0.99)
    return -(k * np.log2(q) + (n - k) * np.log2(1 - q)) / n


def cultural_contrast(df):
    """Metrica di ST3: Pearson tra predizioni (p) e quote osservate (k/n) tra le lingue di ogni quadro, mediata sui quadri.

    Contano solo i quadri con almeno 3 lingue e quote non tutte uguali; predizioni costanti valgono 0.
    """
    scores = []
    for _, group in df.groupby("painting"):
        observed = group["k"] / group["n"]
        if len(group) < 3 or observed.nunique() == 1:
            continue
        predicted = group["p"]
        scores.append(0.0 if predicted.nunique() == 1 else np.corrcoef(predicted, observed)[0, 1])
    return float(np.mean(scores))


def st3_log_loss(df):
    """Log loss di ST3: media per lingua, poi media sulle lingue con almeno 20 coppie."""
    losses = df.assign(ll=log_loss_bits(df["k"], df["n"], df["p"])).groupby("language")["ll"].agg(["mean", "size"])
    return float(losses.loc[losses["size"] >= 20, "mean"].mean())


def st2_log_loss(df, min_partners=5, min_paintings=3):
    """Metrica di ST2, aggregata come lo scorer ufficiale.

    df ha una riga per tripla (painting, source_language, target_language) con k, n del target e p predetto.
    Media per coppia (sorgente, target) -> media per target sulle sue sorgenti -> media sui target
    con almeno 5 sorgenti partner su almeno 3 quadri.
    """
    df = df.assign(ll=log_loss_bits(df["k"], df["n"], df["p"]))
    by_pair = df.groupby(["target_language", "source_language"])["ll"].mean()
    by_target = by_pair.groupby(level="target_language").agg(["mean", "size"])
    paintings = df.groupby("target_language")["painting"].nunique()
    eligible = (by_target["size"] >= min_partners) & (paintings[by_target.index] >= min_paintings)
    return float(by_target.loc[eligible, "mean"].mean())


def st1_macro_f1(df, min_captions=50):
    """Metrica di ST1: macro-F1 per lingua, poi media sulle lingue con almeno 50 caption.

    df ha le colonne language, label (gold) e pred. In ogni lingua contano solo le emozioni
    presenti nel gold di quella lingua, come nello scorer ufficiale.
    """
    scores = []
    for _, group in df.groupby("language"):
        if len(group) < min_captions:
            continue
        present = sorted(group["label"].unique())
        scores.append(f1_score(group["label"], group["pred"], labels=present, average="macro", zero_division=0))
    return float(np.mean(scores))


def append_results(csv_path, row):
    """Aggiunge una riga di risultati al CSV che raccoglie tutti gli esperimenti.

    I task hanno colonne diverse (ST3 contrast, ST1 macro-F1): il CSV viene riscritto con
    l'unione delle colonne, e le celle che non riguardano un task restano vuote.
    """
    path = Path(csv_path)
    path.parent.mkdir(exist_ok=True)
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)