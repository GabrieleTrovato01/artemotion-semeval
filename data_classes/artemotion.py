"""Lettura delle annotazioni di ArtEmotion-28.

- load_annotations: una riga per annotazione, con l'emozione (ST1) e il sentiment (ST2, ST3)
- positive_shares:  k positivi su n annotatori per ogni (quadro, lingua), i target di ST2 e ST3
"""
from pathlib import Path
import pandas as pd

# le 8 classi di ST1; le prime 4 sono positive, le altre negative (Russell, 1980)
EMOTIONS = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
POSITIVE = set(EMOTIONS[:4])
MIN_ANNOTATORS = 5  # soglia ufficiale per ST2 e ST3


def load_annotations(root):
    """Legge il CSV e scarta "something else" / "other", che non sono classi del task."""
    df = pd.read_csv(Path(root) / "annotations" / "artelingo28_train_val.csv")
    df = df[df["emotion"].isin(EMOTIONS)].reset_index(drop=True)
    df["label"] = df["emotion"].map(EMOTIONS.index)  # 0..7, target di ST1
    df["positive"] = df["emotion"].isin(POSITIVE).astype(int)
    return df


def positive_shares(df):
    """Una riga per (quadro, lingua) con k annotatori positivi su n, solo se n >= 5.

    I quadri si identificano con `painting` (1:1 con image_name), mai con image_id, che non è univoco.
    """
    keys = ["split", "painting", "image_name", "language"]
    shares = df.groupby(keys, as_index=False).agg(k=("positive", "sum"), n=("positive", "size"))
    return shares[shares["n"] >= MIN_ANNOTATORS].reset_index(drop=True)


if __name__ == "__main__":
    # controlli sui numeri pubblicati nel README e su Codabench
    df = load_annotations("dataset/artemotion-28")
    shares = positive_shares(df)
    print(f"annotazioni ST1: {len(df):,} | coppie (quadro, lingua): {len(shares):,}")
    assert len(df) == 160_504
    assert (shares["split"] == "train").sum() == 16_019
    assert df.groupby("painting")["split"].nunique().max() == 1  # nessun quadro in due split
    print("OK")