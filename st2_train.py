"""ST2: allena la testa che predice una lingua nascosta di un quadro dalle sue lingue rivelate.

1. Prior di ogni lingua: la sua quota positiva media sui quadri del train.
2. Esempi di training che imitano la valutazione: le lingue di ogni quadro del train vengono divise
   a caso in rivelate e nascoste, più volte; ogni lingua nascosta è un esempio.
3. Una ST2Head per ogni weight decay del config, valutata sul file dev con la metrica ufficiale; si salva la migliore.

Con st2.image_encoders non vuoto la testa aggiunge anche il termine dell'immagine (feature congelate,
come in ST3); con la lista vuota ST2 non usa immagini.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from data_classes.artemotion import load_annotations, positive_shares
from model_classes.st2_head import ST2Head
from utils import append_results, load_image_features, set_seed, st2_log_loss


def language_priors(train):
    """Lingue (in ordine alfabetico) e logit della loro quota positiva media nel train."""
    totals = train.groupby("language")[["k", "n"]].sum()
    prior = torch.tensor((totals["k"] / totals["n"]).values, dtype=torch.float32)
    return list(totals.index), torch.logit(prior)


def smoothed_logit(p, st2_cfg):
    """Logit della quota di una lingua rivelata, "lisciata" verso 0.5.

    Con 5 annotatori una quota di 1.0 o 0.0 è spesso fortuna: (5p + 1) / (5 + 2) la porta a 6/7 o 1/7.
    Nel file di test c'è solo la quota, non il numero di annotatori, quindi si assume il valore tipico (5).
    """
    n, pseudo = st2_cfg["assumed_annotators"], st2_cfg["pseudo_count"]
    p = torch.as_tensor(p, dtype=torch.float32)
    return torch.logit((n * p + pseudo) / (n + 2 * pseudo))


def build_inputs(items, prior_logit, language_index, st2_cfg):
    """Tensori per la ST2Head da una lista di (quadro, target, {lingua rivelata: quota})."""
    prior_target = torch.zeros(len(items))
    surprises = torch.zeros(len(items), len(language_index))
    revealed = torch.zeros(len(items), len(language_index))
    target = torch.zeros(len(items), dtype=torch.long)
    for i, (_, target_language, shares) in enumerate(items):
        target[i] = language_index[target_language]
        prior_target[i] = prior_logit[target[i]]
        sources = torch.tensor([language_index[lang] for lang in shares])
        revealed[i, sources] = 1.0
        surprises[i, sources] = smoothed_logit(list(shares.values()), st2_cfg) - prior_logit[sources]
    return prior_target, surprises, revealed, target


def training_items(train, splits_per_painting, seed):
    """Esempi che imitano la valutazione: lingue di ogni quadro divise a caso in rivelate e nascoste, più volte.

    Come nel file dev, circa metà delle lingue sono rivelate (sorgenti) e le altre nascoste (target).
    Restituisce gli item (quadro, target, {rivelata: quota}) e i k, n di ogni target.
    """
    rng = np.random.default_rng(seed)
    items, k, n = [], [], []
    for painting, rows in train.groupby("painting"):
        if len(rows) < 2:
            continue
        languages = rows["language"].to_numpy()
        share = dict(zip(languages, rows["k"] / rows["n"]))
        counts = dict(zip(languages, zip(rows["k"], rows["n"])))
        for _ in range(splits_per_painting):
            order = rng.permutation(languages)
            n_revealed = len(order) // 2
            revealed = {lang: share[lang] for lang in order[:n_revealed]}
            for target in order[n_revealed:]:
                items.append((painting, target, revealed))
                k.append(counts[target][0])
                n.append(counts[target][1])
    return items, torch.tensor(k, dtype=torch.float32), torch.tensor(n, dtype=torch.float32)


def phase_items(rows):
    """Item dal file di una fase (st2_test.csv): un item per (quadro, target), con tutte le lingue rivelate del quadro.

    Il regolamento permette di usare tutte le quote rivelate di un quadro, non solo la sorgente della riga:
    per questo la predizione di un (quadro, target) è la stessa per tutte le sue sorgenti.
    """
    revealed = {p: dict(zip(g["source_language"], g["source_p_positive"])) for p, g in rows.groupby("painting")}
    pairs = rows[["painting", "target_language"]].drop_duplicates().reset_index(drop=True)
    return [(p, t, revealed[p]) for p, t in zip(pairs["painting"], pairs["target_language"])], pairs


def painting_images(cfg, phase=None):
    """Dizionario quadro -> image_name, dalle annotazioni e (se c'è) dal file ST3 della fase, che ha la colonna image."""
    mapping = load_annotations(cfg["data"]["root"]).drop_duplicates("painting").set_index("painting")["image_name"].to_dict()
    if phase is not None:
        st3_file = Path(cfg["data"]["root"]) / "phase_inputs" / phase / "st3_test.csv"
        if st3_file.exists():  # i quadri di test non sono nelle annotazioni
            rows = pd.read_csv(st3_file).drop_duplicates("painting")
            mapping.update(zip(rows["painting"], rows["image"]))
    return mapping


def image_inputs(items, image_data):
    """Righe dei quadri degli item nelle feature, (righe, feature); () se ST2 non usa immagini."""
    if image_data is None:
        return ()
    features, image_index, images = image_data
    rows = torch.tensor([image_index[images[painting]] for painting, _, _ in items])
    return rows, features


def train_st2_head(inputs, k, n, n_languages, weight_decay, lr, epochs, device, image_dim=0, image_weight_decay=0.0):
    """Allena una ST2Head su tutti gli esempi insieme (full batch): log loss pesata per numero di annotatori, come la metrica."""
    head = ST2Head(n_languages, image_dim).to(device)
    groups = [
        {"params": [head.pair_weight], "weight_decay": weight_decay},  # 25 x 25 pesi per coppia: vanno regolarizzati
        {"params": [head.bias, head.mean_weight], "weight_decay": 0.0},
    ]
    if image_dim:
        groups.append({"params": [head.image_weight], "weight_decay": image_weight_decay})  # come in ST3
    optimizer = torch.optim.AdamW(groups, lr=lr)
    inputs = [t.to(device) for t in inputs]
    k, n = k.to(device), n.to(device)
    for _ in range(epochs):
        logit = head(*inputs)
        loss = (F.binary_cross_entropy_with_logits(logit, k / n, reduction="none") * n).sum() / n.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return head


@torch.no_grad()
def predict_shares(head, inputs, device):
    """Quota positiva predetta (tra 0 e 1) per ogni item."""
    head.eval()
    return torch.sigmoid(head(*[t.to(device) for t in inputs])).cpu().numpy()


def main():
    """Allena una ST2Head per ogni weight decay del config, la valuta sul file dev e salva la migliore."""
    cfg = yaml.safe_load(open("config/config.yaml"))
    st2 = cfg["st2"]
    set_seed(cfg["training"]["seed"])
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"

    shares = positive_shares(load_annotations(cfg["data"]["root"]))
    train = shares[shares["split"].isin(cfg["data"]["train_splits"])]
    languages, prior_logit = language_priors(train)
    language_index = {lang: i for i, lang in enumerate(languages)}

    image_data = None
    if st2["image_encoders"]:
        features, image_index = load_image_features(cfg["data"]["features_dir"], st2["image_encoders"])
        image_data = (features, image_index, painting_images(cfg, "dev"))
        print(f"immagine: {'+'.join(st2['image_encoders'])} ({features.shape[1]} dimensioni)")
    image_dim = 0 if image_data is None else image_data[0].shape[1]

    items, k, n = training_items(train, st2["splits_per_painting"], cfg["training"]["seed"])
    inputs = (*build_inputs(items, prior_logit, language_index, st2), *image_inputs(items, image_data))
    print(f"esempi di training: {len(items):,} (quadro, target) da {train['painting'].nunique()} quadri")

    # file dev: quadri del val, con le quote dei target dal gold del val
    rows = pd.read_csv(Path(cfg["data"]["root"]) / "phase_inputs" / "dev" / "st2_test.csv")
    dev_items, dev_pairs = phase_items(rows)
    dev_inputs = (*build_inputs(dev_items, prior_logit, language_index, st2), *image_inputs(dev_items, image_data))
    gold = shares[shares["split"] == "val"].rename(columns={"language": "target_language"})
    triples = rows.merge(gold[["painting", "target_language", "k", "n"]], on=["painting", "target_language"])
    assert len(triples) == len(rows), "alcuni target del file dev non hanno il gold"

    def score(p):
        """Metrica ufficiale sul file dev per le predizioni p di ogni (quadro, target)."""
        return st2_log_loss(triples.merge(dev_pairs.assign(p=p), on=["painting", "target_language"]))

    # riferimento: solo prior della lingua target, cioè la testa prima del training (README: 0.88)
    print(f"solo prior della lingua target: log loss {score(torch.sigmoid(dev_inputs[0]).numpy()):.4f}")

    best = None
    for weight_decay in st2["weight_decays"]:
        assert st2["lr"] * weight_decay < 1, "con AdamW lr * weight_decay deve restare sotto 1"
        set_seed(cfg["training"]["seed"])
        head = train_st2_head(inputs, k, n, len(languages), weight_decay, st2["lr"], st2["epochs"], device,
                              image_dim, st2["image_weight_decay"])
        log_loss = score(predict_shares(head, dev_inputs, device))
        print(f"weight_decay={weight_decay}: log loss {log_loss:.4f}")
        append_results(cfg["training"]["results_csv"], {
            "task": "st2", "encoders": "+".join(st2["image_encoders"]), "weight_decay": weight_decay,
            "lr": st2["lr"], "epochs": st2["epochs"],
            "val_log_loss": log_loss,
        })
        if best is None or log_loss < best[0]:
            best = (log_loss, weight_decay, head)

    log_loss, weight_decay, head = best
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "languages": languages, "prior_logit": prior_logit,
                "weight_decay": weight_decay, "image_encoders": st2["image_encoders"], "image_dim": image_dim},
               "checkpoints/st2.pt")
    print(f"migliore: weight_decay={weight_decay}, log loss {log_loss:.4f} -> checkpoints/st2.pt")


if __name__ == "__main__":
    main()
