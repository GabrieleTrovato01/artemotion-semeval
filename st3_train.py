"""ST3: allena la testa con pesi per lingua sulle feature delle immagini, sceglie il weight decay sul val e salva il modello."""
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from data_classes.artemotion import load_annotations, positive_shares
from model_classes.st3_head import ST3Head
from utils import append_results, cultural_contrast, load_image_features, set_seed, st3_log_loss


def to_tensors(shares, image_index, language_index):
    """Converte le coppie (quadro, lingua, k, n) in tensori: riga dell'immagine, indice della lingua, k, n."""
    image = torch.tensor(shares["image_name"].map(image_index).values)
    language = torch.tensor(shares["language"].map(language_index).values)
    k = torch.tensor(shares["k"].values, dtype=torch.float32)
    n = torch.tensor(shares["n"].values, dtype=torch.float32)
    return image, language, k, n


def train_head(features, image, language, k, n, prior_logit, weight_decay, lr, epochs, device, hidden=0):
    """Allena una ST3Head su tutte le coppie insieme (full batch: sono poche) e la restituisce.

    Il bias parte dal prior di ogni lingua, quindi il training impara solo quanto aggiunge l'immagine.
    """
    head = ST3Head(len(prior_logit), features.shape[1], hidden).to(device)
    with torch.no_grad():
        head.bias.weight.copy_(prior_logit.unsqueeze(1))
    optimizer = torch.optim.AdamW([
        {"params": [p for name, p in head.named_parameters() if not name.startswith("bias")],
         "weight_decay": weight_decay},  # regolarizza i pesi dell'immagine (e dell'MLP, se c'è)
        {"params": head.bias.parameters(), "weight_decay": 0.0},              # il prior della lingua resta libero
    ], lr=lr)
    x, language, k, n = features[image].to(device), language.to(device), k.to(device), n.to(device)
    for _ in range(epochs):
        logit = head(x, language)
        # BCE con target k/n pesata per n = la log loss sugli annotatori, cioè la metrica di valutazione
        loss = (F.binary_cross_entropy_with_logits(logit, k / n, reduction="none") * n).sum() / n.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return head


@torch.no_grad()
def predict(head, features, image, language, device):
    """Restituisce la quota positiva predetta (tra 0 e 1) per ogni coppia."""
    head.eval()
    return torch.sigmoid(head(features[image].to(device), language.to(device))).cpu().numpy()


def main():
    """Allena una testa per ogni weight decay del config, la valuta sul val e salva la migliore."""
    cfg = yaml.safe_load(open("config/config.yaml"))
    st3 = cfg["st3"]
    set_seed(cfg["training"]["seed"])
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"

    shares = positive_shares(load_annotations(cfg["data"]["root"]))
    train = shares[shares["split"].isin(cfg["data"]["train_splits"])]
    val = shares[shares["split"] == "val"].copy()
    ## caricare le feature e numerare le lingue
    features, image_index = load_image_features(cfg["data"]["features_dir"], st3["encoders"])
    languages = sorted(train["language"].unique())
    language_index = {lang: i for i, lang in enumerate(languages)}
    assert val["language"].isin(languages).all()

    # riferimento senza immagini (solo prior della lingua): sul val deve dare 0.364 / 0.868 come nella pagina ufficiale
    prior = train.groupby("language")["k"].sum() / train.groupby("language")["n"].sum()
    val["p"] = val["language"].map(prior)
    print(f"solo prior della lingua: contrast {cultural_contrast(val):.4f} | log loss {st3_log_loss(val):.4f}")

    prior_logit = torch.logit(torch.tensor(prior[languages].values, dtype=torch.float32))
    train_tensors = to_tensors(train, image_index, language_index)
    val_image, val_language, _, _ = to_tensors(val, image_index, language_index)

    # shortcut: in fase Evaluation (train_splits con val) i punteggi sul val non valgono: usa un solo weight decay
    best = None
    for weight_decay in st3["weight_decays"]:
        assert st3["lr"] * weight_decay < 1, "con AdamW lr * weight_decay deve restare sotto 1, altrimenti i pesi divergono"
        set_seed(cfg["training"]["seed"])
        head = train_head(features, *train_tensors, prior_logit, weight_decay, st3["lr"], st3["epochs"], device,
                          st3["hidden"])
        val["p"] = predict(head, features, val_image, val_language, device)
        contrast, log_loss = cultural_contrast(val), st3_log_loss(val)
        print(f"weight_decay={weight_decay}: contrast {contrast:.4f} | log loss {log_loss:.4f}")
        append_results(cfg["training"]["results_csv"], {
            "task": "st3", "encoders": "+".join(st3["encoders"]), "hidden": st3["hidden"], "weight_decay": weight_decay,
            "lr": st3["lr"], "epochs": st3["epochs"], "val_contrast": contrast, "val_log_loss": log_loss,
        })
        if best is None or contrast > best[0]:
            best = (contrast, weight_decay, head)

    contrast, weight_decay, head = best
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "languages": languages, "encoders": st3["encoders"],
                "weight_decay": weight_decay, "hidden": st3["hidden"]}, "checkpoints/st3.pt")
    print(f"migliore: weight_decay={weight_decay}, contrast {contrast:.4f} -> checkpoints/st3.pt")

if __name__ == "__main__":
    main()