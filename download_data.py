"""Scarica (o aggiorna) il repository ufficiale di ArtEmotion-28 in dataset/ e ne verifica l'integrità."""
import os
import runpy
import subprocess
from pathlib import Path

REPO_URL = "https://github.com/artemotion-28/artemotion-28.git"
DEST = Path("dataset/artemotion-28")


def download():
    """Clona il repository del task in dataset/, oppure lo aggiorna con git pull se esiste già."""
    if DEST.exists():
        # il 10 e il 17 gennaio arrivano i file di test: basta rilanciare lo script
        subprocess.run(["git", "-C", str(DEST), "pull"], check=True)
    else:
        DEST.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(DEST)], check=True)


def verify():
    """Esegue i controlli ufficiali di verify_dataset.py, correggendo i percorsi delle immagini su Windows."""
    # verify_dataset.py confronta "a/b.jpg" (CSV) con "a\b.jpg" (os.path su Windows)
    # e segna tutte le immagini come mancanti: normalizziamo i separatori
    relpath = os.path.relpath
    os.path.relpath = lambda *a: relpath(*a).replace(os.sep, "/")
    os.chdir(DEST)  # lo script ufficiale usa percorsi relativi alla root del repo del task
    runpy.run_path("scripts/verify_dataset.py", run_name="__main__")


if __name__ == "__main__":
    download()
    verify()