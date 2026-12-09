"""
Nettoyage du dataset d'images de déchets (issu de 2_Data_Processing.ipynb).

Étapes :
    1. Filtrage des images corrompues   -> <DATA_DIR>/cleaned/<classe>
    2. Suppression des doublons         -> <DATA_DIR>/deduplicated/<classe>
    3. Contrôle des tailles et des modes couleur (avec resize / conversion RGB optionnels)

Les chemins sont lus depuis le fichier .env (DATA_PATH, DATA_DIR).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
load_dotenv()

DATA_PATH = Path(os.getenv("DATA_PATH", "data/raw"))
DATA_DIR = Path(os.getenv("DATA_DIR", "data/processed"))

CLEAN_DIR = DATA_DIR / "cleaned"
DEDUP_DIR = DATA_DIR / "deduplicated"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


# --------------------------------------------------------------------------- #
# 1. Images corrompues
# --------------------------------------------------------------------------- #
def is_valid_image(path: Path) -> bool:
    """Retourne True si l'image peut être ouverte et passe `Image.verify()`."""
    try:
        with Image.open(path) as img:
            img.verify()  # lève une exception si l'image est corrompue
        return True
    except (UnidentifiedImageError, OSError, SyntaxError):
        return False


def filter_corrupted_images(
    data_path: Path = DATA_PATH,
    clean_dir: Path = CLEAN_DIR,
    classes: list[str] = CLASSES,
) -> int:
    """Copie les images valides de `data_path/<classe>` vers `clean_dir/<classe>`."""
    n_valid_total, n_corrupted_total = 0, 0

    for category in classes:
        folder = data_path / category

        category_dir = clean_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        n_valid, n_corrupted = 0, 0

        if not folder.exists():
            print(f"[WARN] Le dossier {folder} n'existe pas, catégorie ignorée.")
            continue

        for img_path in sorted(folder.iterdir()):
            if not img_path.is_file():
                continue

            if is_valid_image(img_path):
                shutil.copy2(img_path, category_dir / img_path.name)
                n_valid += 1
                n_valid_total += 1

            else:
                print(f"[WARN] Image corrompue ignorée : {img_path}")
                n_corrupted += 1
                n_corrupted_total += 1

        print(f"Images valides dans {category_dir} : {n_valid}")

    print(
        f"Images valides copiées : {n_valid_total} "
        f"({n_corrupted_total} corrompue(s) ignorée(s))"
    )
    return n_valid_total


def remove_clean_dir(clean_dir: Path = CLEAN_DIR) -> None:
    """Supprime le dossier intermédiaire `cleaned` une fois la déduplication terminée."""
    if clean_dir.exists() and clean_dir.is_dir():
        shutil.rmtree(clean_dir)
        print(f"Dossier intermédiaire supprimé : {clean_dir}")


# --------------------------------------------------------------------------- #
# 2. Doublons
# --------------------------------------------------------------------------- #
def image_hash(path: Path) -> str:
    """Hash MD5 du contenu pixel de l'image."""
    with Image.open(path) as img:
        return hashlib.md5(img.tobytes()).hexdigest()


def deduplicate_images(
    clean_dir: Path = CLEAN_DIR,
    dedup_dir: Path = DEDUP_DIR,
    classes: list[str] = CLASSES,
) -> int:
    """Copie dans `dedup_dir/<classe>` une seule image par hash.

    Les hashs sont calculés pour toutes les catégories puis regroupés dans un
    DataFrame, afin de détecter aussi les doublons *entre* catégories. L'ordre de
    `classes` fait foi : la première occurrence est conservée (ex. 'glass' avant
    'plastic' pour les bouteilles en verre).
    """
    # 1) Hash de chaque image, catégorie par catégorie (même procédé que le nettoyage)
    records = []
    for category in classes:
        category_path = clean_dir / category

        if not category_path.exists():
            print(f"[WARN] Le dossier {category_path} n'existe pas, catégorie ignorée.")
            continue

        for img_path in sorted(category_path.iterdir()):
            if not img_path.is_file():
                continue
            records.append(
                {
                    "category": category,
                    "image_name": img_path.name,
                    "hash": image_hash(img_path),
                }
            )

    df = pd.DataFrame(records, columns=["category", "image_name", "hash"])

    # 2) Doublons : on garde la première occurrence de chaque hash
    is_duplicate = df.duplicated(subset="hash", keep="first")
    df_unique = df[~is_duplicate]
    df_duplicates = df[is_duplicate]

    if not df_duplicates.empty:
        kept_by_hash = df_unique.set_index("hash")
        print(f"{len(df_duplicates)} doublon(s) identifié(s) et ignoré(s) :")
        for row in df_duplicates.itertuples():
            kept = kept_by_hash.loc[row.hash]
            print(
                f"  - {row.category}/{row.image_name}  "
                f"(identique à {kept.category}/{kept.image_name})"
            )

    # 3) Copie des images uniques en conservant les sous-dossiers par catégorie
    for category in classes:
        category_dir = dedup_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        df_category = df_unique[df_unique.category == category]
        for img_name in df_category.image_name:
            shutil.copy2(clean_dir / category / img_name, category_dir / img_name)

        print(f"Images uniques dans {category_dir} : {len(df_category)}")

    print(f"Images uniques copiées dans '{dedup_dir}' : {len(df_unique)}")
    return len(df_unique)


# --------------------------------------------------------------------------- #
# 3. Tailles et modes couleur
# --------------------------------------------------------------------------- #
def check_and_normalize_images(
    folder: Path = DEDUP_DIR,
    classes: list[str] = CLASSES,
    size: tuple[int, int] | None = None,
    force_rgb: bool = False,
) -> pd.DataFrame:
    """Affiche la distribution des tailles et des modes couleur de `folder/<classe>`.

    Si `size` est fourni, redimensionne les images ; si `force_rgb`, convertit en RGB.
    Les modifications sont faites en place, en conservant les sous-dossiers par catégorie.
    Retourne un DataFrame (category, image_name, width, height, mode) décrivant les
    images *avant* modification.
    """
    records = []
    for category in classes:
        category_path = folder / category

        if not category_path.exists():
            print(f"[WARN] Le dossier {category_path} n'existe pas, catégorie ignorée.")
            continue

        n_modified = 0
        for img_path in sorted(category_path.iterdir()):
            if not img_path.is_file():
                continue

            with Image.open(img_path) as img:
                records.append(
                    {
                        "category": category,
                        "image_name": img_path.name,
                        "width": img.size[0],
                        "height": img.size[1],
                        "mode": img.mode,
                    }
                )

                out, changed = img, False
                if force_rgb and img.mode != "RGB":
                    out, changed = out.convert("RGB"), True
                if size is not None and out.size != size:
                    out, changed = out.resize(size), True

            if changed:
                out.save(img_path)
                n_modified += 1

        if n_modified:
            print(f"Images modifiées dans {category_path} : {n_modified}")

    df = pd.DataFrame(
        records, columns=["category", "image_name", "width", "height", "mode"]
    )

    print("\nDistribution des tailles (largeur, hauteur) :")
    sizes = df.groupby(["width", "height"]).size().sort_values(ascending=False)
    for (width, height), n in sizes.items():
        print(f"  ({width}, {height}) : {n}")

    print("Distribution des modes couleur :")
    for mode, n in df["mode"].value_counts().items():
        print(f"  {mode} : {n}")

    print("Nombre de tailles / modes différents par catégorie :")
    summary = df.groupby("category").agg(
        n_images=("image_name", "size"),
        n_sizes=(
            "width",
            lambda s: df.loc[s.index, ["width", "height"]].drop_duplicates().shape[0],
        ),
        n_modes=("mode", "nunique"),
    )
    print(summary.reindex([c for c in classes if c in summary.index]).to_string())

    if len(sizes) > 1 and size is None:
        print("[INFO] Plusieurs tailles détectées : utiliser --resize W H si besoin.")
    if (set(df["mode"]) - {"RGB"}) and not force_rgb:
        print("[INFO] Modes non RGB détectés : utiliser --force-rgb si besoin.")

    return df


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Nettoyage du dataset d'images.")
    parser.add_argument(
        "--resize",
        nargs=2,
        type=int,
        metavar=("W", "H"),
        help="Redimensionne les images (ex. --resize 224 224).",
    )
    parser.add_argument(
        "--force-rgb", action="store_true", help="Convertit toutes les images en RGB."
    )
    parser.add_argument(
        "--remove-source",
        action="store_true",
        help="Supprime le dossier 'deduplicated' après la copie.",
    )
    args = parser.parse_args()

    filter_corrupted_images()

    deduplicate_images()

    if args.remove_source:
        remove_clean_dir()

    check_and_normalize_images(
        size=tuple(args.resize) if args.resize else None,
        force_rgb=args.force_rgb,
    )


if __name__ == "__main__":
    main()
