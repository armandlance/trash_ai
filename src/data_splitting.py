"""
Séparation du dataset en train / test / valid (issu de 2_Data_Processing.ipynb).

Répartition stratifiée par catégorie de déchets : 70 % train / 20 % test / 10 % valid.
Lit les images de <DATA_DIR>/deduplicated/<classe> (produit par data_cleaning.py)
et crée <DATA_DIR>/train/<classe>, <DATA_DIR>/test/<classe> et <DATA_DIR>/valid/<classe>.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from data_cleaning import CLASSES, DATA_DIR, DEDUP_DIR

SEED = 42
TRAIN_FRAC = 0.7  # 70 % du total
TEST_FRAC_OF_REST = (
    2 / 3
)  # 2/3 des 30 % restants = 20 % du total (le reste = 10 % valid)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# --------------------------------------------------------------------------- #
# 1. Séparation
# --------------------------------------------------------------------------- #
def split_dataset(
    source_dir: Path = DEDUP_DIR,
    classes: list[str] = CLASSES,
    seed: int = SEED,
) -> pd.DataFrame:
    """Retourne un DataFrame (category, image_name, split) avec split ∈ {train, test, valid}.

    La séparation est faite catégorie par catégorie, pour que chaque ensemble
    garde la même proportion de classes.
    """
    parts = []

    for category in classes:
        category_path = source_dir / category

        if not category_path.exists():
            print(f"[WARN] Le dossier {category_path} n'existe pas, catégorie ignorée.")
            continue

        df_category = pd.DataFrame(
            {
                "category": category,
                "image_name": sorted(
                    p.name
                    for p in category_path.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                ),
            }
        )

        train = df_category.sample(frac=TRAIN_FRAC, random_state=seed)
        rest = df_category.drop(train.index)
        test = rest.sample(frac=TEST_FRAC_OF_REST, random_state=seed)
        valid = rest.drop(test.index)

        parts.extend(
            [
                train.assign(split="train"),
                test.assign(split="test"),
                valid.assign(split="valid"),
            ]
        )

        if not parts:
            raise ValueError("Aucune image trouvée pour effectuer le découpage.")

    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# 2. Vérification de la répartition
# --------------------------------------------------------------------------- #
def check_distribution(df_splits: pd.DataFrame, classes: list[str] = CLASSES) -> None:
    """Affiche, pour chaque ensemble, la part de chaque catégorie (en %)."""
    for split in ["train", "test", "valid"]:
        df_split = df_splits[df_splits.split == split]
        print(
            f"\nRépartition par catégorie dans l'ensemble {split} ({len(df_split)} images) :"
        )
        for category in classes:
            count = (df_split.category == category).sum()
            pct = round(count / len(df_split) * 100, 2) if len(df_split) else 0.0
            print(f"  {category}: {pct}%")


# --------------------------------------------------------------------------- #
# 3. Copie dans train / test / valid, avec sous-dossiers par catégorie
# --------------------------------------------------------------------------- #
def copy_splits(
    df_splits: pd.DataFrame,
    source_dir: Path = DEDUP_DIR,
    output_dir: Path = DATA_DIR,
    classes: list[str] = CLASSES,
) -> None:
    """Copie les images dans <output_dir>/<train|test|valid>/<classe>."""
    for split in ["train", "test", "valid"]:
        for category in classes:
            target = output_dir / split / category
            target.mkdir(parents=True, exist_ok=True)

            df_target = df_splits[
                (df_splits.split == split) & (df_splits.category == category)
            ]
            for img_name in df_target.image_name:
                shutil.copy2(source_dir / category / img_name, target / img_name)

            print(f"Images dans {target} : {len(df_target)}")


def remove_source_dir(source_dir: Path = DEDUP_DIR) -> None:
    """Supprime le dossier `deduplicated` une fois la copie terminée."""
    if source_dir.exists() and source_dir.is_dir():
        shutil.rmtree(source_dir)
        print(f"Dossier intermédiaire supprimé : {source_dir}")


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Séparation train / test / valid.")
    parser.add_argument(
        "--remove-source",
        action="store_true",
        help="Supprime le dossier 'deduplicated' après la copie.",
    )
    args = parser.parse_args()

    if not DEDUP_DIR.exists():
        raise SystemExit(
            f"Dossier introuvable : {DEDUP_DIR}. Lancez d'abord data_cleaning.py."
        )

    df_splits = split_dataset()
    check_distribution(df_splits)
    print()
    copy_splits(df_splits)

    if args.remove_source:
        remove_source_dir()


if __name__ == "__main__":
    main()
