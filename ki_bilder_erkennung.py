import argparse
from pathlib import Path

import torch
from engine import lade_modell, erstelle_transform, klassifiziere_ordner

MODELL_NAME = "convnext_tiny.in12k_ft_in1k_384"
NUM_CLASSES = 2
KLASSEN_NAMEN = {0: "ai", 1: "real"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Modell- und Bildordner liegen standardmässig neben dieser Python-Datei.
BASIS_ORDNER = Path(__file__).resolve().parent
MODELLE_ORDNER = BASIS_ORDNER / "Modelle"
BILDER_ORDNER = BASIS_ORDNER / "Bilder"
STANDARD_MODELL = "P2_alle_modelle.pt"


def parse_argumente():
    parser = argparse.ArgumentParser(
        description="KI-Bild-Erkennung mit einem trainierten Modell"
    )
    parser.add_argument(
        "--modelle",
        type=Path,
        default=None,
        help="Pfad zu einem Ordner mit trainierten .pt-Modellen",
    )
    parser.add_argument(
        "--bilder",
        type=Path,
        default=None,
        help="Pfad zu einem Ordner mit den zu klassifizierenden Bildern",
    )
    return parser.parse_args()


def waehle_checkpoint(modelle_ordner, standard_abfragen=True):
    if not modelle_ordner.is_dir():
        raise FileNotFoundError(
            f"Der Modellordner wurde nicht gefunden: {modelle_ordner}"
        )

    if standard_abfragen:
        antworten_ja = ("ja", "j", "yes", "y")
        antworten_nein = ("nein", "n", "no")

        while True:
            antwort = input("Standardmässiges Modell laden? (ja/nein): ").strip().lower()
            if antwort in antworten_ja:
                checkpoint_pfad = modelle_ordner / STANDARD_MODELL
                if not checkpoint_pfad.is_file():
                    raise FileNotFoundError(
                        f"Das Standardmodell wurde nicht gefunden: {checkpoint_pfad}"
                    )
                return checkpoint_pfad
            if antwort in antworten_nein:
                break
            print("Bitte mit ja/nein (oder y/n) antworten.")

    modelle = sorted(modelle_ordner.glob("*.pt"))
    if not modelle:
        raise FileNotFoundError(
            f"Keine .pt-Modelle im Ordner '{modelle_ordner}' gefunden."
        )

    print("\nVerfügbare Modelle:")
    for nummer, modell_pfad in enumerate(modelle, start=1):
        print(f"{modell_pfad.stem} ({nummer})")

    while True:
        auswahl = input("Modellnummer eingeben: ").strip()
        try:
            nummer = int(auswahl)
            if 1 <= nummer <= len(modelle):
                return modelle[nummer - 1]
        except ValueError:
            pass
        print(f"Bitte eine Zahl zwischen 1 und {len(modelle)} eingeben.")


def verarbeite_bilder(model, transform, bilder_ordner):
    if not bilder_ordner.is_dir():
        raise FileNotFoundError(f"Der Bilderordner wurde nicht gefunden: {bilder_ordner}")

    ergebnisse = klassifiziere_ordner(
        model, transform, str(bilder_ordner), KLASSEN_NAMEN, DEVICE
    )

    if not ergebnisse:
        print(f"Keine unterstützten Bilder im Ordner '{bilder_ordner}' gefunden.")
        return

    for name, klasse, konfidenz in ergebnisse:
        print(f"{name}: {klasse} ({konfidenz:.2%})")

    print(f"\nGesamt: {len(ergebnisse)} Bilder")


if __name__ == "__main__":
    args = parse_argumente()

    # Ein über --modelle angegebener Ordner ersetzt den Standard-Modellordner.
    modelle_ordner = args.modelle if args.modelle is not None else MODELLE_ORDNER
    bilder_ordner = args.bilder if args.bilder is not None else BILDER_ORDNER

    # Bei --modelle wird die Standardmodell-Abfrage übersprungen.
    checkpoint_pfad = waehle_checkpoint(
        modelle_ordner,
        standard_abfragen=args.modelle is None,
    )
    print(f"\nLade Modell: {checkpoint_pfad.name}")

    model = lade_modell(MODELL_NAME, str(checkpoint_pfad), NUM_CLASSES, DEVICE)
    transform = erstelle_transform(model)

    verarbeite_bilder(model, transform, bilder_ordner)
