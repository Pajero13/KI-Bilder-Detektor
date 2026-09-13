import argparse
import torch
from engine import lade_modell, erstelle_transform, waehle_bild, waehle_ordner, klassifiziere, klassifiziere_ordner

MODELL_NAME = "convnext_tiny.in12k_ft_in1k_384"
NUM_CLASSES = 2
KLASSEN_NAMEN = {0: "ai", 1: "real"}
CHECKPOINT_PFAD = r"C:\Users\Andrin\Documents\Maturaarbeit_W11WS16\parktisches_Experiment\Detektor\Modelle\bestes_modell.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_argumente():
    parser = argparse.ArgumentParser(description="KI-Bild-Erkennung mit dem Flux-trainierten Modell")
    parser.add_argument("--bild", default=None, help="Pfad zu einem einzelnen Bild")
    parser.add_argument("--ordner", default=None, help="Pfad zu einem Ordner mit mehreren Bildern")
    parser.add_argument("--erwartet", choices=["ai", "real"], default=None,
                         help="Nur bei --ordner: erwartete Klasse aller Bilder, für Trefferquote")
    return parser.parse_args()


def verarbeite_einzelbild(model, transform, bild_pfad):
    klasse, konfidenz = klassifiziere(model, transform, bild_pfad, KLASSEN_NAMEN, DEVICE)
    print(f"\nBild: {bild_pfad}")
    print(f"Vorhersage: {klasse}")
    print(f"Konfidenz: {konfidenz:.2%}")


def verarbeite_ordner(model, transform, ordner_pfad, erwartet):
    ergebnisse = klassifiziere_ordner(model, transform, ordner_pfad, KLASSEN_NAMEN, DEVICE)

    treffer = 0
    for name, klasse, konfidenz in ergebnisse:
        markierung = ""
        if erwartet:
            korrekt = klasse == erwartet
            treffer += int(korrekt)
            markierung = " [richtig]" if korrekt else " [FALSCH]"
        print(f"{name}: {klasse} ({konfidenz:.2%}){markierung}")

    print(f"\nGesamt: {len(ergebnisse)} Bilder")
    if erwartet:
        print(f"Trefferquote: {treffer}/{len(ergebnisse)} ({treffer/len(ergebnisse):.2%})")


if __name__ == "__main__":
    args = parse_argumente()

    model = lade_modell(MODELL_NAME, CHECKPOINT_PFAD, NUM_CLASSES, DEVICE)
    transform = erstelle_transform(model)

    if args.ordner:
        verarbeite_ordner(model, transform, args.ordner, args.erwartet)
    elif args.bild:
        verarbeite_einzelbild(model, transform, args.bild)
    else:
        # Fallback: Dialog für Einzelbild-Auswahl (bisheriges Standardverhalten)
        bild_pfad = waehle_bild()
        if not bild_pfad:
            print("Kein Bild ausgewählt.")
        else:
            verarbeite_einzelbild(model, transform, bild_pfad)