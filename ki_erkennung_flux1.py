import argparse
import torch
from engine import lade_modell, erstelle_transform, waehle_bild, klassifiziere

# Feste Einstellungen für dieses Modell
MODELL_NAME = "convnext_tiny.in12k_ft_in1k_384"
NUM_CLASSES = 2
KLASSEN_NAMEN = {0: "ai", 1: "real"}
CHECKPOINT_PFAD = r"C:\Pfad\zu\bestes_modell.pt"  # <- anpassen

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_argumente():
    parser = argparse.ArgumentParser(description="KI-Bild-Erkennung mit dem Flux-trainierten Modell")
    parser.add_argument("--bild", default=None, help="Pfad zu einem Bild (optional, sonst öffnet sich ein Auswahldialog)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_argumente()

    model = lade_modell(MODELL_NAME, CHECKPOINT_PFAD, NUM_CLASSES, DEVICE)
    transform = erstelle_transform(model)

    bild_pfad = args.bild if args.bild else waehle_bild()

    if not bild_pfad:
        print("Kein Bild ausgewählt.")
    else:
        klasse, konfidenz = klassifiziere(model, transform, bild_pfad, KLASSEN_NAMEN, DEVICE)
        print(f"\nBild: {bild_pfad}")
        print(f"Vorhersage: {klasse}")
        print(f"Konfidenz: {konfidenz:.2%}")