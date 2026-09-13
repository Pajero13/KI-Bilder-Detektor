import tkinter as tk
from tkinter import filedialog
import torch
import timm
from PIL import Image
from torchvision import transforms
from pathlib import Path
from tkinter import filedialog


def lade_modell(modell_name, checkpoint_pfad, num_classes, device):
    model = timm.create_model(modell_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_pfad, map_location=device))
    model.to(device)
    model.eval()
    return model


def erstelle_transform(model):
    data_config = timm.data.resolve_model_data_config(model)
    mean, std = data_config["mean"], data_config["std"]
    input_groesse = data_config["input_size"][-2:]  # z.B. (384, 384), passt sich automatisch an
    return transforms.Compose([
        transforms.Resize(input_groesse),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def waehle_bild():
    root = tk.Tk()
    root.withdraw()
    return filedialog.askopenfilename(
        title="Bild auswählen",
        filetypes=[("Bilddateien", "*.png *.jpg *.jpeg")]
    )

def waehle_ordner():
    root = tk.Tk()
    root.withdraw()
    return filedialog.askdirectory(title="Ordner mit Testbildern auswählen")


def klassifiziere(model, transform, bild_pfad, klassen_namen, device):
    bild = Image.open(bild_pfad).convert("RGB")
    tensor = transform(bild).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        wahrscheinlichkeiten = torch.softmax(output, dim=1)[0]
        vorhersage = wahrscheinlichkeiten.argmax().item()

    return klassen_namen[vorhersage], wahrscheinlichkeiten[vorhersage].item()

def klassifiziere_ordner(model, transform, ordner_pfad, klassen_namen, device):
    ergebnisse = []
    for pfad in Path(ordner_pfad).glob("*"):
        if pfad.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        klasse, konfidenz = klassifiziere(model, transform, str(pfad), klassen_namen, device)
        ergebnisse.append((pfad.name, klasse, konfidenz))
    return ergebnisse