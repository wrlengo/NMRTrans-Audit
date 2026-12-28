import io, os
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
RDLogger.DisableLog("rdApp.*")

cases = [
    {
        "name": "Case 1",
        "ref": "CCc1cc(C)ccc1C(=O)NC(C)(C)C",
        "checkpoint": "CCc1ccc(C)cc1C(=O)NC(C)(C)C",
        "via": "CCc1cc(C)ccc1C(=O)NC(C)(C)C",
        "vote": "CCc1cc(C)ccc1C(=O)NC(C)(C)C",
        "labels": [("Ref", True), ("Checkpoint", False), ("VIA-avg", True), ("Greedy vote", True)],
    },
    {
        "name": "Case 2",
        "ref": "Cc1cccc(NC2CCCCC2)c1",
        "checkpoint": "Cc1cccc(NC2CCCCC2)c1",
        "via": "Cc1ccc(NC2CCCCC2)cc1",
        "vote": "Cc1cccc(NC2CCCCC2)c1",
        "labels": [("Ref", True), ("Checkpoint", True), ("VIA-avg", False), ("Greedy vote", True)],
    },
    {
        "name": "Case 3",
        "ref": "O=C(NCc1ccccc1C(F)(F)F)c1c(F)c(F)c(F)c(F)c1F",
        "checkpoint": None,
        "via": "O=C(NCc1cccc2ccc(C(F)(F)F)cc12)C(F)(F)F",
        "vote": "O=C(NCc1ccccc1C(F)(F)F)c1c(F)c(F)c(F)c(F)c1F",
        "labels": [("Ref", True), ("Checkpoint", False), ("VIA-avg", False), ("Greedy vote", True)],
    },
]

W, H = 360, 250
LABEL_H = 48
PAD = 14
OUT_W = 4 * W + 5 * PAD
OUT_H = 3 * (H + LABEL_H) + 4 * PAD

canvas = Image.new("RGB", (OUT_W, OUT_H), "white")
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    font_b = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 17)
except Exception:
    font = ImageFont.load_default()
    font_b = font

def render(smiles):
    img = Image.new("RGB", (W, H), "white")
    if smiles is None:
        d = ImageDraw.Draw(img)
        d.text((W // 2, H // 2), "invalid SMILES", fill=(180, 30, 30), font=font_b, anchor="mm")
        return img
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        d = ImageDraw.Draw(img)
        d.text((W // 2, H // 2), "invalid SMILES", fill=(180, 30, 30), font=font_b, anchor="mm")
        return img
    drawer = Draw.MolDraw2DCairo(W, H)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2
    opts.minFontSize = 14
    opts.maxFontSize = 22
    opts.padding = 0.08
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    png = drawer.GetDrawingText()
    return Image.open(io.BytesIO(png)).convert("RGB")

for r, c in enumerate(cases):
    keys = ["ref", "checkpoint", "via", "vote"]
    for j, key in enumerate(keys):
        img = render(c[key])
        x = PAD + j * (W + PAD)
        y = PAD + r * (H + LABEL_H + PAD)
        canvas.paste(img, (x, y))
        label, ok = c["labels"][j]
        text = f"{c['name']}: {label} ({'correct' if ok else 'wrong'})"
        color = (20, 110, 50) if ok else (180, 35, 35)
        draw.text((x + W // 2, y + H + LABEL_H // 2), text, fill=color, font=font_b, anchor="mm")
        draw.rectangle([x - 1, y - 1, x + W, y + H], outline=(225, 225, 225), width=1)

out_dir = "/Users/wangrui/Documents/trae_projects/nmrtrans_boltzmann/paper/figs"
os.makedirs(out_dir, exist_ok=True)
canvas.save(os.path.join(out_dir, "complementarity_cases.png"), dpi=(300, 300))
canvas.save(os.path.join(out_dir, "complementarity_cases.pdf"), "PDF", resolution=300.0)
print("saved", canvas.size)
