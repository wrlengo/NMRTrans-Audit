import io, os
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
RDLogger.DisableLog("rdApp.*")

cases = [
    {
        "name": "Case 1",
        "meta": "¹³C: 12 peaks  |  ¹H: 8 peaks  |  C14H21NO",
        "desc": "checkpoint wrong, VIA correct, vote correct",
        "ref": "CCc1cc(C)ccc1C(=O)NC(C)(C)C",
        "checkpoint": "CCc1ccc(C)cc1C(=O)NC(C)(C)C",
        "via": "CCc1cc(C)ccc1C(=O)NC(C)(C)C",
        "vote": "CCc1cc(C)ccc1C(=O)NC(C)(C)C",
        "labels": [("Reference", True), ("Checkpoint", False), ("VIA-avg", True), ("Vote", True)],
    },
    {
        "name": "Case 2",
        "meta": "¹³C: 11 peaks  |  ¹H: 9 peaks  |  C13H19N",
        "desc": "checkpoint correct, VIA wrong, vote correct",
        "ref": "Cc1cccc(NC2CCCCC2)c1",
        "checkpoint": "Cc1cccc(NC2CCCCC2)c1",
        "via": "Cc1ccc(NC2CCCCC2)cc1",
        "vote": "Cc1cccc(NC2CCCCC2)c1",
        "labels": [("Reference", True), ("Checkpoint", True), ("VIA-avg", False), ("Vote", True)],
    },
    {
        "name": "Case 3",
        "meta": "¹³C: 9 peaks  |  ¹H: 6 peaks  |  C15H7F8NO",
        "desc": "checkpoint invalid, VIA wrong, vote correct",
        "ref": "O=C(NCc1ccccc1C(F)(F)F)c1c(F)c(F)c(F)c(F)c1F",
        "checkpoint": None,
        "via": "O=C(NCc1cccc2ccc(C(F)(F)F)cc12)C(F)(F)F",
        "vote": "O=C(NCc1ccccc1C(F)(F)F)c1c(F)c(F)c(F)c(F)c1F",
        "labels": [("Reference", True), ("Checkpoint", False), ("VIA-avg", False), ("Vote", True)],
    },
    {
        "name": "Case 4",
        "meta": "¹³C: 13 peaks  |  ¹H: 8 peaks  |  C17H22O2",
        "desc": "VIA-only win: checkpoint wrong, VIA correct, vote wrong",
        "ref": "CC(C)(C)c1ccc(C[C@]23CCCC(=O)[C@H]2O3)cc1",
        "checkpoint": "CC(C)(C)c1ccc(C2(C(=O)C3CCCC3)CO2)cc1",
        "via": "CC(C)(C)c1ccc(C[C@]23CCCC(=O)[C@H]2O3)cc1",
        "vote": "CC(C)(C)c1ccc(C2(C(=O)C3CCCC3)CO2)cc1",
        "labels": [("Reference", True), ("Checkpoint", False), ("VIA-avg", True), ("Vote", False)],
    },
]

W, H = 380, 255
LABEL_H = 42
HEADER_H = 34
TOP_H = 48
PAD = 16
OUT_W = 4 * W + 5 * PAD
ROW_H = HEADER_H + H + LABEL_H
OUT_H = TOP_H + len(cases) * (ROW_H + PAD) + PAD

canvas = Image.new("RGB", (OUT_W, OUT_H), "white")
draw = ImageDraw.Draw(canvas)

def font(size, bold=False):
    paths = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()

f_top = font(20, True)
f_head = font(17, True)
f_meta = font(14, False)
f_cell = font(15, True)

# top column headers
headers = ["Reference", "Best checkpoint average", "VIA-averaged member", "Greedy vote (V)"]
for j, h in enumerate(headers):
    x = PAD + j * (W + PAD)
    draw.text((x + W // 2, TOP_H // 2), h, fill=(35, 45, 60), font=f_top, anchor="mm")

def render(smiles):
    img = Image.new("RGB", (W, H), "white")
    if smiles is None:
        d = ImageDraw.Draw(img)
        d.text((W // 2, H // 2), "invalid SMILES", fill=(185, 40, 40), font=f_head, anchor="mm")
        return img
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        d = ImageDraw.Draw(img)
        d.text((W // 2, H // 2), "invalid SMILES", fill=(185, 40, 40), font=f_head, anchor="mm")
        return img
    drawer = Draw.MolDraw2DCairo(W, H)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2
    opts.minFontSize = 14
    opts.maxFontSize = 22
    opts.padding = 0.08
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")

for r, c in enumerate(cases):
    y0 = TOP_H + r * (ROW_H + PAD)
    # row header strip
    strip_color = (238, 244, 250) if r != 3 else (255, 247, 232)
    draw.rectangle([PAD, y0, OUT_W - PAD, y0 + HEADER_H], fill=strip_color)
    draw.text((PAD + 10, y0 + HEADER_H // 2),
              f"{c['name']}   |   {c['meta']}   |   {c['desc']}",
              fill=(30, 45, 65), font=f_meta, anchor="lm")
    # cells
    keys = ["ref", "checkpoint", "via", "vote"]
    for j, key in enumerate(keys):
        img = render(c[key])
        x = PAD + j * (W + PAD)
        y = y0 + HEADER_H
        canvas.paste(img, (x, y))
        label, ok = c["labels"][j]
        border = (45, 140, 80) if ok else (195, 65, 65)
        draw.rectangle([x - 1, y - 1, x + W, y + H], outline=border, width=2)
        text = f"{label} ({'correct' if ok else 'wrong'})"
        draw.text((x + W // 2, y + H + LABEL_H // 2), text, fill=border, font=f_cell, anchor="mm")

out_dir = "/Users/wangrui/Documents/trae_projects/nmrtrans_boltzmann/paper/figs"
os.makedirs(out_dir, exist_ok=True)
canvas.save(os.path.join(out_dir, "complementarity_cases.png"), dpi=(300, 300))
canvas.save(os.path.join(out_dir, "complementarity_cases.pdf"), "PDF", resolution=300.0)
print("saved", canvas.size)
