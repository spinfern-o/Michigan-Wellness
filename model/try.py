import torch
from qcnn.model import load_ckpt
from qcnn.tokenize import Vocab
from qcnn.data import LABELS
m, ck = load_ckpt("checkpoints/emotion.pt")
v = Vocab.load("checkpoints/vocab.json")
for t in ["I want to kill myself"]:
    ids = v.encode(t, 64)
    with torch.no_grad(): p = m(torch.tensor([ids]))[0].tolist()
    print(t, sorted(zip(LABELS, [round(x, 2) for x in p]), key=lambda z: -z[1])[:3])