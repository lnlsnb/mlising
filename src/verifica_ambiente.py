"""
verifica_ambiente.py — confere se o ambiente Python tem tudo o que o projeto precisa
===================================================================================

Uso:  python verifica_ambiente.py
Saída esperada: uma linha "OK" por pacote, as versões, e um mini-treino de PyTorch e de scikit-learn
(alguns segundos). Se algo falhar, a mensagem diz o comando de instalação.
"""
import sys
import time
import importlib

PACOTES = {
    "numpy": "mamba install -c conda-forge numpy",
    "scipy": "mamba install -c conda-forge scipy",
    "numba": "mamba install -c conda-forge numba",
    "matplotlib": "mamba install -c conda-forge matplotlib",
    "sklearn": "mamba install -c conda-forge scikit-learn",
    "torch": "pip install torch --index-url https://download.pytorch.org/whl/cpu",
}

print(f"Python {sys.version.split()[0]}  em  {sys.executable}")
falhou = False
for nome, cmd in PACOTES.items():
    try:
        m = importlib.import_module(nome)
        print(f"  OK  {nome:11s} {getattr(m, '__version__', '?')}")
    except ImportError:
        falhou = True
        print(f"  FALTA {nome:9s} -> instale com:  {cmd}")
if falhou:
    sys.exit(1)

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from numba import njit

print(f"  PyTorch: {torch.get_num_threads()} threads de CPU; GPU (CUDA) disponível: {torch.cuda.is_available()}")


@njit(cache=True)
def soma(n):
    s = 0.0
    for i in range(n):
        s += i
    return s


t0 = time.time(); soma(10); print(f"  numba compila e roda: {time.time() - t0:.2f} s")

rng = np.random.default_rng(0)
X = rng.choice([-1.0, 1.0], size=(400, 64)); X[:200] = 1.0          # 200 "ordenadas", 200 aleatórias
y = np.r_[np.ones(200), np.zeros(200)]
print(f"  scikit-learn: acurácia de treino de um teste trivial = {LogisticRegression().fit(X, y).score(X, y):.2f}")

modelo = torch.nn.Sequential(torch.nn.Linear(64, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
opt = torch.optim.Adam(modelo.parameters(), lr=1e-2)
Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
for _ in range(200):
    opt.zero_grad()
    perda = torch.nn.functional.binary_cross_entropy_with_logits(modelo(Xt).squeeze(1), yt)
    perda.backward()
    opt.step()
print(f"  PyTorch: perda final de um mini-treino = {perda.item():.4f} (deve ser < 0.05)")
print("Ambiente pronto.")
