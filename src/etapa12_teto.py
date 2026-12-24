"""
etapa12_teto.py — ETAPA 12: QUAL É A MELHOR ACURÁCIA POSSÍVEL NA JANELA CRÍTICA?
====================================================================================

Na janela |T - Tc| <= 0.1 o "rótulo verdadeiro" (T < Tc, limite termodinâmico) não é totalmente
visível numa rede finita: uma configuração de 32x32 a T = 2.30 ainda parece ordenada. Logo nenhuma
função de |m| acerta 100% ali. Quanto é o TETO?

Calculamos um "oráculo": o limiar em |m| que MAXIMIZA a acurácia na própria janela do conjunto de
teste. Isso é trapaça de propósito (escolhe o limiar olhando o teste) e por isso é um limite
SUPERIOR para qualquer classificador que só use |m|, como a logística em |m| e, aproximadamente, as redes
densas (Seções 5 e 6). A CNN segue a energia, e o seu teto é outro: o melhor corte possível em energia, que
a razão de Boltzmann mostra ser o melhor classificador de todos. O mesmo oráculo, aplicado à saída das redes,
separa falta de informação de falta de calibração.

Saída: numeros_etapa12.tex (pasta config.TEX)          Uso: python etapa12_teto.py   (segundos)
Não precisa de numba nem de PyTorch: só lê dados/dataset_L*.npz.
"""
import numpy as np
import config as C
from estilo import NumerosTex

num = NumerosTex("etapa12")


def melhor_corte(x, y):
    """Maior acurácia (em %) de um corte x > c, com c escolhido olhando o próprio teste."""
    cortes = np.concatenate([[x.min() - 1], np.unique(x)])
    return 100 * max(((x > c) == y).mean() for c in cortes)


TAG = {16: "a", 32: "b", 64: "c", 128: "d"}
for L in C.LS:
    d = np.load(C.arquivo_dados(L))
    T, cad, m = d["T"], d["cadeia"], np.abs(d["m"])
    sel = (cad == 1) & (np.abs(T - C.TC) <= 0.1)
    y = T[sel] < C.TC
    x = m[sel]
    cortes = np.unique(np.concatenate([[0.0, 1.01], x]))
    acc = np.array([((x > c) == y).mean() for c in cortes])
    k = int(np.argmax(acc))
    print(f"  L={L:4d}: teto oráculo na janela = {100 * acc[k]:.1f}%  (limiar |m| = {cortes[k]:.3f})")
    num[f"Teto{TAG[L]}"] = f"{100 * acc[k]:.1f}"
    if L == 32:
        num["TetoLimiar"] = f"{cortes[k]:.2f}"
        # o mesmo oráculo aplicado à SAÍDA das redes: separa falta de informação de falta de calibração
        for nome, macro in [("cnn", "CorteCNN"), ("mlp100", "CorteMLPcem"), ("mlp2", "CorteMLPdois")]:
            p = np.load(f"{C.DATA}res_{nome}_L{L}.npz")["p"][np.abs(T[cad == 1] - C.TC) <= 0.1]
            num[macro] = f"{melhor_corte(p, y):.1f}"
    # oráculo em ENERGIA: p(s|T) só depende de E(s), então o melhor classificador possível é um limiar em e
    num[f"TetoE{TAG[L]}"] = f"{melhor_corte(-d['e'][sel], y):.1f}"
    print(f"          teto em energia = {num.d[f'TetoE{TAG[L]}']}%")
num.gravar()
