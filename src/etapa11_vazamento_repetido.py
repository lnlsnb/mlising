"""
etapa11_vazamento_repetido.py — ETAPA 11: O VAZAMENTO COM BARRA DE ERRO
=============================================================================

A etapa 6 mediu o efeito do vazamento com UM par de cadeias de Metropolis. Perto de Tc essas
cadeias têm tau ~ 170 varreduras, então UM par carrega pouquíssima informação independente: o "62% -> 91%"
podia ser sorte. Aqui repetimos o experimento inteiro com config.PARES_VAZAMENTO pares de cadeias
(sementes diferentes) e reportamos média e desvio padrão entre pares.

Protocolos (idênticos aos da etapa 6):
  ingênuo  : divisão aleatória 80/20 das configurações da cadeia A;
  honesto  : treino do mesmo tamanho tirado da cadeia A, teste = cadeia B (independente).

Saídas: numeros_etapa11.tex (pasta config.TEX) (macros VazXXXTxt usadas no resumo e na Seção 9)
        dados/vazamento/par<k>.npz (cache por par)
Uso:    python etapa11_vazamento_repetido.py            (~2-3 min por par em L = 32)
        python etapa11_vazamento_repetido.py --pares 3  (teste rápido)
"""
import os
import argparse
import numpy as np
from scipy.stats import ttest_1samp
from sklearn.model_selection import train_test_split
import config as C
import ising_mc as mc
import dados as D
from etapa6_vazamento import L, N_CONSEC, modelos, entrada
from estilo import NumerosTex

PASTA = f"{C.DATA}vazamento/"
TAG = {"k-NN ($k=5$)": "KNN", "Floresta aleatória": "RF", "Reg. logística em $|m|$": "Absm"}


def um_par(k):
    arq = f"{PASTA}par{k}.npz"
    if os.path.exists(arq):
        return dict(np.load(arq))
    S, T, cad = [], [], []
    for j, t in enumerate(C.TEMPS):
        for c in (0, 1):
            x = mc.cadeia_metropolis(L, t, N_CONSEC, n_term=2000, seed=100000 * (k + 1) + 10 * j + c)
            S.append(x); T.append(np.full(N_CONSEC, t)); cad.append(np.full(N_CONSEC, c))
    S, T, cad = np.concatenate(S), np.concatenate(T), np.concatenate(cad)
    y = (T < C.TC).astype(int)
    A = cad == 0
    itr, ite = train_test_split(np.where(A)[0], test_size=0.2, random_state=k)
    rng = np.random.default_rng(k)
    itr_h = rng.choice(np.where(A)[0], size=len(itr), replace=False)
    ite_h = np.where(~A)[0]
    out = {}
    for nome, f in modelos().items():
        for prot, (a, b) in {"aleat": (itr, ite), "cadeia": (itr_h, ite_h)}.items():
            yhat = f().fit(entrada(nome, S[a]), y[a]).predict(entrada(nome, S[b]))
            out[f"{TAG[nome]}_{prot}"] = np.array(D.acuracias(T[b], y[b], yhat))
    os.makedirs(PASTA, exist_ok=True)
    np.savez(arq, **out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pares", type=int, default=C.PARES_VAZAMENTO)
    a = ap.parse_args()
    R = []
    for k in range(a.pares):
        R.append(um_par(k))
        print(f"  par {k}: " + "  ".join(f"{c}={100 * v[2]:.0f}" for c, v in R[-1].items()), flush=True)
    num = NumerosTex("etapa11")
    for tag in TAG.values():
        for prot, nm in (("aleat", "Aleat"), ("cadeia", "Cadeia")):
            jan = np.array([100 * r[f"{tag}_{prot}"][2] for r in R])
            glo = np.array([100 * r[f"{tag}_{prot}"][0] for r in R])
            sd = jan.std(ddof=1) if len(jan) > 1 else 0.0
            num[f"Vaz{tag}{nm}Txt"] = "\\ensuremath{" + f"{jan.mean():.0f} \\pm {sd:.0f}" + "}"
            num[f"Vaz{tag}Global{nm}Txt"] = "\\ensuremath{" + f"{glo.mean():.1f} \\pm {(glo.std(ddof=1) if len(glo) > 1 else 0):.1f}" + "}"
            print(f"  {tag:5s} {prot:7s} janela = {jan.mean():.1f} ± {sd:.1f} %   ({len(jan)} pares)")
        # diferença entre os protocolos, par a par: média, erro padrão e teste t para média nula
        dif = np.array([100 * (r[f"{tag}_aleat"][2] - r[f"{tag}_cadeia"][2]) for r in R])
        if len(dif) > 1:
            num[f"VazDif{tag}"] = "\\ensuremath{" + f"{dif.mean():.0f} \\pm {dif.std(ddof=1) / np.sqrt(len(dif)):.0f}" + "}"
            num[f"VazP{tag}"] = f"{ttest_1samp(dif, 0).pvalue:.{3 if ttest_1samp(dif, 0).pvalue < 0.01 else 2}f}"
    num["VazNPares"] = str(len(R))
    num.gravar()
