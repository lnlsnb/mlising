"""
etapa11b_vazamento_absm.py — ETAPA 11b: POR QUE A LOGÍSTICA EM |m| "PERDE" COM A DIVISÃO ALEATÓRIA?
=======================================================================================================
Na etapa 11 (10 pares de cadeias de Metropolis, L = 32), a regressão logística em |m| ficou ABAIXO com a
divisão aleatória (73 %) do que com cadeias independentes (79 %), em 8 dos 10 pares. Um modelo que só vê |m|
não tem "gêmea" para achar, então esperávamos diferença nula. Esta etapa investiga:

  1. com os MESMOS 10 pares (mesmas sementes da etapa 11), compara o limiar m* aprendido nos dois
     protocolos (é o mesmo?) e mede o mesmo classificador nas duas cadeias;
  2. repete o experimento com mais pares (padrão: 50 no total), só para a logística em |m|, que precisa
     apenas da série de |m| (barato: ~10 s por par);
  3. troca os papéis das cadeias (treino na cadeia B): se o sinal da diferença também se inverte, a
     diferença vem de QUAL cadeia serve de teste, e não do protocolo.

Saídas: numeros_etapa11b.tex (pasta config.TEX) (macros VazAbsm...), dados/vazamento/absm_par<k>.npz (cache)
Uso:    python etapa11b_vazamento_absm.py            (50 pares; ~6-8 min na primeira vez, segundos depois)
        python etapa11b_vazamento_absm.py --pares 20
"""
import os
import argparse
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import config as C
import ising_mc as mc
import dados as D
from estilo import NumerosTex

L, N_CONSEC = 32, 400                     # os mesmos da etapa 6 / 11
PASTA = f"{C.DATA}vazamento/"


def serie_absm(k):
    """|m| das duas cadeias do par k (mesmas sementes da etapa 11). Cache em dados/vazamento/."""
    arq = f"{PASTA}absm_par{k}.npz"
    if os.path.exists(arq):
        z = np.load(arq)
        return z["M"], z["T"], z["cad"]
    M, T, cad = [], [], []
    for j, t in enumerate(C.TEMPS):
        for c in (0, 1):
            x = mc.cadeia_metropolis(L, t, N_CONSEC, n_term=2000, seed=100000 * (k + 1) + 10 * j + c)
            M.append(np.abs(mc.magnetizacao(x))); T.append(np.full(N_CONSEC, t)); cad.append(np.full(N_CONSEC, c))
    M, T, cad = np.concatenate(M).astype(np.float32), np.concatenate(T), np.concatenate(cad).astype(np.int8)
    os.makedirs(PASTA, exist_ok=True)
    np.savez_compressed(arq, M=M, T=T, cad=cad)
    return M, T, cad


def janela(T, y, f, idx, M):
    return 100 * D.acuracias(T[idx], y[idx], f.predict(M[idx, None].astype(float)))[2]


def limiar(f):
    return -f.intercept_[0] / f.coef_[0, 0]


def um_par(k):
    M, T, cad = serie_absm(k)
    y = (T < C.TC).astype(int)
    A, B = np.where(cad == 0)[0], np.where(cad == 1)[0]
    # protocolo da etapa 11: treino na cadeia A
    itr, ite = train_test_split(A, test_size=0.2, random_state=k)
    rng = np.random.default_rng(k)
    itr_h = rng.choice(A, size=len(itr), replace=False)
    fN = LogisticRegression(max_iter=2000).fit(M[itr, None], y[itr])
    fH = LogisticRegression(max_iter=2000).fit(M[itr_h, None], y[itr_h])
    # papéis trocados: treino na cadeia B
    itrB = rng.choice(B, size=len(itr), replace=False)
    fB = LogisticRegression(max_iter=2000).fit(M[itrB, None], y[itrB])
    return dict(aleat=janela(T, y, fN, ite, M), cadeia=janela(T, y, fH, B, M),
                dlim=abs(limiar(fN) - limiar(fH)),
                fN_A=janela(T, y, fN, A, M), fN_B=janela(T, y, fN, B, M),
                troc_aleat=janela(T, y, fB, np.setdiff1d(B, itrB), M), troc_cadeia=janela(T, y, fB, A, M))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pares", type=int, default=50)
    a = ap.parse_args()
    R = []
    for k in range(a.pares):
        R.append(um_par(k))
        if k < 10 or (k + 1) % 10 == 0:
            r = R[-1]
            print(f"  par {k:2d}: aleat={r['aleat']:5.1f}  cadeia={r['cadeia']:5.1f}  |dm*|={r['dlim']:.4f}", flush=True)
    get = lambda chave, sl=slice(None): np.array([r[chave] for r in R])[sl]
    d10 = get("aleat", slice(0, 10)) - get("cadeia", slice(0, 10))
    dall = get("aleat") - get("cadeia")
    dnov = dall[10:]
    dtroc = get("troc_aleat") - get("troc_cadeia")
    epm = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    num = NumerosTex("etapa11b")
    num["VazAbsmNParesExtra"] = str(a.pares)
    num["VazAbsmDifLimMax"] = f"{get('dlim').max():.3f}"                     # maior |m*_ingênuo - m*_honesto|
    num["VazAbsmMesmoA"] = f"{get('fN_A', slice(0, 10)).mean():.1f}"         # mesmo classificador, cadeia A
    num["VazAbsmMesmoB"] = f"{get('fN_B', slice(0, 10)).mean():.1f}"         # mesmo classificador, cadeia B
    num["VazAbsmDifDez"] = "\\ensuremath{" + f"{d10.mean():+.1f} \\pm {epm(d10):.1f}" + "}"
    num["VazAbsmDifNovos"] = "\\ensuremath{" + f"{dnov.mean():+.1f} \\pm {epm(dnov):.1f}" + "}" if len(dnov) > 1 else "---"
    num["VazAbsmDifTodos"] = "\\ensuremath{" + f"{dall.mean():+.1f} \\pm {epm(dall):.1f}" + "}"
    num["VazAbsmDifTroca"] = "\\ensuremath{" + f"{dtroc.mean():+.1f} \\pm {epm(dtroc):.1f}" + "}"
    num["VazAbsmPTodos"] = f"{stats.ttest_1samp(dall, 0).pvalue:.2f}"
    num["VazAbsmNNovos"] = str(len(dnov))
    num.gravar()
    print(f"  10 pares originais : diferença (aleat - cadeia) = {d10.mean():+.1f} ± {epm(d10):.1f} pontos")
    if len(dnov) > 1:
        print(f"  {len(dnov)} pares novos     : {dnov.mean():+.1f} ± {epm(dnov):.1f}")
    print(f"  todos ({a.pares})        : {dall.mean():+.1f} ± {epm(dall):.1f}   p = {stats.ttest_1samp(dall, 0).pvalue:.2f}")
    print(f"  papéis trocados    : {dtroc.mean():+.1f} ± {epm(dtroc):.1f}")
    print(f"  maior diferença entre os limiares dos dois protocolos: {get('dlim').max():.4f}")
