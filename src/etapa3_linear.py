"""
etapa3_linear.py — ETAPA 3: o classificador mais simples possível e a lição da SIMETRIA
=======================================================================================

Regressão logística = um único "neurônio": P(ferro|s) = sigmoide(w.s + b), com N + 1 parâmetros.

A pergunta parece trivial ("separar configurações ordenadas de desordenadas") e o modelo linear
FALHA nos dados brutos. Por quê? O hamiltoniano de Ising é invariante por s -> -s (simetria Z2).
Abaixo de Tc há DOIS estados ordenados, m ~ +1 e m ~ -1, e acima um só, m ~ 0. Ao longo da direção
que importa (a magnetização) os dados de treino formam TRÊS aglomerados: -1 | 0 | +1, com o rótulo
"para" no MEIO. Nenhum hiperplano w.s + b = 0 separa o meio das duas pontas. Com uma única entrada, m,
o melhor que o modelo consegue é devolver uma constante, a fração de exemplos "ferro" do treino. Com os N
spins ele faz outra coisa: memoriza parte do treino (tudo, quando N supera o número de exemplos) e falha no teste.

Três saídas, todas com o MESMO algoritmo (sklearn.linear_model.LogisticRegression):
  logreg_bruto     spins crus s_i                         -> falha (P ~ constante)
  logreg_calibre   spins com o calibre fixado, s_i sgn(m)  -> funciona; os pesos são quase uniformes
  logreg_absm      uma única variável, |m|                 -> funciona com 2 parâmetros (!)
e ainda, só para a figura, logreg_m (uma única variável m COM sinal) -> falha pelo mesmo motivo.

Saídas: ../dados/res_<nome>_L<L>.npz  (lidas pela etapa 5)     Figura: fig07_simetria
Uso:    python etapa3_linear.py         (~2 min)
"""
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
import config as C
import dados as D
from estilo import (plt, salvar, rotulo, linha_tc, sem_eixos, faixas_treino, NumerosTex, LARGURA, COR_ORD, COR_DES,
                    COR_M, COR_M_TXT, COR_MODELO, MARCA_MODELO, CMAP_T, CMAP_PESO, norma_T, INK, INK2)

num = NumerosTex("etapa3")
L0 = 32


def logistica():
    # C = 1 (regularização L2 padrão), otimizador L-BFGS, ATÉ CONVERGIR. A tolerância padrão do scikit-learn (1e-4)
    # interrompe o ajuste cedo demais quando as entradas são os N spins: a acurácia quase não muda, mas os pesos saem
    # ruidosos e o limiar em |m| fica arbitrário (e diferente em cada versão da biblioteca).
    return LogisticRegression(C=1.0, tol=1e-8, max_iter=20000, random_state=C.SEMENTE_ML)


def prever(clf, X, lote=2000):
    """Probabilidade da classe 1, em lotes: com L = 128 o conjunto de teste inteiro ocuparia 2 GB."""
    return np.concatenate([clf.predict_proba(X[k:k + lote])[:, 1] for k in range(0, len(X), lote)])


def treinar_todos(L):
    d = D.conjuntos(L)
    saida = {}
    variantes = {
        "logreg_bruto": lambda S: D.achatar(S),
        "logreg_calibre": lambda S: D.achatar(D.fixar_calibre(S)),
        "logreg_absm": lambda S: np.abs(D.achatar(S).mean(axis=1, keepdims=True)),
        "logreg_m": lambda S: D.achatar(S).mean(axis=1, keepdims=True),
    }
    for nome, f in variantes.items():
        t0 = time.time()
        clf = logistica().fit(f(d["S_tr"]).astype(np.float64), d["y_tr"])     # precisão dupla: necessária para tol = 1e-8
        tempo = time.time() - t0
        p = prever(clf, f(d["S_te"]))
        npar = clf.coef_.size + clf.intercept_.size
        if nome != "logreg_m":
            D.salvar_resultado(nome, L, p, npar, tempo)
        saida[nome] = (clf, p)
    return d, saida


def figura(d, saida):
    N = L0 * L0
    fig = plt.figure(figsize=(LARGURA, 4.35))
    cima, baixo = fig.subfigures(2, 1, height_ratios=[1.1, 1])
    a, b = cima.subplots(1, 2, width_ratios=[1, 2.1])
    c, dd, e = baixo.subplots(1, 3, width_ratios=[1, 1, 1.25])
    frac = d["y_tr"].mean()

    # (a) os dados de treino ao longo de m: três aglomerados
    for rot, cor, nome in [(1, COR_ORD, "ordenada"), (0, COR_DES, "desordenada")]:
        h, bd = np.histogram(d["m_tr"][d["y_tr"] == rot], bins=60, range=(-1.05, 1.05))
        a.stairs(h, bd, fill=True, color=cor, alpha=0.85)
    a.set_xlabel("$m$"); a.set_ylabel("configurações de treino"); a.set_xticks([-1, 0, 1])
    topo = a.get_ylim()[1]
    a.text(0, 0.42 * topo, "desordenada\n(rótulo 0)", ha="center", va="bottom", fontsize=7.8)
    a.text(0, 0.80 * topo, "ordenada (rótulo 1):\nas duas pontas", ha="center", va="bottom", fontsize=7.8)
    rotulo(a, "a", "treino: três aglomerados")

    # (b) P(ordenada|T) no teste
    rot = {"logreg_bruto": "spins brutos ($N+1$ parâmetros)", "logreg_m": "só $m$ (2 parâmetros)",
           "logreg_calibre": "spins com o sinal fixado", "logreg_absm": "só $|m|$ (2 parâmetros)"}
    faixas_treino(b, C.T_TREINO_MAX_FERRO, C.T_TREINO_MIN_PARA, 0.93, 3.67)
    for x, t in [(1.365, "treino: ordenada"), (2.645, "nunca visto no treino"), (3.335, "treino: desord.")]:
        b.text(x, 1.09, t, ha="center", va="center", fontsize=7.8, color=INK2)
    linha_tc(b, C.TC, ymax=0.91); b.axhline(0.5, color=INK2, ls=":", lw=0.7)
    for nome in ["logreg_bruto", "logreg_m", "logreg_calibre", "logreg_absm"]:
        P, dP = D.curva_P(d["T_te"], saida[nome][1])
        b.errorbar(C.TEMPS, P, dP, fmt=MARCA_MODELO[nome] + ("--" if nome == "logreg_m" else "-"), ms=3, lw=0.9,
                   color=COR_MODELO[nome], label=rot[nome])
    b.set_xlabel("$T$"); b.set_ylabel(r"$\langle P(\mathrm{ordenada})\rangle_T$ no teste")
    b.set_xlim(0.93, 3.67); b.set_ylim(-0.04, 1.15); b.set_yticks([0, 0.25, 0.5, 0.75, 1])
    rotulo(b, "b", f"quatro entradas para o mesmo modelo, $L={L0}$")
    b.legend(loc="lower left", bbox_to_anchor=(0.0, 0.02))

    # (c), (d) mapas de pesos, cada um na sua escala
    for ax, letra, nome, tit in [(c, "c", "logreg_bruto", "pesos: spins brutos"),
                                 (dd, "d", "logreg_calibre", "pesos: sinal fixado")]:
        w = saida[nome][0].coef_.reshape(L0, L0)
        lim = np.percentile(np.abs(w), 99) if letra == "c" else 1.6 * w.mean()       # (d) como o 1º componente da PCA
        im = ax.imshow(w, cmap=CMAP_PESO, vmin=-lim, vmax=lim)
        sem_eixos(ax)
        cb = baixo.colorbar(im, ax=ax, location="right", shrink=0.85, aspect=18, pad=0.02)
        cb.outline.set_visible(False)
        rotulo(ax, letra, tit)

    # (e) a saída do modelo com o sinal fixado é, quase, uma função de |m|
    clf = saida["logreg_calibre"][0]
    p = saida["logreg_calibre"][1]
    sc = e.scatter(np.abs(d["m_te"]), p, c=d["T_te"], s=2, cmap=CMAP_T, norm=norma_T(C.TC), rasterized=True, linewidths=0)
    cb = baixo.colorbar(sc, ax=e, label="$T$", ticks=[1.0, C.TC, 3.6], pad=0.02, aspect=18)
    cb.ax.set_yticklabels(["1", "$T_c$", "3.6"]); cb.outline.set_visible(False)
    w, b0 = clf.coef_.ravel(), clf.intercept_[0]
    mm = np.linspace(0, 1, 200)
    e.plot(mm, 1 / (1 + np.exp(-(w.sum() * mm + b0))), color=INK, lw=1.2)
    m_lim = -b0 / w.sum()
    e.axvline(m_lim, color=COR_M, ls="-", lw=1)
    e.text(m_lim + 0.03, 0.03, "$m^*$", color=COR_M_TXT, fontsize=9)
    e.text(0.02, 0.80, r"$\sigma(N\bar w\,|m|+b)$", fontsize=7.8)
    e.set_xlabel("$|m|$"); e.set_ylabel(r"$P(\mathrm{ordenada}\,|\,\mathbf{s})$")
    rotulo(e, "e", "a saída segue $|m|$")
    salvar(fig, "fig07_simetria")

    num["FracFerroTreino"] = f"{frac:.2f}"
    num["MLimiar"] = f"{m_lim:.2f}"
    wc = saida["logreg_calibre"][0].coef_.ravel()
    num["PesoCV"] = f"{wc.std() / wc.mean():.2f}"
    wb = saida["logreg_bruto"][0].coef_.ravel()
    num["PesoBrutoMax"] = f"{np.abs(wb).max():.3f}"
    num["PesoCalMedio"] = f"{wc.mean():.3f}"
    acc_b = ((saida["logreg_bruto"][1] > 0.5) == d["y_te"]).mean()
    cb = saida["logreg_bruto"][0]
    num["SomaPesosBruto"] = f"{cb.coef_.sum():.0e}".replace("e-0", r"\times10^{-") + "}"
    num["NormaPesosBruto"] = f"{np.linalg.norm(cb.coef_):.1f}"
    num["BBruto"] = f"{cb.intercept_[0]:.2f}"
    num["PUniforme"] = f"{1 / (1 + np.exp(-cb.intercept_[0])):.2f}"
    Xtr = D.achatar(d["S_tr"])
    num["AccTreinoBruto"] = f"{100 * cb.score(Xtr, d['y_tr']):.1f}"
    num["AccBruto"] = f"{100 * acc_b:.0f}"
    acc_c = ((saida["logreg_calibre"][1] > 0.5) == d["y_te"]).mean()
    num["AccCalibre"] = f"{100 * acc_c:.1f}"
    print(f"  L={L0}: frac={frac:.3f} m*={m_lim:.3f} acc bruto={acc_b:.3f} calibre={acc_c:.3f}")


if __name__ == "__main__":
    for L in C.LS:
        t0 = time.time()
        d, s = treinar_todos(L)
        print(f"  L={L}: {time.time() - t0:.0f} s")
        ca = s["logreg_absm"][0]                  # limiar aprendido em |m| para este L
        # acurácia no TREINO com os spins brutos: perto de 100% quando N supera o número de exemplos
        num["AccTreinoBruto" + "abcd"[C.LS.index(L)]] = f"{100 * s['logreg_bruto'][0].score(D.achatar(d['S_tr']), d['y_tr']):.0f}"
        cc = s["logreg_calibre"][0]               # e o limiar efetivo da logística com o sinal fixado
        num["MLimiarCalibre" + "abcd"[C.LS.index(L)]] = f"{-cc.intercept_[0] / cc.coef_.sum():.2f}"
        num["MLimiarAbsm" + "abcd"[C.LS.index(L)]] = f"{-ca.intercept_[0] / ca.coef_[0, 0]:.2f}"
        if L == L0:
            figura(d, s)
    num["NTreino"] = f"{len(D.conjuntos(L0)['y_tr'])}"
    num.gravar()
