"""
etapa5_comparacao.py — ETAPA 5: todos os classificadores com a MESMA régua + escala de tamanho finito
=====================================================================================================

1) Treina os classificadores não lineares "clássicos" do scikit-learn nos spins crus:
     knn        k vizinhos mais próximos (k = 15)            -> nenhum parâmetro "aprendido"
     rf         floresta aleatória (200 árvores)
     sk_mlp100  o MESMO perceptron da etapa 4 (100 ocultos), mas no scikit-learn, SEM aumento de dados
2) Lê as saídas das etapas 3 e 4 (../dados/res_*.npz) e calcula, para cada modelo e cada L:
     acurácia (global / longe de Tc / janela crítica), ROC-AUC, T*(L) onde <P>(T) = 1/2,
     número de parâmetros, tempo de treino.
3) Escala de tamanho finito (FSS) da saída dos classificadores:
     T*(L) = Tc + a L^(-1/nu)  com nu = 1 (Onsager)  ->  estimativa de Tc por cada modelo
     colapso de <P>(T, L) contra x = (T - Tc) L^(1/nu)  e busca do melhor (Tc, nu) pelo colapso.

Figuras: fig11_curvas, fig13_fss, fig12_metricas         Tabela: tab_metricas.tex (config.TAB)
Uso:     python etapa5_comparacao.py   (depois das etapas 3 e 4; ~3 min)
"""
import os
import time
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
import config as C
import dados as D
from estilo import (plt, salvar, rotulo, linha_tc, faixas_treino, NumerosTex, com_erro, virgula_tex, LARGURA, COR_L, MARCA_L,
                    COR_MODELO, MARCA_MODELO, COR_M, COR_M_TXT, INK, INK2)

num = NumerosTex("etapa5")
L0 = 32
REFAZER = False

# ordem, rótulo e "família" de cada modelo (para tabelas e legendas)
MODELOS = [
    ("logreg_bruto", "Logística, spins brutos", "scikit-learn"),
    ("logreg_calibre", "Logística, sinal fixado", "scikit-learn"),
    ("logreg_absm", r"Logística em $|m|$", "scikit-learn"),
    ("knn", "$k$ vizinhos ($k=15$)", "scikit-learn"),
    ("rf", "Floresta aleatória", "scikit-learn"),
    ("sk_mlp100", "mlp100 (sem aumento)", "scikit-learn"),
    ("mlp2", "mlp2", "PyTorch"),
    ("mlp100", "mlp100", "PyTorch"),
    ("cnn", "CNN", "PyTorch"),
    ("cnn_transf", r"CNN treinada em $L=32$", "PyTorch"),
]
ROTULO = {n: r for n, r, _ in MODELOS}


def treinar_sklearn():
    fab = {
        "knn": lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "rf": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=C.SEMENTE_ML),
        "sk_mlp100": lambda: MLPClassifier(hidden_layer_sizes=(100,), activation="logistic", max_iter=300,
                                           early_stopping=True, random_state=C.SEMENTE_ML),
    }
    for L in C.LS:
        d = None
        for nome, f in fab.items():
            if not REFAZER and os.path.exists(D.arquivo_resultado(nome, L)):
                continue
            d = d or D.conjuntos(L)
            clf = f()
            t0 = time.time()
            clf.fit(D.achatar(d["S_tr"]), d["y_tr"])
            tempo = time.time() - t0
            p = clf.predict_proba(D.achatar(d["S_te"]))[:, 1]
            if nome == "knn":
                npar = 0
            elif nome == "rf":
                npar = sum(e.tree_.node_count for e in clf.estimators_)     # nós das árvores
            else:
                npar = sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_)
            D.salvar_resultado(nome, L, p, npar, tempo)
            print(f"  L={L:3d} {nome:10s} {tempo:6.1f} s  acc={((p > 0.5) == d['y_te']).mean():.3f}")


# =====================================================================================
def metricas():
    """M[nome][L] = dicionário com P, dP, T*, dT*, acc, auc, npar, tempo, y, yhat."""
    ref = {L: D.conjuntos(L) for L in C.LS}
    M = {}
    for nome, _, _ in MODELOS:
        M[nome] = {}
        for L in C.LS:
            if not os.path.exists(D.arquivo_resultado(nome, L)):
                continue
            r = D.ler_resultado(nome, L)
            d = ref[L]
            p = r["p"]
            P, dP = D.curva_P(d["T_te"], p)
            ts, dts = D.cruzamento(C.TEMPS, P, dP)
            yhat = (p > 0.5).astype(int)
            M[nome][L] = dict(P=P, dP=dP, Ts=ts, dTs=dts, acc=D.acuracias(d["T_te"], d["y_te"], yhat),
                              auc=roc_auc_score(d["y_te"], p), npar=int(r["npar"]), tempo=float(r["tempo"]),
                              cm=confusion_matrix(d["y_te"], yhat, normalize="true"))
    return M


def extrapolar(M):
    E = {}
    for nome in M:
        Ls = [L for L in C.LS if L in M[nome] and np.isfinite(M[nome][L]["Ts"])]
        if len(Ls) < 3:
            continue
        Tc, dTc, a = D.ajuste_Tc(Ls, [M[nome][L]["Ts"] for L in Ls], [M[nome][L]["dTs"] for L in Ls])
        E[nome] = (Tc, dTc, a, Ls)
    return E


def custo_colapso(M, nome, Tc, nu, Ls=None):
    """Qualidade do colapso: variância média, entre os L, das curvas <P>(x) interpoladas num x comum."""
    Ls = Ls or C.LS
    xs = np.linspace(-1.5, 1.5, 61)
    cur = []
    for L in Ls:
        x = (C.TEMPS - Tc) * L ** (1 / nu)
        cur.append(np.interp(xs, x, M[nome][L]["P"], left=np.nan, right=np.nan))
    cur = np.array(cur)
    ok = np.all(np.isfinite(cur), axis=0)
    return np.var(cur[:, ok], axis=0).mean() if ok.sum() > 10 else np.inf


def melhor_colapso(M, nome):
    TT = np.linspace(2.20, 2.34, 57)
    NN = np.linspace(0.6, 1.8, 61)
    G = np.array([[custo_colapso(M, nome, t, n) for n in NN] for t in TT])
    i, j = np.unravel_index(np.nanargmin(G), G.shape)
    return TT[i], NN[j], G, TT, NN


# =====================================================================================
def limiar_knn():
    """|m| a partir do qual o k-NN (k = 15) chama de ordenadas as configurações desordenadas (T >= 3,00) do teste."""
    d, p = D.conjuntos(L0), D.ler_resultado("knn", L0)["p"]
    sel = d["T_te"] >= C.T_TREINO_MIN_PARA
    am, erra = np.abs(d["m_te"][sel]), p[sel] > 0.5
    cortes = np.unique(am)
    acerto = [((am > c) == erra).mean() for c in cortes]          # o corte que melhor separa erros de acertos
    k = int(np.argmax(acerto))
    print(f"  k-NN: chama de ordenada quando |m| > {cortes[k]:.3f} (separa {100 * acerto[k]:.1f}% dos casos com T >= 3)")
    return cortes[k]


def curva(ax, M, nome, L, **kw):
    r = M[nome][L]
    kw = {"fmt": MARCA_MODELO[nome] + "-", "ms": 3, "lw": 0.9, "color": COR_MODELO[nome], "label": ROTULO[nome], **kw}
    ax.errorbar(C.TEMPS, r["P"], r["dP"], **kw)


def fig_curvas(M):
    """Os modelos não lineares; a logística em |m| (já na fig07) entra nos dois painéis como referência."""
    fig, axs = plt.subplots(1, 2, figsize=(LARGURA, 2.55), sharey=True)
    grupos = [["logreg_absm", "knn", "rf", "sk_mlp100"], ["logreg_absm", "mlp2", "mlp100", "cnn"]]
    for ax, g, letra, tit in zip(axs, grupos, "ab", ["scikit-learn", "PyTorch"]):
        faixas_treino(ax, C.T_TREINO_MAX_FERRO, C.T_TREINO_MIN_PARA, 0.93, 3.67)
        linha_tc(ax, C.TC); ax.axhline(0.5, color=INK2, ls=":", lw=0.7)
        for nome in g:
            curva(ax, M, nome, L0)
        ax.set_xlabel("$T$"); ax.set_xlim(0.93, 3.67); ax.set_ylim(-0.04, 1.06)
        rotulo(ax, letra, f"{tit}, $L={L0}$")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.03))
    axs[0].set_ylabel(r"$\langle P(\mathrm{ordenada})\rangle_T$ no teste")
    salvar(fig, "fig11_curvas")


def fig_fss(M, E):
    fig, axs = plt.subplots(1, 3, figsize=(LARGURA, 2.45))
    a, b, c = axs
    linha_tc(a, C.TC); a.axhline(0.5, color=INK2, ls=":", lw=0.7)
    c.axhline(0.5, color=INK2, ls=":", lw=0.7); linha_tc(c, 0)
    for L in C.LS:
        r = M["cnn"][L]
        a.errorbar(C.TEMPS, r["P"], r["dP"], fmt=MARCA_L[L] + "-", ms=2.6, lw=0.9, color=COR_L[L], label=f"$L={L}$")
        c.errorbar((C.TEMPS - C.TC) * L, r["P"], r["dP"], fmt=MARCA_L[L] + "-", ms=2.6, lw=0.9, color=COR_L[L])
    a.set_xlim(1.95, 2.72); a.set_xlabel("$T$"); a.set_ylabel(r"$\langle P\rangle_T$ da CNN")
    rotulo(a, "a", "CNN, quatro tamanhos")
    a.legend(loc="upper right")
    c.set_xlim(-12, 12); c.set_xlabel(r"$(T-T_c)\,L$"); c.set_ylabel(r"$\langle P\rangle_T$ da CNN")
    rotulo(c, "c", "colapso só aproximado")

    xx = np.linspace(0, 0.066, 50)
    linha_tc(b, C.TC, "y")
    for nm, curto in [("mlp100", "mlp100"), ("logreg_absm", "logística em $|m|$"), ("cnn", "CNN"), ("rf", "floresta aleatória")]:
        if nm not in E:
            continue
        Tc, dTc, k, Ls = E[nm]
        b.errorbar(1.0 / np.array(Ls), [M[nm][L]["Ts"] for L in Ls], [M[nm][L]["dTs"] for L in Ls],
                   fmt=MARCA_MODELO[nm], ms=4, color=COR_MODELO[nm], label=curto)
        b.plot(xx, Tc + k * xx, color=COR_MODELO[nm], lw=0.8)
    b.set_xlim(-0.002, 0.067); b.set_xticks([0, 1 / 64, 1 / 32, 1 / 16]); b.set_xticklabels(["0", "1/64", "1/32", "1/16"])
    b.set_ylim(2.225, 2.53)
    b.set_xlabel("$1/L$"); b.set_ylabel("$T^*(L)$")
    rotulo(b, "b", r"$T^*(L)$ e a reta $T_c+a/L$")
    b.legend(loc="upper left")
    salvar(fig, "fig13_fss")


def teto_janela(L):
    """Melhor acurácia possível na janela com um limiar em |m| escolhido olhando o teste (ver etapa12)."""
    d = np.load(C.arquivo_dados(L))
    sel = (d["cadeia"] == 1) & (np.abs(d["T"] - C.TC) <= 0.1)
    x, y = np.abs(d["m"][sel]), d["T"][sel] < C.TC
    return max(((x > c) == y).mean() for c in np.unique(x))


def fig_metricas(M):
    """Figura do guia. (a) acurácia longe de Tc e na janela, por modelo, com o teto da janela;
    (b) acurácia na janela contra o número de parâmetros, com o nome de cada modelo no ponto."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 2.95), width_ratios=[1.05, 1])
    nomes = [nm for nm, _, _ in MODELOS if nm != "cnn_transf" and L0 in M[nm]]
    teto = 100 * teto_janela(L0)
    for y, nm in enumerate(nomes):
        lg, jn = 100 * M[nm][L0]["acc"][1], 100 * M[nm][L0]["acc"][2]
        a.plot([jn, lg], [y, y], "-", color="#c9c8c4", lw=1.8, zorder=1)
        a.plot(jn, y, "o", ms=5, color=COR_MODELO[nm], zorder=3)
        a.plot(lg, y, "o", ms=5, mfc="white", mec=COR_MODELO[nm], mew=1.2, zorder=3)
    a.plot([], [], "o", ms=5, color=INK2, label=r"janela, $|T-T_c|\leq0.1$")
    a.plot([], [], "o", ms=5, mfc="white", mec=INK2, mew=1.2, label=r"longe, $|T-T_c|>0.3$")
    a.axvline(teto, color=COR_M, ls=(0, (4, 2.5)), lw=0.9)
    a.text(teto + 0.8, -0.62, f"teto em $|m|$: {teto:.1f}%", fontsize=7.8, color=COR_M_TXT, va="center")
    a.set_yticks(range(len(nomes))); a.set_yticklabels([ROTULO[nm] for nm in nomes], color=INK)
    a.set_ylim(len(nomes) - 0.5, -1.0); a.set_xlim(48, 102); a.set_xlabel("acurácia no teste (%)")
    a.grid(axis="y", visible=False)
    a.legend(loc="lower center", bbox_to_anchor=(0.35, 1.09), ncols=2)
    rotulo(a, "a", f"$L={L0}$")
    desl = {"logreg_bruto": (6, -7), "logreg_calibre": (22, -10), "sk_mlp100": (-2, -10), "mlp100": (-4, -10), "cnn": (-7, 1),
            "rf": (-6, 6), "mlp2": (7, 1)}
    curto = {"logreg_bruto": "logística, spins brutos", "logreg_calibre": "logística, sinal fixado", "logreg_absm": "logística em $|m|$",
             "knn": "$k$-NN", "rf": "floresta", "sk_mlp100": "mlp100 sem aumento", "cnn": "CNN"}
    for nm in nomes:
        r = M[nm][L0]
        xp, yp = max(r["npar"], 1), 100 * r["acc"][2]
        b.plot(xp, yp, MARCA_MODELO[nm], ms=5.5, color=COR_MODELO[nm], zorder=3)
        dx, dy = desl.get(nm, (7, 0))
        b.annotate(curto.get(nm, nm), (xp, yp), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, va="center",
                   ha="center" if dy <= -9 or dy == 6 else "left" if dx > 0 else "right")
    b.axhline(teto, color=COR_M, ls=(0, (4, 2.5)), lw=0.9)
    b.set_xscale("log"); b.set_xlim(0.5, 1.5e6); b.set_ylim(49, 80)
    b.set_xlabel("número de parâmetros ($k$-NN: 0, desenhado em 1)")
    b.set_ylabel(r"acurácia na janela (%)")
    rotulo(b, "b", "mais parâmetros não é melhor")
    salvar(fig, "fig12_metricas")


def tabela(M, E):
    linhas = []
    for nm, rot, fam in MODELOS:
        if L0 not in M[nm]:
            continue
        r = M[nm][L0]
        a = r["acc"]
        tc = "---"
        if nm in E:
            tc = com_erro(E[nm][0], E[nm][1])
        npar = f"{r['npar']:,}".replace(",", r"\,")
        tempo = "---" if nm == "cnn_transf" else f"{r['tempo']:.1f}"
        linhas.append(f"{rot} & {fam} & {npar} & {100 * a[1]:.1f} & {100 * a[2]:.1f} & {r['auc']:.3f} & "
                      f"{tc} & {tempo} \\\\")
    with open(C.TAB + "tab_metricas.tex", "w") as fh:
        fh.write(virgula_tex("\n".join(linhas) + "\n"))          # vírgula decimal
    print(f"  tabela -> {C.TAB}tab_metricas.tex")


if __name__ == "__main__":
    t0 = time.time()
    treinar_sklearn()
    M = metricas()
    E = extrapolar(M)
    for nm in E:
        print(f"  {nm:15s} Tc = {E[nm][0]:.4f} +- {E[nm][1]:.4f}   T*(L) = "
              + " ".join(f"{M[nm][L]['Ts']:.4f}" for L in E[nm][3]))
    fig_curvas(M)
    fig_fss(M, E)
    fig_metricas(M)
    tabela(M, E)
    # números citados no texto
    for nm, macro in [("cnn", "CNN"), ("mlp2", "MLPdois"), ("logreg_absm", "Absm"), ("logreg_calibre", "Calibre"),
                      ("mlp100", "MLPcem"), ("rf", "RF")]:
        if nm in E:
            num["Tc" + macro] = com_erro(E[nm][0], E[nm][1])
            num["DesvTc" + macro] = f"{100 * abs(E[nm][0] - C.TC) / C.TC:.2f}"
            # qui-quadrado por grau de liberdade da reta T* = Tc + a/L (4 tamanhos, 2 parâmetros)
            Ls = np.array(E[nm][3], float)
            r = np.array([(M[nm][int(L)]["Ts"] - E[nm][0] - E[nm][2] / L) / max(M[nm][int(L)]["dTs"], 1e-4) for L in Ls])
            chi2 = (r ** 2).sum() / (len(Ls) - 2)
            num["Qui" + macro] = f"{chi2:.0f}" if chi2 >= 9.5 else f"{chi2:.1f}"
    for nm, macro in [("cnn", "CNN"), ("logreg_absm", "Absm"), ("logreg_bruto", "Bruto"), ("knn", "KNN"),
                      ("rf", "RF"), ("sk_mlp100", "SkMLP"), ("mlp100", "MLPcem"), ("mlp2", "MLPdois")]:
        a = M[nm][L0]["acc"]
        num["AccLonge" + macro] = f"{100 * a[1]:.1f}"
        num["AccPerto" + macro] = f"{100 * a[2]:.1f}"
        num["AUC" + macro] = f"{M[nm][L0]['auc']:.3f}"
    for L in C.LS:
        num["TsCNN" + "abcd"[C.LS.index(L)]] = com_erro(M["cnn"][L]["Ts"], M["cnn"][L]["dTs"])
    num["LimiarKNN"] = f"{limiar_knn():.1f}"
    tc_c, nu_c, G, TT, NN = melhor_colapso(M, "cnn")
    num["TcColapsoCNN"] = f"{tc_c:.3f}"
    num["NuColapsoCNN"] = f"{nu_c:.2f}"
    tc_a, nu_a, *_ = melhor_colapso(M, "logreg_absm")
    num["TcColapsoAbsm"] = f"{tc_a:.3f}"
    num["NuColapsoAbsm"] = f"{nu_a:.2f}"
    print(f"  colapso CNN: Tc={tc_c:.4f} nu={nu_c:.3f};  |m|: Tc={tc_a:.4f} nu={nu_a:.3f}")
    num.gravar()
    print(f"etapa 5 concluída em {time.time() - t0:.0f} s")
