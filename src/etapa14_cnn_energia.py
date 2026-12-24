"""
etapa14_cnn_energia.py — ETAPA 14: O QUE A CNN MEDE, E POR QUE O LIMIAR MUDA COM L
==========================================================================================
Lenilson Torres Brito (UESPI)

Duas perguntas, respondidas só com os dados que já existem (NÃO treina nada, NÃO roda Monte Carlo):

1. A CNN aprende um limiar em |m|, como as redes densas? Por construção, não pode: duas convoluções
   3x3 enxergam janelas de 5x5 sítios, e a média global faz a saída ser sigma(média de uma função
   local). Isso é uma grandeza intensiva de curto alcance, como a energia por spin. Testes:
     a) correlação de postos (Spearman) da saída com |m| e com a energia, no total e DENTRO de cada
        temperatura da janela crítica (o teste mais limpo: em T fixo, as duas grandezas flutuam);
     b) limiar efetivo da CNN treinada em L=32 e aplicada aos outros tamanhos: em |m| ele cai com L,
        em energia fica parado;
     c) previsão: o T*(L) de um classificador-limiar IDEAL em energia, com o e* medido só em L=32,
        reproduz o T*(L) da CNN; o de um limiar ideal em |m| não reproduz;
     d) para cada uma das 10 sementes: o Tc extrapolado da CNN contra T_e, a temperatura em que a
        energia EXATA de Onsager vale o limiar aprendido e*.
2. Por que o limiar m* das redes em |m| muda com L? Porque, com dados separáveis, a fronteira fica no
   intervalo vazio entre as classes de treino, e a borda paramagnética desse intervalo encolhe ~1/L.

Saídas:
  figuras/fig18_cnn_energia.(pdf|png)
  numeros_etapa14.tex (pasta config.TEX)
  tab_bordas.tex (pasta config.TAB)
Uso:   python etapa14_cnn_energia.py          (~20 s; precisa das etapas 1, 3, 4, 5 e 9 prontas)
"""
import numpy as np
from scipy.stats import spearmanr
from scipy.special import ellipk
from scipy.optimize import brentq
from sklearn.isotonic import IsotonicRegression
import config as C
import dados as D
from estilo import (plt, salvar, NumerosTex, rotulo, linha_tc, virgula_tex, LARGURA, COR_E, COR_M, CMAP_T, norma_T,
                    INK2)

PASTA_S = f"{C.DATA}sementes/"
JANELA = np.abs(C.TEMPS - C.TC) <= 0.1


# ---------------------------------------------------------------- física exata (Onsager)
def u_onsager(T):
    """Energia por spin exata no limite termodinâmico (Apêndice A, eq. A3)."""
    K = 1.0 / T
    k = 2 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    return -1 / np.tanh(2 * K) * (1 + 2 / np.pi * (2 * np.tanh(2 * K) ** 2 - 1) * ellipk(k ** 2))


def T_de_energia(e):
    """Temperatura em que u_Onsager(T) = e (u cresce com T)."""
    return brentq(lambda t: u_onsager(t) - e, 1.2, 3.6)


def m0(T):
    return (1 - np.sinh(2 / T) ** -4) ** 0.125 if T < C.TC else 0.0


def vies_limiar(mstar):
    """(Tc - T_lim)/Tc com m0(T_lim) = m*, pela magnetização exata."""
    return (C.TC - brentq(lambda t: m0(t) - mstar, 0.5, C.TC - 1e-12)) / C.TC


# ---------------------------------------------------------------- dados
def teste(L):
    d = np.load(C.arquivo_dados(L))
    te = d["cadeia"] == 1
    return dict(T=d["T"][te], am=np.abs(d["m"][te]), e=d["e"][te])


def treino(L):
    """Mesmos índices de treino de dados.conjuntos (mesma semente), com |m| e energia."""
    d = np.load(C.arquivo_dados(L))
    T, cad = d["T"], d["cadeia"]
    longe = (T <= C.T_TREINO_MAX_FERRO) | (T >= C.T_TREINO_MIN_PARA)
    itr = np.where((cad == 0) & longe)[0]
    rng = np.random.default_rng(C.SEMENTE_ML)
    rng.shuffle(itr)
    itr = itr[int(C.FRACAO_VALIDACAO * len(itr)):]
    ferro = T[itr] <= C.T_TREINO_MAX_FERRO
    return dict(am=np.abs(d["m"][itr]), e=d["e"][itr], ferro=ferro)


def limiar_efetivo(x, p):
    """Valor de x em que a saída média cruza 1/2 (regressão isotônica, como na etapa 13)."""
    f = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, p)
    g = np.linspace(x.min(), x.max(), 4001)
    y = f.predict(g)
    i = np.where(y >= 0.5)[0]
    if len(i) == 0 or i[0] == 0:
        return np.nan
    i = i[0]
    return g[i - 1] + (g[i] - g[i - 1]) * (0.5 - y[i - 1]) / max(y[i] - y[i - 1], 1e-12)


def Tstar(T, p):
    P, dP = D.curva_P(T, p)
    return D.cruzamento(C.TEMPS, P, dP)


def Tstar_ajuste(T, p, npts=6):
    """M5: T* por ajuste local de uma sigmoide aos npts pontos de <P>_T mais perto de 1/2 (compara com a
    interpolação linear entre vizinhos, usada no artigo)."""
    from scipy.optimize import curve_fit
    P, _ = D.curva_P(T, p)
    i = np.argsort(np.abs(P - 0.5))[:npts]
    f = lambda t, t0, w: 1 / (1 + np.exp((t - t0) / w))
    (t0, w), _ = curve_fit(f, C.TEMPS[i], P[i], p0=(C.TEMPS[i].mean(), 0.02), maxfev=20000)
    return t0


def rho(a, b):
    return spearmanr(a, b).statistic


def rho_dentro(T, p, x):
    """Spearman médio DENTRO de cada temperatura da janela crítica."""
    return np.nanmean([rho(p[T == t], x[T == t]) for t in C.TEMPS[JANELA]])


# ---------------------------------------------------------------- cálculo
def calcular():
    R = {L: teste(L) for L in C.LS}
    out = {}
    # (a) correlações
    for nome in ["cnn", "mlp2", "mlp100"]:
        for L in (32, 128):
            x, p = R[L], D.ler_resultado(nome, L)["p"].astype(float)
            out[(nome, L)] = dict(m=rho(p, x["am"]), e=rho(p, -x["e"]),
                                  mT=rho_dentro(x["T"], p, x["am"]), eT=rho_dentro(x["T"], p, -x["e"]))
            o = out[(nome, L)]
            print(f"  {nome:7s} L={L:3d}  rho(|m|)={o['m']:.3f} rho(-e)={o['e']:.3f} | "
                  f"dentro de T: rho(|m|)={o['mT']:.2f} rho(-e)={o['eT']:.2f}")
    # (b) e (c): a CNN treinada em L=32 e aplicada a todos os tamanhos (UMA função fixa)
    tr = {}
    for L in C.LS:
        x, p = R[L], D.ler_resultado("cnn_transf", L)["p"].astype(float)
        tr[L] = dict(p=p, m=limiar_efetivo(x["am"], p), e=-limiar_efetivo(-x["e"], p),
                     Ts=Tstar(x["T"], p))
    e32, m32 = tr[32]["e"], tr[32]["m"]
    for L in C.LS:
        x = R[L]
        tr[L]["Ts_e"] = Tstar(x["T"], (x["e"] < e32).astype(float))     # limiar ideal em energia
        tr[L]["Ts_m"] = Tstar(x["T"], (x["am"] > m32).astype(float))    # limiar ideal em |m|
        print(f"  L={L:3d}  CNN(L=32): m*_ef={tr[L]['m']:.3f} e*_ef={tr[L]['e']:.4f} | T*: CNN "
              f"{tr[L]['Ts'][0]:.4f}  ideal-e {tr[L]['Ts_e'][0]:.4f}  ideal-|m| {tr[L]['Ts_m'][0]:.4f}")
    # (d) dez sementes da CNN: Tc extrapolado contra T_e(e*)
    sem = []
    for s in C.SEMENTES_REDES:
        Ts, dTs, es = [], [], []
        for L in C.LS:
            p = np.load(f"{PASTA_S}cnn_L{L}_s{s}.npz")["p"].astype(float)
            t, dt = Tstar(R[L]["T"], p)
            Ts.append(t); dTs.append(dt); es.append(-limiar_efetivo(-R[L]["e"], p))
        Tc = D.ajuste_Tc(C.LS, np.array(Ts), np.array(dTs))[0]
        sem.append((s, Tc, es[-1], T_de_energia(es[-1]), np.std(es)))
    sem = np.array(sem)
    out["es32"] = [-limiar_efetivo(-R[32]["e"], np.load(f"{PASTA_S}cnn_L32_s{s}.npz")["p"].astype(float))
                   for s in C.SEMENTES_REDES]                       # limiar em energia, L=32, por semente
    print(f"  sementes CNN: corr(Tc extrap, T_e) = {np.corrcoef(sem[:, 1], sem[:, 3])[0, 1]:.2f}; "
          f"médias {sem[:, 1].mean():.4f} e {sem[:, 3].mean():.4f}")
    # 2. bordas dos aglomerados de treino (|m| e energia) e o limiar da logística em |m|
    bordas = []
    for L in C.LS:
        t = treino(L)
        mf, mp = t["am"][t["ferro"]].min(), t["am"][~t["ferro"]].max()
        ef, ep = t["e"][t["ferro"]].max(), t["e"][~t["ferro"]].min()
        p = D.ler_resultado("logreg_absm", L)["p"].astype(float)
        bordas.append((L, mf, mp, (mf + mp) / 2, limiar_efetivo(R[L]["am"], p), ef, ep, (ef + ep) / 2))
        print(f"  L={L:3d}  |m|: ferro>={mf:.3f} para<={mp:.3f} meio={(mf + mp) / 2:.3f} "
              f"m*(logística)={bordas[-1][4]:.3f} | e: ferro<={ef:.3f} para>={ep:.3f}")
    # M5: erro sistemático da interpolação linear de T*(L) (CNN, semente 7)
    interp = []
    for L in C.LS:
        p = D.ler_resultado("cnn", L)["p"].astype(float)
        interp.append(abs(Tstar(R[L]["T"], p)[0] - Tstar_ajuste(R[L]["T"], p)))
    print("  |T*_linear - T*_sigmoide| (CNN, L=16..128):", " ".join(f"{v:.4f}" for v in interp))
    out["interp"] = interp
    return R, out, tr, sem, np.array(bordas)


# ---------------------------------------------------------------- números e tabela
def numeros(out, tr, sem, bordas):
    n = NumerosTex("etapa14")
    c32, c128, m32 = out[("cnn", 32)], out[("cnn", 128)], out[("mlp100", 32)]
    n["EnRhoMCNN"] = f"{c32['m']:.3f}"            # Spearman global, L=32
    n["EnRhoECNN"] = f"{c32['e']:.3f}"
    n["EnRhoMCNNg"] = f"{c128['m']:.3f}"          # L=128
    n["EnRhoECNNg"] = f"{c128['e']:.3f}"
    n["EnRhoTMCNNg"] = f"{c128['mT']:.2f}"        # dentro de cada T da janela, L=128
    n["EnRhoTECNNg"] = f"{c128['eT']:.2f}"
    n["EnRhoTMCNN"] = f"{c32['mT']:.2f}"          # idem, L=32
    n["EnRhoTECNN"] = f"{c32['eT']:.2f}"
    n["EnRhoTMMlpCem"] = f"{m32['mT']:.2f}"       # mlp100, L=32
    n["EnRhoTEMlpCem"] = f"{m32['eT']:.2f}"
    es = np.array([tr[L]["e"] for L in C.LS]); ms = np.array([tr[L]["m"] for L in C.LS])
    n["EnEstrela"] = f"\\ensuremath{{{tr[32]['e']:.3f}}}"
    n["EnEsMin"] = f"\\ensuremath{{{es.min():.3f}}}"
    n["EnEsMax"] = f"\\ensuremath{{{es.max():.3f}}}"
    n["EnMsPeq"] = f"{ms[0]:.2f}"                 # m*_ef da CNN(L=32) em L=16
    n["EnMsDois"] = f"{ms[1]:.2f}"
    n["EnMsGrande"] = f"{ms[-1]:.2f}"             # em L=128
    n["EnPrevE"] = f"{max(abs(tr[L]['Ts'][0] - tr[L]['Ts_e'][0]) for L in C.LS):.3f}"
    n["EnPrevM"] = f"{max(abs(tr[L]['Ts'][0] - tr[L]['Ts_m'][0]) for L in C.LS):.3f}"
    n["EnTeTransf"] = f"{T_de_energia(tr[128]['e']):.3f}"
    n["EnCorrSem"] = f"{np.corrcoef(sem[:, 1], sem[:, 3])[0, 1]:.2f}"
    n["EnTcSem"] = f"{sem[:, 1].mean():.3f}"
    n["EnTeSem"] = f"{sem[:, 3].mean():.3f}"
    n["EnDifSemMax"] = f"{np.abs(sem[:, 1] - sem[:, 3]).max():.3f}"
    # o "presente" de alpha = 0 (energia) contra o de beta = 1/8 (magnetização)
    n["EnTeMenos"] = f"{T_de_energia(-1.30):.3f}"
    n["EnTeMais"] = f"{T_de_energia(-1.50):.3f}"
    n["EnPctMenos"] = f"{100 * (T_de_energia(-1.30) - C.TC) / C.TC:.1f}"
    n["EnPctMais"] = f"{100 * (C.TC - T_de_energia(-1.50)) / C.TC:.1f}"
    n["EnViesSete"] = f"{100 * vies_limiar(0.70):.1f}"     # viés (%) do limiar m*=0,7 em |m|
    n["EnUTc"] = f"\\ensuremath{{{-np.sqrt(2):.3f}}}"      # u(Tc) = -sqrt(2)
    n["EnEsSemMin"] = f"\\ensuremath{{{min(out['es32']):.2f}}}"
    n["EnEsSemMax"] = f"\\ensuremath{{{max(out['es32']):.2f}}}"
    # bordas de treino
    b32 = bordas[1]
    n["EnGapFerro"] = f"\\ensuremath{{{b32[5]:.3f}}}"
    n["EnGapPara"] = f"\\ensuremath{{{b32[6]:.3f}}}"
    n["EnGapMeio"] = f"\\ensuremath{{{b32[7]:.3f}}}"
    n["EnParaPeq"] = f"{bordas[0][2]:.2f}"
    n["EnParaGrande"] = f"{bordas[-1][2]:.2f}"
    n["EnFerroGrande"] = f"{bordas[-1][1]:.2f}"
    n["EnFerroPeq"] = f"{bordas[0][1]:.2f}"                               # borda ordenada em L = 16
    n["EnMeioPeq"] = f"{bordas[0][3]:.2f}"                                # ponto médio do intervalo, L = 16
    n["EnMeioGrande"] = f"{bordas[-1][3]:.2f}"                            # ponto médio do intervalo, L = Lmax
    n["EnDistPeq"] = f"{bordas[0][3] - bordas[0][4]:.2f}"                 # quanto m* fica abaixo do meio, L = 16
    n["EnDistGrande"] = f"{bordas[-1][3] - bordas[-1][4]:.2f}"            # o mesmo em L = Lmax
    n["EnMeioLim"] = f"{m0(C.T_TREINO_MAX_FERRO) / 2:.2f}"                # L -> inf: borda ordenada -> m0(1,80), desordenada -> 0
    n["EnInterpMax"] = f"{max(out['interp']):.4f}"          # M5: maior diferença linear x sigmoide
    n["EnInterpGrande"] = f"{out['interp'][-1]:.4f}"       # em L=128
    n.gravar()
    with open(f"{C.TAB}tab_bordas.tex", "w") as fh:
        for L, mf, mp, meio, mst, *_ in bordas:
            fh.write(virgula_tex(f"{int(L):d} & {mf:.3f} & {mp:.3f} & {meio:.3f} & {mst:.3f} \\\\\n"))
    print(f"  tabela -> {C.TAB}tab_bordas.tex")


# ---------------------------------------------------------------- figura
def figura(R, tr, sem, bordas):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(LARGURA, 2.45), width_ratios=[1.25, 1, 1])
    # (a) saída da CNN (L=32) contra a energia por spin, com o intervalo vazio do treino
    x, p = R[32], D.ler_resultado("cnn", 32)["p"].astype(float)
    b32 = bordas[1]
    a.axvspan(b32[5], b32[6], color="#efeeea", lw=0, zorder=0)
    sc = a.scatter(x["e"], p, c=x["T"], cmap=CMAP_T, norm=norma_T(C.TC), s=2, rasterized=True, linewidths=0)
    a.axvline(tr[32]["e"], color=COR_E, lw=1)
    a.text(tr[32]["e"] + 0.03, 0.93, f"$e^*={tr[32]['e']:.2f}$", fontsize=8.5, color=COR_E, va="center")
    a.text(0.5 * (b32[5] + tr[32]["e"]), 0.20, "intervalo\nvazio", fontsize=7.8, color=INK2, va="center", ha="center")
    a.set_xlabel("energia por spin $e$"); a.set_ylabel("saída $P$ da CNN"); a.set_xticks([-2, -1.5, -1, -0.5])
    cb = fig.colorbar(sc, ax=a, label="$T$", ticks=[1.0, C.TC, 3.6], pad=0.02, aspect=18)
    cb.ax.set_yticklabels(["1", "$T_c$", "3.6"]); cb.outline.set_visible(False)
    rotulo(a, "a", "a saída é função da energia")
    # (b) previsão com UM limiar medido em L=32
    xl = 1.0 / np.array(C.LS, float)
    linha_tc(b, C.TC, "y")
    b.plot(xl, [tr[L]["Ts_m"][0] for L in C.LS], "D--", ms=4.5, color=COR_M, mfc="white", lw=1, label="limiar ideal em $|m|$")
    b.plot(xl, [tr[L]["Ts_e"][0] for L in C.LS], "s--", ms=6.5, color=COR_E, mfc="white", lw=1, label="limiar ideal em $e$")
    b.errorbar(xl, [tr[L]["Ts"][0] for L in C.LS], [tr[L]["Ts"][1] for L in C.LS], fmt="o", ms=3.4,
               color=COR_E, capsize=1.5, lw=1, label="CNN", zorder=3)
    b.set_xlim(0, 0.066); b.set_xticks([0, 1 / 64, 1 / 32, 1 / 16]); b.set_xticklabels(["0", "1/64", "1/32", "1/16"])
    b.set_ylim(2.255, 2.392)
    b.set_xlabel("$1/L$"); b.set_ylabel("$T^*(L)$")
    rotulo(b, "b", "só o limiar em $e$ prevê $T^*$")
    b.legend(loc="upper left")
    # (c) dez sementes: valor extrapolado contra a temperatura de Onsager do limiar em energia
    lo = min(sem[:, 1].min(), sem[:, 3].min()) - 0.004
    hi = max(sem[:, 1].max(), sem[:, 3].max()) + 0.004
    linha_tc(c, C.TC, "y"); linha_tc(c, C.TC)
    c.plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls=":")
    c.plot(sem[:, 3], sem[:, 1], "o", ms=4.5, color=COR_E, mec="white", mew=0.5)
    c.text(C.TC - 0.001, hi - 0.001, "$T_c$", ha="right", va="top", fontsize=8.5)
    c.text(hi - 0.0005, C.TC - 0.001, "$T_c$", ha="right", va="top", fontsize=8.5)
    c.set_xlim(lo, hi); c.set_ylim(lo, hi); c.set_xticks([2.25, 2.27, 2.29]); c.set_yticks([2.25, 2.27, 2.29])
    c.set_xlabel("$T_e$, com $u(T_e)=e^*$"); c.set_ylabel("valor extrapolado")
    rotulo(c, "c", "uma semente, um ponto")
    salvar(fig, "fig18_cnn_energia")


if __name__ == "__main__":
    R, out, tr, sem, bordas = calcular()
    numeros(out, tr, sem, bordas)
    figura(R, tr, sem, bordas)
