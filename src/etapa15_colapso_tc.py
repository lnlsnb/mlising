"""
etapa15_colapso_tc.py — ETAPA 15: O TESTE DIRETO DA INVARIÂNCIA DE ESCALA, EM T = Tc
==========================================================================================
Lenilson Torres Brito (UESPI)

A Seção 8.2 do artigo afirma que a saída de um classificador-limiar NÃO é uma grandeza invariante
de escala, ao contrário do cumulante de Binder. Esta etapa mede essa afirmação, sem nenhum ajuste.

Ideia: a forma de escala  <P>_T ~ Phi(m* L^(beta/nu), (T-Tc) L^(1/nu))  tem DOIS argumentos; a de U4
tem um só. Em T = Tc o segundo argumento vale zero nos dois casos. Então:
  - U4(Tc) tem de ser o mesmo para todos os L (vale U* ~ 0,6107);
  - <P>(Tc) só seria o mesmo se o PRIMEIRO argumento, m* L^(beta/nu), não mudasse com L.
Basta, portanto, comparar U4(Tc) e <P>(Tc) entre os tamanhos, cada um com a sua barra de erro.

Por que não ajustar (Tc, nu) pelo colapso: o passo em T perto de Tc (0,025) é maior que a janela
crítica dos sistemas maiores (1/L = 0,008 em L=128). Na faixa |(T-Tc)L^(1/nu)| <= 1,5 há sete
temperaturas simuladas em L=16 e só uma em L=128, e a busca por nu desce até a borda da varredura,
onde os tamanhos grandes não têm ponto nenhum dentro da janela. O teste em T = Tc não tem janela,
nem grade, nem função de custo.

NÃO treina nada e NÃO roda Monte Carlo: lê as configurações e os resultados já gravados.

Saídas:
  numeros_etapa15.tex (pasta config.TEX)
Uso:   python etapa15_colapso_tc.py        (~5 s; precisa das etapas 1 e 5 prontas)
"""
import numpy as np
import config as C
import dados as D
from estilo import NumerosTex

NBOOT = 400
rng = np.random.default_rng(0)
LETRA = "abcd"


def binder(m):
    return 1 - (m ** 4).mean() / (3 * ((m ** 2).mean()) ** 2)


def u4_em_tc(L):
    """U4(T) das duas cadeias, interpolado em Tc; erro por bootstrap sobre as configurações."""
    d = D.carregar(L)
    T, m = d["T"], d["m"]
    por_T = [m[T == t] for t in C.TEMPS]
    U = np.array([binder(mt) for mt in por_T])
    bs = np.array([[binder(mt[rng.integers(0, len(mt), len(mt))]) for mt in por_T] for _ in range(NBOOT)])
    u = np.interp(C.TC, C.TEMPS, U)
    du = np.std([np.interp(C.TC, C.TEMPS, b) for b in bs])
    return u, du


def p_em_tc(nome, L, T_te):
    """<P>_T interpolado em Tc, com o erro padrão da média propagado pela interpolação."""
    r = D.ler_resultado(nome, L)
    P, dP = D.curva_P(T_te, r["p"])
    i = np.searchsorted(C.TEMPS, C.TC) - 1
    f = (C.TC - C.TEMPS[i]) / (C.TEMPS[i + 1] - C.TEMPS[i])
    p = (1 - f) * P[i] + f * P[i + 1]
    dp = np.hypot((1 - f) * dP[i], f * dP[i + 1])
    return p, dp


def escala_absm(L, d):
    """<|m|>(Tc) L^(beta/nu) e m* L^(beta/nu): o primeiro é constante, o segundo não."""
    dd = D.carregar(L)
    am = np.array([np.abs(dd["m"][dd["T"] == t]).mean() for t in C.TEMPS])
    a = np.interp(C.TC, C.TEMPS, am)
    # limiar aprendido: o |m| em que a logística em |m| cruza P = 1/2 (ela é monótona em |m|)
    r = D.ler_resultado("logreg_absm", L)
    x = np.abs(d["S_te"].reshape(len(d["S_te"]), -1).mean(1))
    o = np.argsort(x); x, p = x[o], r["p"][o]
    i = np.where((p[:-1] - 0.5) * (p[1:] - 0.5) < 0)[0][0]
    ms = x[i] + (x[i + 1] - x[i]) * (0.5 - p[i]) / (p[i + 1] - p[i])
    return a * L ** 0.125, ms * L ** 0.125


def espalhamento(v, dv):
    """Maior diferença entre os tamanhos, e o mesmo em unidades da barra de erro típica."""
    v, dv = np.asarray(v), np.asarray(dv)
    amp = v.max() - v.min()
    return amp, amp / np.median(dv)


def main():
    n = NumerosTex("etapa15")
    ref = {L: D.conjuntos(L) for L in C.LS}
    print(f"  tudo medido em T = Tc = {C.TC:.6f} (interpolação entre as duas temperaturas vizinhas)")

    u, du = zip(*[u4_em_tc(L) for L in C.LS])
    for L, a, b in zip(C.LS, u, du):
        n["CoU" + LETRA[C.LS.index(L)]] = f"{a:.3f}"
    ampU, sigU = espalhamento(u, du)
    n["CoUamp"], n["CoUsig"] = f"{ampU:.3f}", f"{sigU:.0f}"
    n["CoUerr"] = f"{np.median(du):.3f}"
    print("  U4(Tc)      " + "  ".join(f"{a:.3f}({b:.3f})" for a, b in zip(u, du))
          + f"   amplitude {ampU:.3f} = {sigU:.1f} barras")

    for nome, macro in (("logreg_absm", "Pm"), ("cnn", "Pc"), ("rf", "Pr")):
        p, dp = zip(*[p_em_tc(nome, L, ref[L]["T_te"]) for L in C.LS])
        for L, a in zip(C.LS, p):
            n["Co" + macro + LETRA[C.LS.index(L)]] = f"{a:.3f}"
        amp, sig = espalhamento(p, dp)
        n["Co" + macro + "amp"], n["Co" + macro + "sig"] = f"{amp:.3f}", f"{sig:.0f}"
        print(f"  <P>(Tc) {nome:12s} " + "  ".join(f"{a:.3f}({b:.3f})" for a, b in zip(p, dp))
              + f"   amplitude {amp:.3f} = {sig:.1f} barras")

    # a CNN: a média <P>(Tc) tende a f(u(Tc)), que depende da rede; a decisão P > 1/2 se desloca com L
    def media_em_tc(T_te, v):
        return np.interp(C.TC, C.TEMPS, [v[T_te == t].mean() for t in C.TEMPS])
    dec = [media_em_tc(ref[L]["T_te"], (D.ler_resultado("cnn", L)["p"] > 0.5).astype(float)) for L in C.LS]
    n["CoDeca"], n["CoDecd"] = f"{dec[0]:.2f}", f"{dec[-1]:.2f}"
    Lg = C.LS[-1]
    fs = [media_em_tc(ref[Lg]["T_te"], np.load(f"{C.DATA}sementes/cnn_L{Lg}_s{s}.npz")["p"].astype(float))
          for s in C.SEMENTES_REDES]
    n["CoSemMin"], n["CoSemMax"] = f"{min(fs):.2f}", f"{max(fs):.2f}"
    print("  fração com P>1/2 em Tc (CNN): " + "  ".join(f"{a:.3f}" for a in dec)
          + f"   | <P>(Tc), L={Lg}, dez sementes: {min(fs):.3f} a {max(fs):.3f}")

    # o primeiro argumento de Phi: a magnetização típica escala como L^(-beta/nu); o limiar, não
    esc = [escala_absm(L, ref[L]) for L in C.LS]
    for k, L in enumerate(C.LS):
        n["CoMag" + LETRA[k]] = f"{esc[k][0]:.3f}"
        n["CoLim" + LETRA[k]] = f"{esc[k][1]:.3f}"
    print("  <|m|>(Tc) L^(1/8): " + "  ".join(f"{a:.3f}" for a, _ in esc))
    print("  m*(L)     L^(1/8): " + "  ".join(f"{b:.3f}" for _, b in esc))

    # quantas temperaturas simuladas caem na janela de colapso usada pela etapa 5
    for nu, tag in ((1.0, "Um"), (0.6, "Meio")):
        c = [int((np.abs((C.TEMPS - C.TC) * L ** (1 / nu)) <= 1.5).sum()) for L in C.LS]
        n["CoJan" + tag + "Peq"], n["CoJan" + tag + "Grande"] = str(c[0]), str(c[-1])
        print(f"  temperaturas em |x|<=1,5 (nu={nu}): " + " ".join(f"L={L}:{k}" for L, k in zip(C.LS, c)))
    n.gravar()


if __name__ == "__main__":
    main()
