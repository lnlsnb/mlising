"""
etapa7_beta_fluxo.py — ETAPA 7: por que o Ising 2D é "fácil" para o classificador (beta = 1/8)
                                  + o diagrama de fluxo do projeto (feito em matplotlib, sem TikZ)
================================================================================================

As etapas 3-5 mostram que a logística em |m| e as redes densas acabam sendo, na prática, um LIMIAR em |m|:
"ferro" se |m| > m*, com m* ~ 0.5 fixado pelos dados de treino (a CNN é um limiar em energia: etapa 14). No limite termodinâmico esse limiar
"erra" a temperatura crítica por Delta T = Tc - T_th, onde m(T_th) = m*. Com m ~ B t^beta
(t = 1 - T/Tc):    t_th = (m*/B)^(1/beta).
  * Ising 2D:    beta = 1/8   ->  (0.5)^8 ~ 0.004: o limiar cai praticamente EM cima de Tc;
  * Ising 3D:    beta ~ 0.326 ->  erro de alguns por cento;
  * campo médio: beta = 1/2   ->  erro de ~8%.
Ou seja: parte do "sucesso" do aprendizado de máquina no Ising 2D é um presente do expoente beta = 1/8,
e não mérito do algoritmo. Isso é física, e é a ressalva honesta que o artigo faz.

Figuras: fig14_beta, fig01_fluxo         Uso: python etapa7_beta_fluxo.py   (segundos)
"""
import numpy as np
from scipy.optimize import brentq
import config as C
import ising_mc as mc
from estilo import plt, salvar, rotulo, linha_tc, NumerosTex, LARGURA, COLUNA, COR_M, COR_M_TXT, INK, INK2

num = NumerosTex("etapa7")
COR_3D, COR_CM = "#1a5cf0", "#c2185b"        # Ising 3D; campo médio (o Ising 2D exato é preto)
BETA_3D, B_3D = 0.3265, 1.69       # termo dominante para a rede cúbica simples (aproximado)


def m_2d(tau):                     # tau = T/Tc
    return mc.m_onsager(np.asarray(tau) * C.TC)


def m_3d(tau):
    t = np.clip(1 - np.asarray(tau, float), 0, None)
    return np.minimum(1.0, B_3D * t ** BETA_3D)


def m_cm(tau):
    """Campo médio (Curie-Weiss): m = tanh(m / tau)."""
    out = []
    for x in np.atleast_1d(tau):
        out.append(0.0 if x >= 1 else brentq(lambda m: m - np.tanh(m / x), 1e-9, 1.0))
    return np.array(out)


def tau_limiar(f, mstar):
    return brentq(lambda x: f(np.array([x]))[0] - mstar, 0.2, 1 - 1e-14, xtol=1e-16)


def fig_beta():
    fig, axs = plt.subplots(2, 1, figsize=(COLUNA, 4.0))
    tau = np.concatenate([np.linspace(0.5, 0.99, 300), 1 - np.geomspace(1e-2, 1e-9, 300), [1.0, 1.1]])
    mstar = 0.49
    est = [(m_2d, "Ising 2D", INK, "-", "o"), (m_3d, "Ising 3D", COR_3D, "--", "s"),
           (m_cm, "campo médio", COR_CM, "-.", "^")]
    a, b = axs
    a.axhline(mstar, color=COR_M, lw=1)
    a.text(0.505, mstar - 0.015, f"limiar $m^*={mstar}$", fontsize=7.8, color=COR_M_TXT, va="top")
    linha_tc(a, 1)
    for k, (f, rot, cor, ls, marca) in enumerate(est):
        tt_ = tau[tau > 0.86] if f is m_3d else tau          # 3D: só o termo dominante, perto de Tc
        a.plot(tt_, f(tt_), color=cor, ls=ls)
        tt = tau_limiar(f, mstar)
        a.plot([tt], [mstar], marca, color=cor, ms=5.5, zorder=4)
        num[["DTdois", "DTtres", "DTcm"][k]] = f"{100 * (1 - tt):.2g}"
    a.text(0.74, 1.06, r"Ising 2D, $\beta=1/8$", fontsize=7.8, va="center", ha="center")
    a.annotate(r"Ising 3D, $\beta\approx0.326$", (0.945, m_3d(np.array([0.945]))[0]), xytext=(0.765, 0.66), fontsize=7.8,
               color=COR_3D, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=COR_3D, lw=0.6))
    a.text(0.80, 0.30, "campo médio,\n$\\beta=1/2$", fontsize=7.8, color=COR_CM, ha="center", va="center")
    a.set_xlim(0.49, 1.08); a.set_ylim(-0.03, 1.12)
    a.set_xlabel("$T/T_c$"); a.set_ylabel("$m_0(T)$")
    rotulo(a, "a", "onde a magnetização cruza o limiar")

    ms = np.linspace(0.1, 0.95, 86)
    b.axvline(mstar, color=COR_M, lw=1)
    for f, rot, cor, ls, marca in est:
        erro = [100 * (1 - tau_limiar(f, x)) for x in ms]
        b.semilogy(ms, erro, color=cor, ls=ls, marker=marca, markevery=[], label=rot)
        b.plot([mstar], [100 * (1 - tau_limiar(f, mstar))], marca, color=cor, ms=5.5, zorder=4)
    b.legend(loc="lower right", handlelength=2.4)
    b.set_yticks([1e-6, 1e-4, 1e-2, 1, 100]); b.set_yticklabels(["$10^{-6}$", "$10^{-4}$", "0.01", "1", "100"])
    b.set_xlabel("limiar $m^*$"); b.set_ylabel(r"$(T_c-T_{\rm lim})/T_c$ (%)")
    rotulo(b, "b", "o erro que esse limiar custa")
    salvar(fig, "fig14_beta")
    num["MEstrela"] = f"{mstar}"
    num["ErroDoisFaixa"] = f"{100 * (1 - tau_limiar(m_2d, 0.8)):.1f}"
    # comprimento de correlação exato (Onsager) acima de Tc: 1/xi = ln coth(K) - 2K. Citado na Seção 7 em T = 2,30
    K = 1 / 2.30
    num["XiJanela"] = f"{1 / (np.log(1 / np.tanh(K)) - 2 * K):.0f}"


def fig_fluxo():
    """O roteiro do artigo: em cada caixa, a etapa, a seção em que está e o resultado físico."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(LARGURA, 2.16), layout="none")
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 6.85); ax.set_ylim(0, 2.16); ax.axis("off")

    def caixa(x, y, w, h, titulo, secao, linhas, cor, borda):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=cor, ec=borda, lw=0.9))
        ax.text(x + 0.08, y + h - 0.08, titulo, ha="left", va="top", fontsize=8.6, color=borda, weight="bold")
        ax.text(x + w - 0.07, y + h - 0.09, secao, ha="right", va="top", fontsize=7.2, color=borda)
        ax.text(x + 0.08, y + h - 0.29, linhas, ha="left", va="top", fontsize=7.8, color=INK, linespacing=1.32)

    def seta(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=INK2, lw=1.0, shrinkA=0, shrinkB=0))

    azul, ocre, verde, roxo, verm = ("#e3eefe", "#1a56c4"), ("#fff1d1", "#9a6200"), ("#def6e8", "#0b7d44"), \
                                    ("#f2e4fa", "#7a1a9c"), ("#fde4e7", "#c01f35")
    x = [0.03, 1.78, 3.53, 5.22]; w = [1.56, 1.56, 1.50, 1.60]
    yb, yc, h = 0.03, 1.17, 0.96
    caixa(x[0], 0.53, w[0], 1.10, "Dados", "Seção 3", "Monte Carlo (Wolff)\n$L=16$ a $128$\n52 temperaturas\n"
          "2 cadeias independentes\nem cada $T$", *azul)
    caixa(x[1], yc, w[1], h, "Sem rótulos", "Seção 4", "PCA: a maior variância\né a da magnetização;\nautovalores: $S(\\mathbf{k})$", *ocre)
    caixa(x[1], yb, w[1], h, "Com rótulos", "Seções 5 e 6", "treino na cadeia 0,\nsó $T\\leq1.80$ e $T\\geq3.00$\n"
          "1 neurônio: falha ($\\mathbb{Z}_2$)\nredes: aprendem um limiar", *ocre)
    caixa(x[2], yc, w[2], h, "Armadilhas", "Seções 8 e 9", "uma só semente de treino\namostras correlacionadas\nno treino e no teste", *verm)
    caixa(x[2], yb, w[2], h, "Teste", "Seção 7", "cadeia 1, todas as $T$\nsaída média $\\langle P\\rangle_T$\nqual é o teto\nda acurácia?", *verde)
    caixa(x[3], yb, w[3], h, "Escala com $L$", "Seção 8", "$T^*(L)$ onde $\\langle P\\rangle_T=1/2$\nlimiar em $|m|$: $T^*\\to T_{\\rm lim}$\n"
          "CNN (energia): $T^*\\to T_e$", *roxo)
    caixa(x[3], yc, w[3], h, "Valor exato", "Seção 2", "$T_c=2.269185$ (Onsager)\n$T_{\\rm lim}$, em que $m_0=m^*$\n$T_e$, em que $u=e^*$", "#f0efec", "#4a4945")
    m = lambda y: y + h / 2
    seta(x[0] + w[0], 1.28, x[1] - 0.02, m(yc) - 0.12); seta(x[0] + w[0], 0.86, x[1] - 0.02, m(yb) + 0.12)
    seta(x[1] + w[1], m(yb), x[2] - 0.02, m(yb)); seta(x[2] + w[2], m(yb), x[3] - 0.02, m(yb))
    seta(x[2] + w[2] / 2, yc, x[2] + w[2] / 2, yb + h + 0.02)
    ax.annotate("", xy=(x[3] + w[3] / 2, yc), xytext=(x[3] + w[3] / 2, yb + h),
                arrowprops=dict(arrowstyle="<|-|>,head_width=0.16,head_length=0.32", color=INK2, lw=1.0, shrinkA=0, shrinkB=0))
    salvar(fig, "fig01_fluxo")


if __name__ == "__main__":
    fig_beta()
    fig_fluxo()
    num.gravar()
