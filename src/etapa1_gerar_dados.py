"""
etapa1_gerar_dados.py — ETAPA 1: Monte Carlo -> conjunto de dados rotulado
==========================================================================

Para cada L em config.LS e cada T em config.TEMPS, roda DUAS cadeias de Markov independentes
(cadeia 0 = treino/validação, cadeia 1 = teste) e guarda AMOSTRAS_POR_CADEIA configurações de cada.

Saída:  ../dados/dataset_L{L}.npz  com
          S       (n, L, L) int8    as configurações (+1/-1)   <- entrada do aprendizado de máquina
          T       (n,)      float   temperatura de cada configuração
          cadeia  (n,)      int     0 = treino, 1 = teste
          m, e    (n,)      float   magnetização e energia por spin (para validar e interpretar)

Figuras (validação física dos dados, ANTES de qualquer ML):
  fig02_dados.pdf        instantâneos + <|m|>, e, c, chi' contra T, com a solução exata de Onsager
  fig03_autocorrelacao   Metropolis puro x protocolo usado aqui: tempo de autocorrelação contra T
                         (dados/autocorrelacao_L32.npz; fica no guia, não no artigo)

Uso:  python etapa1_gerar_dados.py [--refazer]       (~5 min em 2 núcleos; sem refazer os dados, ~2 min)
"""
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
import config as C
import ising_mc as mc
from estilo import (plt, salvar, rotulo, linha_tc, sem_eixos, NumerosTex, LARGURA, COLUNA, COR_L, MARCA_L,
                    COR_VAZA, COR_HONESTO, INK, INK2)

REFAZER = "--refazer" in sys.argv
num = NumerosTex("etapa1")


def _tarefa(args):
    L, T, cadeia, seed = args
    S = mc.amostrar(L, T, C.AMOSTRAS_POR_CADEIA, C.VARREDURAS_ENTRE_AMOSTRAS, C.VARREDURAS_TERMALIZACAO, seed)
    return L, T, cadeia, S


def gerar(L):
    tarefas = [(L, T, c, C.SEMENTE_BASE + 1000 * L + 10 * k + c)
               for k, T in enumerate(C.TEMPS) for c in (0, 1)]
    with Pool() as p:
        res = p.map(_tarefa, tarefas, chunksize=2)
    S = np.concatenate([r[3] for r in res])
    T = np.concatenate([np.full(len(r[3]), r[1]) for r in res])
    cad = np.concatenate([np.full(len(r[3]), r[2], np.int8) for r in res])
    np.savez_compressed(C.arquivo_dados(L), S=S, T=T, cadeia=cad,
                        m=mc.magnetizacao(S), e=mc.energia(S))
    print(f"  L={L}: {len(S)} configurações -> {C.arquivo_dados(L)}")


def fig_dados():
    dg = np.load(C.arquivo_dados(max(C.LS)))
    fig = plt.figure(figsize=(LARGURA, 3.75))
    cima, baixo = fig.subfigures(2, 1, height_ratios=[1, 1.08])
    # (a-c) três configurações do maior tamanho; no quarto espaço, a legenda dos quatro gráficos de baixo
    axs = cima.subplots(1, 4)
    for k, (Tm, nome) in enumerate([(1.5, "ordenada"), (C.TC, "perto de $T_c$"), (3.0, "desordenada")]):
        Tsel = C.TEMPS[np.argmin(np.abs(C.TEMPS - Tm))]
        idx = np.where((dg["T"] == Tsel) & (dg["cadeia"] == 1))[0][5]
        axs[k].imshow(dg["S"][idx], cmap="gray_r", vmin=-1, vmax=1, interpolation="nearest")
        sem_eixos(axs[k])
        rotulo(axs[k], "abc"[k], f"$T={Tsel:.3f}$, {nome}")
    TT = np.linspace(0.9, 3.7, 600)
    axb = baixo.subplots(1, 4)
    linhas = []
    for L in C.LS:
        d = np.load(C.arquivo_dados(L))
        N = L * L
        Ts = C.TEMPS
        am = np.array([np.abs(d["m"][d["T"] == t]).mean() for t in Ts])
        ee = np.array([d["e"][d["T"] == t].mean() for t in Ts])
        cc = np.array([N * d["e"][d["T"] == t].var() / t ** 2 for t in Ts])
        xp = np.array([N * (d["m"][d["T"] == t] ** 2).mean() / t for t in Ts])
        for ax, y in zip(axb, [am, ee, cc, xp]):
            h, = ax.plot(Ts, y, MARCA_L[L] + "-", ms=2.2, lw=0.8, color=COR_L[L], label=f"$L={L}$")
        linhas.append(h)
    h, = axb[0].plot(TT, mc.m_onsager(TT), color=INK, lw=1.3, label="exata, rede infinita")
    axb[1].plot(TT, mc.e_onsager(TT), color=INK, lw=1.3)
    linhas.append(h)
    for ax, letra, lab in zip(axb, "defg", [r"$\langle|m|\rangle$", r"energia por spin $\langle e\rangle$",
                                            r"$c=N\,\mathrm{var}(e)/T^2$", r"$\chi'=N\langle m^2\rangle/T$"]):
        linha_tc(ax, C.TC)
        ax.set_xlabel("$T$"); ax.set_xticks([1, 2, 3])
        rotulo(ax, letra, lab)
    axb[3].set_yscale("log")
    axs[3].axis("off")
    axs[3].legend(handles=linhas, loc="center left", title=f"(a–c) $L={max(C.LS)}$; preto: $+1$,\nbranco: $-1$\n\n(d–g) os quatro tamanhos:",
                  title_fontsize=7.8, alignment="left", bbox_to_anchor=(-0.05, 0.5))
    salvar(fig, "fig02_dados")


def _tau_metropolis(args):
    """tau_int de |m| numa cadeia longa de Metropolis (uma configuração por varredura)."""
    L, T, n, semente = args
    return mc.tempo_autocorrelacao(np.abs(mc.serie_m_metropolis(L, T, n, 5000, semente)))


def medir_autocorrelacao():
    """Metropolis com uma configuração por varredura x o protocolo usado aqui, L = 32.
    A cadeia de Metropolis precisa ser MUITO mais longa que o próprio tempo de autocorrelação: com 6 mil
    varreduras, tau_int em Tc sai perto de 100; com 8 cadeias de 500 mil, ele se estabiliza perto de 170."""
    arq = f"{C.DATA}autocorrelacao_L32.npz"
    if os.path.exists(arq) and not REFAZER:
        return dict(np.load(arq))
    L, ncad = 32, 8
    Ts = np.array([1.5, 2.0, 2.2, C.TC, 2.4, 2.6, 3.0])
    n = [500_000 if T == C.TC else 100_000 for T in Ts]            # longe de Tc o tempo é curto e basta menos
    tarefas = [(L, T, n[k], C.SEMENTE_BASE + 100 * k + c) for k, T in enumerate(Ts) for c in range(ncad)]
    with Pool() as p:
        tau = np.array(p.map(_tau_metropolis, tarefas, chunksize=1)).reshape(len(Ts), ncad)
    nosso = []
    for k, T in enumerate(Ts):
        Sw = mc.amostrar(L, T, 2000, C.VARREDURAS_ENTRE_AMOSTRAS, 300, 31 + k)
        nosso.append(mc.tempo_autocorrelacao(np.abs(mc.magnetizacao(Sw))))
    r = dict(T=Ts, metro=tau.mean(1), dmetro=tau.std(1, ddof=1) / np.sqrt(ncad), nosso=np.array(nosso))
    np.savez(arq, **r)
    return r


def fig_autocorrelacao():
    r = medir_autocorrelacao()
    fig, ax = plt.subplots(figsize=(COLUNA * 1.25, 2.9))
    ax.errorbar(r["T"], r["metro"], r["dmetro"], fmt="s-", ms=4, color=COR_VAZA, label="Metropolis, uma configuração por varredura")
    ax.plot(r["T"], r["nosso"], "o-", ms=4, color=COR_HONESTO, label="este trabalho: Wolff + Metropolis, a cada 2 varreduras")
    ax.axhline(0.5, color=INK2, ls=":", lw=0.9)
    linha_tc(ax, C.TC)
    ax.set_yscale("log"); ax.set_ylim(0.28, 400)
    ax.set_xlabel("$T$"); ax.set_ylabel(r"$\tau_{\rm int}$ de $|m|$ (em amostras)")
    ax.text(1.5, 0.45, "amostras independentes: 1/2", ha="left", va="top", fontsize=7.8, color=INK2)
    fig.legend(loc="outside lower center", ncols=1)
    salvar(fig, "fig03_autocorrelacao")
    k = int(np.argmin(np.abs(r["T"] - C.TC)))
    num["TauMetroTc"] = f"{r['metro'][k]:.0f}"
    num["TauMetroErro"] = f"{r['dmetro'][k]:.0f}"
    num["TauNossoTc"] = f"{r['nosso'][k]:.2f}"
    print(f"  tau_int em Tc, L=32: Metropolis {r['metro'][k]:.1f} ± {r['dmetro'][k]:.1f}; este trabalho {r['nosso'][k]:.2f}")


if __name__ == "__main__":
    t0 = time.time()
    for L in C.LS:
        if REFAZER or not os.path.exists(C.arquivo_dados(L)):
            gerar(L)
    fig_dados()
    fig_autocorrelacao()
    num["NTemps"] = str(len(C.TEMPS))
    num["NAmostras"] = str(C.AMOSTRAS_POR_CADEIA)
    num["NTotalL"] = f"{2 * len(C.TEMPS) * C.AMOSTRAS_POR_CADEIA:,}".replace(",", r"\,")
    num["Lista"] = ", ".join(map(str, C.LS))
    num.gravar()
    print(f"etapa 1 concluída em {time.time() - t0:.0f} s")
