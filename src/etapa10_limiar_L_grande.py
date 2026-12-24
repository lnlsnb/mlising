"""
etapa10_limiar_L_grande.py — ETAPA 10: PARA ONDE VAI T*(L) QUANDO L CRESCE DE VERDADE?
==========================================================================================

O problema que esta etapa resolve:
  A Seção 8 do artigo prevê que um classificador-limiar, P = 1 se |m| > m*, tem T*(L) -> T_lim,
  com T_lim LIGEIRAMENTE ABAIXO de Tc (viés (m*/B)^(1/beta), 0.07% para m* = 0.49). Mas o ajuste
  T* = Tc + a/L com L = 16..128 dava Tc = 2.284, ACIMA de Tc. Quem está certo?

A saída de um classificador-limiar só depende de |m|. Então NÃO precisamos guardar configurações
nem treinar nada: basta a série temporal de m, que o Monte Carlo (Wolff) produz rápido mesmo para
L = 512 ou 1024. Para cada L e T numa janela fina em torno de Tc calculamos
        <P>_T = fração de amostras com |m| > m*,
e daí T*(L) para vários limiares m* (config.LIMIARES). A previsão da teoria (Seção 8):
  * para L pequeno, T*(L) > Tc (o primeiro argumento m* L^{1/8} ainda é pequeno);
  * T*(L) CRUZA Tc perto de L ~ (1/m*)^8 (L ~ 300 para m* = 0.49) e converge para T_lim < Tc.
  Ou seja: a extrapolação linear em 1/L a partir de L <= 128 erra o LADO da convergência.

Saídas:
  dados/limiar/m_L<L>_T<T>.npy          série de m (cache; rode de novo para continuar)
  figuras/fig15_limiar_L_grande.pdf/png
  numeros_etapa10.tex (pasta config.TEX)

Uso:   python etapa10_limiar_L_grande.py              # todos os L de config.LS_GRANDE
       python etapa10_limiar_L_grande.py --Lmax 256   # teste rápido
       python etapa10_limiar_L_grande.py --nucleos 4  # processos em paralelo (padrão: todos - 1)
Tempo: L <= 512 ~ 15 min em 4 núcleos; L = 1024 acrescenta ~30-60 min.
"""
import os
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import brentq
import config as C
import ising_mc as mc
from estilo import plt, salvar, rotulo, linha_tc, NumerosTex, com_erro, COLUNA

PASTA = f"{C.DATA}limiar/"


def arq(L, T):
    return f"{PASTA}m_L{L}_T{T:.4f}.npy"


def tarefa(args):
    """Uma cadeia de Wolff+Metropolis em (L, T): devolve só a magnetização de cada amostra."""
    L, T, n, semente = args
    if os.path.exists(arq(L, T)):
        return L, T, "cache"
    S = mc.amostrar(L, T, n, intervalo=C.VARREDURAS_ENTRE_AMOSTRAS, n_term=C.VARREDURAS_TERMALIZACAO,
                    seed=semente)
    m = S.reshape(n, -1).mean(axis=1, dtype=np.float64)
    np.save(arq(L, T), m.astype(np.float32))
    return L, T, "ok"


def gerar(Ls, nucleos):
    os.makedirs(PASTA, exist_ok=True)
    jobs = [(L, float(T), C.AMOSTRAS_GRANDE, C.SEMENTE_BASE + 7919 * L + k)
            for L in Ls for k, T in enumerate(C.TEMPS_GRANDE)]
    # cada processo guarda n configurações L x L (int8) na memória: para L = 1024 são ~400 MB.
    # Rodamos um tamanho de cada vez, com no máximo os processos que cabem em metade da RAM.
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        ram = 8 * 1024**3
    for L in sorted({j[0] for j in jobs}, reverse=True):
        jl = [j for j in jobs if j[0] == L]
        cabem = max(1, int(0.5 * ram / (1.3 * C.AMOSTRAS_GRANDE * L * L)))
        n_proc = min(nucleos, cabem)
        print(f"  L={L}: {len(jl)} temperaturas, {n_proc} processos em paralelo", flush=True)
        with ProcessPoolExecutor(max_workers=n_proc) as ex:
            for L_, T, st in ex.map(tarefa, jl):
                if st == "ok":
                    print(f"  L={L_:5d} T={T:.4f} pronto", flush=True)


def T_lim(mstar):
    """Temperatura em que a magnetização espontânea EXATA (Yang) vale m*."""
    return brentq(lambda T: mc.m_onsager(T) - mstar, 1.0, C.TC - 1e-12)


def Tstar(L, mstar, nboot=400, rng=None):
    Ts = C.TEMPS_GRANDE
    P = np.array([(np.abs(np.load(arq(L, T))) > mstar).mean() for T in Ts])
    n = np.array([len(np.load(arq(L, T))) for T in Ts])
    dP = np.sqrt(np.clip(P * (1 - P), 1.0 / n, None) / n)      # erro binomial (amostras ~independentes)

    def um(Pv):
        acima = np.where(Pv >= 0.5)[0]
        if len(acima) == 0 or acima[-1] == len(Pv) - 1:
            return np.nan
        i = acima[-1]
        return Ts[i] + (Ts[i + 1] - Ts[i]) * (Pv[i] - 0.5) / (Pv[i] - Pv[i + 1])
    rng = rng or np.random.default_rng(0)
    bs = np.array([um(np.clip(P + dP * rng.standard_normal(len(P)), 0, 1)) for _ in range(nboot)])
    return um(P), np.nanstd(bs), P


def analisar(Ls):
    num = NumerosTex("etapa10")
    res = {}
    for ms in C.LIMIARES:
        res[ms] = np.array([Tstar(L, ms)[:2] for L in Ls])
        print(f"  m* = {ms:.2f}  T_lim = {T_lim(ms):.5f}  T*(L): " +
              "  ".join(f"{L}:{t:.4f}" for L, (t, _) in zip(Ls, res[ms])))
    ms0 = 0.49
    r0 = res[ms0]
    # ajuste "ingênuo" (só L <= 128, forma Tc + a/L), como na Seção 8
    from dados import ajuste_Tc
    pequenos = [i for i, L in enumerate(Ls) if L <= 128 and np.isfinite(r0[i, 0])]
    Tc_ing, _, a_ing = ajuste_Tc([Ls[i] for i in pequenos], r0[pequenos, 0], r0[pequenos, 1])
    # primeiro L em que T*(L) < Tc
    abaixo = [L for L, (t, _) in zip(Ls, r0) if np.isfinite(t) and t < C.TC]
    num["LimLmax"] = str(Ls[-1])
    num["LimTlim"] = f"{T_lim(ms0):.4f}"
    num["LimTsLmax"] = com_erro(*r0[-1])
    num["LimTcIngenuo"] = f"{Tc_ing:.3f}"
    num["LimLcruza"] = str(abaixo[0]) if abaixo else f"> {Ls[-1]}"
    num.gravar()

    # ---- figura ---------------------------------------------------------------------
    from estilo import eixo_L
    cores = ["#00a6a6", "#e69a00", "#d7263d", "#4b2a9a"]                  # uma cor para cada limiar; âmbar = o da logística
    marcas = ["o", "D", "s", "^"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(COLUNA, 4.2))
    x = 1.0 / np.array(Ls, float)
    linha_tc(a, C.TC, "y")
    xs = np.linspace(0, x[pequenos].max(), 50)
    a.plot(xs, Tc_ing + a_ing * xs, color=cores[1], lw=0.9, ls="-.")
    for k, ms in enumerate(C.LIMIARES):
        r = res[ms]
        a.errorbar(x, r[:, 0], r[:, 1], fmt=marcas[k] + "-", ms=3.6, lw=1, color=cores[k], label=f"$m^*={ms:.2f}$")
        a.plot([-0.0035, 0.0], [T_lim(ms)] * 2, color=cores[k], lw=2.2, solid_capstyle="butt")       # T_lim de cada limiar, na borda
        b.plot(Ls, (r[:, 0] - T_lim(ms)) / C.TC * 100, marcas[k] + "-", ms=3.6, lw=1, color=cores[k])
    a.set_xlim(-0.0035, 0.066); a.set_xticks([0, 1 / 64, 1 / 32, 1 / 16]); a.set_xticklabels(["0", "1/64", "1/32", "1/16"])
    a.set_xlabel("$1/L$"); a.set_ylabel("$T^*(L)$")
    a.legend(loc="upper left", bbox_to_anchor=(0.03, 1.0))
    b.set_xscale("log", base=2); b.set_yscale("log"); eixo_L(b, Ls)
    b.set_yticks([0.01, 0.1, 1, 10]); b.set_yticklabels(["0.01", "0.1", "1", "10"])
    b.set_xlabel("$L$"); b.set_ylabel(r"$(T^*(L)-T_{\rm lim})/T_c$ (%)")
    rotulo(a, "a", "$T^*(L)$ de um limiar fixo em $|m|$")
    rotulo(b, "b", "a distância até $T_{\\rm lim}$ só diminui")
    salvar(fig, "fig15_limiar_L_grande")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lmax", type=int, default=max(C.LS_GRANDE))
    ap.add_argument("--nucleos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--so-analise", action="store_true")
    a = ap.parse_args()
    Ls = [L for L in C.LS_GRANDE if L <= a.Lmax]
    if not a.so_analise:
        gerar(Ls, a.nucleos)
    analisar(Ls)
