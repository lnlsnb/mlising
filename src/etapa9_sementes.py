"""
etapa9_sementes.py — ETAPA 9: QUANTO O RESULTADO DE UMA REDE DEPENDE DA SEMENTE DE TREINO?
================================================================================================

Nas etapas 4 e 5 cada rede (mlp2, mlp100, CNN) é treinada UMA vez (semente 7). Fica a pergunta:
"a CNN é melhor que a floresta aleatória, ou foi sorte da semente?". Esta etapa responde.

Para cada tamanho L e cada semente s em config.SEMENTES_REDES (padrão: 0..9):
  * treina mlp2, mlp100 e CNN exatamente como a etapa 4 (mesmos dados, mesma validação);
  * treina também o "mlp100_sem_aum": a MESMA mlp100 em PyTorch, mas SEM aumento de dados.
    É o controle para a frase da Seção 7 "a diferença não é a biblioteca, é o protocolo".
  * guarda só a saída no conjunto de teste em dados/sementes/<modelo>_L<L>_s<s>.npz (CACHE: se o
    computador desligar, rode de novo e ele continua de onde parou).

Depois calcula, para cada modelo: acurácia longe/janela (média e desvio entre sementes), T*(L) e a
extrapolação de Tc POR SEMENTE, e grava:
  * numeros_etapa9.tex (pasta config.TEX)   (macros usadas no texto)
  * tab_sementes.tex (pasta config.TAB)     (tabela pronta para o artigo)

Uso:   python etapa9_sementes.py                 # todas as sementes de config.py
       python etapa9_sementes.py --sementes 3    # só as 3 primeiras (teste rápido)
       python etapa9_sementes.py --so-analise    # não treina nada, só refaz números/tabela
Tempo: ~8-10 min por semente num computador de 4 núcleos (L = 16..128) -> ~1h30 para 10 sementes.
"""
import os
import sys
import time
import argparse
import numpy as np
import config as C
import dados as D
import etapa4_redes as R
from estilo import NumerosTex, com_erro, virgula_tex

PASTA = f"{C.DATA}sementes/"
MODELOS = ["mlp2", "mlp100", "cnn", "mlp100_sem_aum"]
ROTULO = {"mlp2": "mlp2", "mlp100": "mlp100", "cnn": "CNN",
          "mlp100_sem_aum": "mlp100, sem aumento"}


def arquivo(nome, L, s):
    return f"{PASTA}{nome}_L{L}_s{s}.npz"


def treinar_tudo(sementes):
    os.makedirs(PASTA, exist_ok=True)
    for s in sementes:
        for L in C.LS:
            d = None
            for nome in MODELOS:
                arq = arquivo(nome, L, s)
                if os.path.exists(arq):          # cache: já feito
                    continue
                d = d or D.conjuntos(L)          # a MESMA divisão treino/validação/teste da etapa 4
                base = "mlp100" if nome == "mlp100_sem_aum" else nome
                aum = False if nome == "mlp100_sem_aum" else None
                t0 = time.time()
                # semente 1000*s: os candidatos da mlp2 (s, s+1) nunca coincidem entre sementes
                modelo, _ = R.treinar_selecionado(base, L, d, semente=1000 * s, aum=aum)
                p = R.prever(modelo, d["S_te"])
                np.savez_compressed(arq, p=p.astype(np.float32), tempo=time.time() - t0)
                acc = ((p > 0.5) == d["y_te"]).mean()
                print(f"  semente {s:2d}  L={L:4d}  {nome:15s} {time.time() - t0:6.1f} s  acc={acc:.3f}", flush=True)


def analisar():
    ref = {L: D.conjuntos(L) for L in C.LS}
    num = NumerosTex("etapa9")
    linhas = []
    for nome in MODELOS:
        sems = sorted({int(f.split("_s")[-1][:-4]) for f in os.listdir(PASTA)
                       if f.startswith(nome + "_L") and f.endswith(".npz")})
        sems = [s for s in sems if all(os.path.exists(arquivo(nome, L, s)) for L in C.LS)]
        if not sems:
            continue
        longe, janela, Tcs = [], [], []
        for s in sems:
            Ts, dTs = [], []
            for L in C.LS:
                d = ref[L]
                p = np.load(arquivo(nome, L, s))["p"]
                if L == 32:
                    _, al, aj = D.acuracias(d["T_te"], d["y_te"], (p > 0.5).astype(int))
                    longe.append(100 * al); janela.append(100 * aj)
                P, dP = D.curva_P(d["T_te"], p)
                t, dt = D.cruzamento(C.TEMPS, P, dP)
                Ts.append(t); dTs.append(dt)
            if np.all(np.isfinite(Ts)):
                Tcs.append(D.ajuste_Tc(C.LS, Ts, dTs)[0])
        longe, janela, Tcs = map(np.array, (longe, janela, Tcs))
        dp = lambda x: x.std(ddof=1) if len(x) > 1 else np.nan
        tag = {"mlp2": "MlpDois", "mlp100": "MlpCem", "cnn": "CNN", "mlp100_sem_aum": "MlpCemSemAum"}[nome]
        # \ensuremath{} -> o número funciona tanto no texto quanto dentro de $...$ (evita o erro
        # "Missing $ inserted" do LaTeX quando entra o \pm)
        def casas(x, c):
            # se o desvio arredondado der 0 (ex.: "99.6 \\pm 0.0"), usa mais uma ou duas casas;
            # se o desvio for exatamente zero (todas as sementes iguais), não escreve \\pm
            if len(x) < 2 or dp(x) == 0:
                return c
            for k in (c, c + 1, c + 2):
                if round(dp(x), k) > 0:
                    return k
            return c + 2
        def fmt(x, c):
            k = casas(x, c)
            pm = f" \\pm {dp(x):.{k}f}" if (len(x) > 1 and dp(x) > 0) else ""
            return "\\ensuremath{" + f"{x.mean():.{k}f}" + pm + "}"
        num[f"SemAccJan{tag}"] = fmt(janela, 1)
        num[f"SemAccLonge{tag}"] = fmt(longe, 1)
        if len(Tcs):
            num[f"SemTc{tag}"] = fmt(Tcs, 3)
        linhas.append((ROTULO[nome], len(sems), longe, janela, Tcs))
        print(f"  {nome:15s} {len(sems):2d} sementes  longe={longe.mean():.1f}±{dp(longe):.1f}  "
              f"janela={janela.mean():.1f}±{dp(janela):.1f}  Tc={Tcs.mean() if len(Tcs) else np.nan:.4f}"
              f"±{dp(Tcs) if len(Tcs) else np.nan:.4f}")
    num["NSementes"] = str(max(l[1] for l in linhas)) if linhas else "0"
    num.gravar()
    # tabela LaTeX
    os.makedirs(C.TAB, exist_ok=True)
    with open(f"{C.TAB}tab_sementes.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n")
        fh.write("Modelo & Longe (\\%) & Janela (\\%) & $\\Tc$ extrapolada\\\\\n\\midrule\n")
        for rot, n, lo, ja, tc in linhas:
            ms = lambda x, c: fmt(x, c).replace("\\ensuremath{", "$").rstrip("}") + "$"   # mesma regra do texto
            tcs = ms(tc, 3) if len(tc) else "---"
            fh.write(virgula_tex(f"{rot} & {ms(lo, 1)} & {ms(ja, 1)} & {tcs}\\\\\n"))   # vírgula
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(f"  tabela -> {C.TAB}tab_sementes.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sementes", type=int, default=len(C.SEMENTES_REDES))
    ap.add_argument("--so-analise", action="store_true")
    a = ap.parse_args()
    if not a.so_analise:
        treinar_tudo(C.SEMENTES_REDES[:a.sementes])
    analisar()
