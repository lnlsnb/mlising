"""
dados.py — leitura dos conjuntos e ferramentas de análise comuns às etapas 3 a 6
================================================================================

  conjuntos(L)                 -> dicionário com treino (só longe de Tc), validação e teste (todas as T)
  curva_P(T, p)                -> média da saída do classificador por temperatura, com barra de erro
  cruzamento(Ts, P, dP)        -> T* onde P(T) = 1/2 (interpolação linear) e seu erro
  ajuste_Tc(Ls, Tstar, dT)     -> extrapolação T*(L) = Tc + a L^(-1/nu) com nu = 1 fixo (Onsager)

O PROTOCOLO (o coração metodológico do artigo):
  * treino: cadeia 0, apenas T <= 1.80 (rótulo 1, "ferro") e T >= 3.00 (rótulo 0, "para");
            20% destas configurações ficam de fora como VALIDAÇÃO (escolha de época/hiperparâmetros);
  * teste:  cadeia 1 (uma cadeia de Markov INDEPENDENTE), TODAS as temperaturas, inclusive
            a janela 1.80 < T < 3.00 que o classificador nunca viu.
  * rótulo "verdadeiro" para medir acurácia no teste: 1 se T < Tc (Onsager), 0 se T > Tc.
"""
import numpy as np
import config as C


def carregar(L):
    d = np.load(C.arquivo_dados(L))
    return {k: d[k] for k in d.files}


def conjuntos(L, semente=C.SEMENTE_ML):
    d = carregar(L)
    S, T, cad, m = d["S"], d["T"], d["cadeia"], d["m"]
    longe = (T <= C.T_TREINO_MAX_FERRO) | (T >= C.T_TREINO_MIN_PARA)
    itr = np.where((cad == 0) & longe)[0]
    rng = np.random.default_rng(semente)
    rng.shuffle(itr)
    nval = int(C.FRACAO_VALIDACAO * len(itr))
    iva, itr = itr[:nval], itr[nval:]
    ite = np.where(cad == 1)[0]
    rot = lambda idx: (T[idx] <= C.T_TREINO_MAX_FERRO).astype(np.int64)
    return {
        "L": L,
        "S_tr": S[itr], "y_tr": rot(itr), "T_tr": T[itr], "m_tr": m[itr],
        "S_va": S[iva], "y_va": rot(iva), "T_va": T[iva], "m_va": m[iva],
        "S_te": S[ite], "T_te": T[ite], "m_te": m[ite],
        "y_te": (T[ite] < C.TC).astype(np.int64),          # fase verdadeira (Onsager)
    }


def achatar(S):
    """(n, L, L) int8 -> (n, N) float32: o formato que o scikit-learn espera."""
    return S.reshape(len(S), -1).astype(np.float32)


def fixar_calibre(S):
    """'Fixação de calibre' Z2: multiplica cada configuração pelo sinal de sua magnetização,
    de modo que todas fiquem com m >= 0. Remove a simetria s -> -s 'à mão'."""
    sgn = np.sign(S.reshape(len(S), -1).sum(axis=1, dtype=np.int64))
    sgn[sgn == 0] = 1
    return S * sgn[:, None, None].astype(np.int8)


def curva_P(T, p, Ts=None):
    """<p>(T) e o erro padrão da média (as amostras de uma cadeia são ~independentes, tau ~ 1)."""
    Ts = C.TEMPS if Ts is None else Ts
    P = np.array([p[T == t].mean() for t in Ts])
    dP = np.array([p[T == t].std(ddof=1) / np.sqrt((T == t).sum()) for t in Ts])
    return P, dP


def cruzamento(Ts, P, dP=None, nivel=0.5, nboot=400, semente=0):
    """T* em que P(T) cruza `nivel` descendo (último ponto acima -> primeiro abaixo).
    Erro: bootstrap paramétrico (P_i -> P_i + dP_i * N(0,1))."""
    def um(Pv):
        acima = np.where(Pv >= nivel)[0]
        if len(acima) == 0 or acima[-1] == len(Pv) - 1:
            return np.nan
        i = acima[-1]
        return Ts[i] + (Ts[i + 1] - Ts[i]) * (Pv[i] - nivel) / (Pv[i] - Pv[i + 1])
    t0 = um(P)
    if dP is None:
        return t0, np.nan
    rng = np.random.default_rng(semente)
    bs = np.array([um(P + dP * rng.standard_normal(len(P))) for _ in range(nboot)])
    return t0, np.nanstd(bs)


def ajuste_Tc(Ls, Tstar, dT, nu=1.0):
    """Mínimos quadrados ponderados de T*(L) = Tc + a L^(-1/nu). Devolve (Tc, dTc, a)."""
    Ls, Tstar, dT = map(np.asarray, (Ls, Tstar, dT))
    x = Ls ** (-1.0 / nu)
    w = 1.0 / np.maximum(dT, 1e-4) ** 2
    A = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    coef = cov @ (A.T @ (w * Tstar))
    # erro inflado pelo qui-quadrado reduzido quando a reta em 1/L não descreve os pontos
    res = Tstar - A @ coef
    chi2r = (w * res ** 2).sum() / max(1, len(Ls) - 2)
    return coef[0], np.sqrt(cov[0, 0] * max(1.0, chi2r)), coef[1]


def acuracias(T, y, yhat):
    """Acurácia global, longe de Tc (|T-Tc| > 0.3) e na janela crítica (|T-Tc| <= 0.1)."""
    ok = (y == yhat)
    longe = np.abs(T - C.TC) > 0.3
    perto = np.abs(T - C.TC) <= 0.1
    return ok.mean(), ok[longe].mean(), ok[perto].mean()


# -------------------------------------------------------------------------------------------
# Resultados de cada classificador: guardamos SÓ a saída no conjunto de teste (+ custo), e todas
# as métricas são calculadas num lugar só (etapa5_comparacao.py). Assim nenhum modelo "ganha"
# por ter sido avaliado com uma régua diferente.
# -------------------------------------------------------------------------------------------
def arquivo_resultado(nome, L):
    return f"{C.DATA}res_{nome}_L{L}.npz"


def salvar_resultado(nome, L, p_te, npar, tempo, **extra):
    np.savez_compressed(arquivo_resultado(nome, L), p=np.asarray(p_te, np.float32),
                        npar=npar, tempo=tempo, **extra)


def ler_resultado(nome, L):
    r = np.load(arquivo_resultado(nome, L))
    return {k: r[k] for k in r.files}
