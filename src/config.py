"""
config.py — TODOS os parâmetros do projeto num só lugar
=======================================================

Regra: nenhum outro script define números "mágicos". Se você quiser mudar os tamanhos de rede,
as temperaturas ou o intervalo de treino, mude AQUI e rode tudo de novo (roda_tudo.py).

Unidades: k_B = 1, J = 1. "Temperatura" significa k_B T / J (NÃO é Kelvin).
"""
import os

import numpy as np

# --- Física ---------------------------------------------------------------------------
TC = 2.0 / np.log(1.0 + np.sqrt(2.0))      # 2.269185... (Onsager / Kramers–Wannier)

# --- Tamanhos de rede -----------------------------------------------------------------
LS = [16, 32, 64, 128]                      # L x L, contorno periódico

# --- Temperaturas ---------------------------------------------------------------------
# grade grossa longe de Tc + grade fina na região crítica (onde a física e os erros moram)
TEMPS = np.round(np.concatenate([
    np.arange(1.00, 1.85, 0.10),            # fase ordenada
    np.linspace(1.90, 2.725, 34),           # região crítica (passo fino 0.025, de 1.900 a 2.725)
    # linspace, e não arange: o extremo 2.725 entra sem depender de arredondamento de ponto flutuante
    np.arange(2.80, 3.65, 0.10),            # fase desordenada
]), 4)

# --- Treino supervisionado: SÓ longe de Tc --------------------------------------------
# O classificador nunca vê configurações da região crítica. A "janela proibida" é
# propositalmente ASSIMÉTRICA em torno de Tc (para que o acerto não venha de simetria trivial).
T_TREINO_MAX_FERRO = 1.80                   # rótulo 1 (ferro) se T <= 1.80
T_TREINO_MIN_PARA = 3.00                    # rótulo 0 (para)  se T >= 3.00

# --- Monte Carlo ----------------------------------------------------------------------
AMOSTRAS_POR_CADEIA = 300                   # configurações salvas por temperatura e por cadeia
VARREDURAS_ENTRE_AMOSTRAS = 2               # "varreduras equivalentes" (Wolff + Metropolis) entre amostras
VARREDURAS_TERMALIZACAO = 500
# duas cadeias INDEPENDENTES por temperatura: cadeia 0 -> conjunto de treino/validação,
# cadeia 1 -> conjunto de teste. Nunca separe amostras consecutivas de UMA cadeia em treino e teste
# (vazamento de dados; ver etapa6_vazamento.py).
CADEIAS = {"treino": 0, "teste": 1}
SEMENTE_BASE = 20261014

# --- Aprendizado ----------------------------------------------------------------------
SEMENTE_ML = 7
FRACAO_VALIDACAO = 0.2                      # tirada da cadeia de treino (para early stopping/hiperparâmetros)
# épocas e taxas de aprendizado (Adam) de cada rede da etapa 4 — escolhidas olhando a perda de
# VALIDAÇÃO (nunca o teste). A mlp2 precisa de mais épocas: começa num platô simétrico (ver texto).
EPOCAS = {"mlp2": 150, "mlp100": 80, "cnn": 15}
TAXA = {"mlp2": 1e-2, "mlp100": 1e-3, "cnn": 1e-3}
AUMENTO_DE_DADOS = True
ESCALA_TAXA_MLP2 = True                     # candidata extra de lr ~ 1/N para L > 32 (etapa4_redes.taxa)
SEMENTES_MLP2 = 2                           # mlp2: (2 taxas) x (2 sementes), escolha pela validação

# --- estudos de robustez (etapas 9 a 12) -----------------------------------------
SEMENTES_REDES = list(range(10))            # etapa 9: sementes de treino independentes por rede
LS_GRANDE = [16, 32, 64, 128, 256, 512, 1024]   # etapa 10: limiar em |m| para L grande (só a série de m)
TEMPS_GRANDE = np.round(np.concatenate([                                  # em torno de Tc:
    np.arange(2.100, 2.2399, 0.010),        # abaixo (grade grossa)
    np.arange(2.240, 2.3199, 0.0025),       # janela fina, onde T*(L) mora para L grande
    np.arange(2.320, 2.4601, 0.010)]), 4)   # acima (necessário para L = 16, 32)
AMOSTRAS_GRANDE = 400                       # amostras de m por (L, T) na etapa 10
LIMIARES = [0.30, 0.49, 0.60, 0.70]         # m* testados na etapa 10 (0.49 = o da logística em |m| em L=128)
PARES_VAZAMENTO = 10                        # etapa 11: pares de cadeias independentes

# --- Pastas ---------------------------------------------------------------------------
DATA, FIG = "../dados/", "../figuras/"
# números e tabelas em LaTeX: vão para artigo/ se a pasta existir; senão, para resultados/
_SAIDA = "../artigo/" if os.path.isdir("../artigo") else "../resultados/"
TEX, TAB = _SAIDA + "numeros/", _SAIDA + "tabelas/"


def arquivo_dados(L):
    return f"{DATA}dataset_L{L}.npz"
