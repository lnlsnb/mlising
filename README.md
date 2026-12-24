[![O que uma rede neural realmente aprende sobre o modelo de Ising?](docs/img/cartao.png)](https://lnlsnb.github.io/mlising/)

# O que uma rede neural realmente aprende sobre o modelo de Ising?

**Simetria, escala de tamanho finito e armadilhas do aprendizado de máquina**

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lnlsnb/mlising/blob/main/notebooks/mlising_colab.ipynb)
[![Licença: CC BY-NC 4.0](https://img.shields.io/badge/licen%C3%A7a-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/deed.pt_BR)
[![Página do projeto](https://img.shields.io/badge/p%C3%A1gina-lnlsnb.github.io%2Fmlising-3b6fb6.svg)](https://lnlsnb.github.io/mlising/)

| | |
|---|---|
| **Autor** | Lenilson Torres Brito |
| **Instituição** | Departamento de Física, Universidade Estadual do Piauí (UESPI), Teresina, PI, Brasil |
| **ORCID** | [0009-0006-3890-0495](https://orcid.org/0009-0006-3890-0495) |
| **Versão** | 2.0, de <!-- DATA -->24/12/2026<!-- /DATA --> |
| **DOI (Zenodo)** | <!-- DOI -->[10.5281/zenodo.25600637](https://doi.org/10.5281/zenodo.25600637)<!-- /DOI --> |
| **Licença** | [CC BY-NC 4.0](LICENSE): cite a fonte; uso comercial não permitido |

## Sobre

Classificar configurações do modelo de Ising em "ordenadas" e "desordenadas" virou o "olá, mundo" do
aprendizado de máquina em física, e quase sempre funciona. Este material pergunta **por que** funciona e
**o que** é aprendido, traduzindo cada passo do aprendizado de máquina para a linguagem da mecânica estatística.

Aqui estão **o código completo, os dados e as figuras** do artigo *"O que uma rede neural realmente aprende sobre o modelo de Ising? Simetria,
escala de tamanho finito e armadilhas do aprendizado de máquina"*, de Lenilson Torres Brito (2026),
e um caderno didático que roda no navegador.

## Comece por aqui

1. Clique em **[Abrir no Colab](https://colab.research.google.com/github/lnlsnb/mlising/blob/main/notebooks/mlising_colab.ipynb)** (só precisa de uma conta Google).
2. No Colab: **Ambiente de execução → Executar tudo**. O caderno gera os próprios dados com Monte Carlo e
   refaz todas as análises em poucos minutos (cerca de 5 min no Colab).
3. Mude parâmetros e rode os blocos de novo: cada bloco é independente. Há exercícios no final.

## O que tem no caderno

| Bloco | Pergunta | Ideia física |
|---|---|---|
| 1 | Como gerar bons dados? | Monte Carlo (Wolff + Metropolis), duas cadeias independentes por temperatura |
| 2 | Os dados estão certos? | solução exata de Onsager e Yang; cumulante de Binder |
| 3 | Quantas amostras são independentes? | desaceleração crítica; tempo de autocorrelação |
| 4 | O que a PCA encontra sem rótulos? | 1º componente = magnetização; autovalores = fator de estrutura (FFT) |
| 5 | Por que um neurônio falha? | simetria Z₂ (s → −s) e memorização; sinal fixado e \|m\| |
| 6 | Como dois neurônios resolvem? | a rede constrói uma função par de m |
| 7 | De onde vem o platô do treino? | paisagem de perda; quebra da simetria entre neurônios |
| 8 | O que uma CNN mede? | a energia (observável local), não \|m\| |
| 9 | Onde a rede "vê" a transição? | limiar m* no intervalo vazio; viés (m*/B)^(1/β), pequeno porque β = 1/8 |
| 10 | A saída da rede escala como o Binder? | teste direto em T = Tc |
| 11 | Dá para enganar a acurácia? | vazamento de dados por autocorrelação da cadeia de Markov (10 pares) |

<p align="center">
  <img src="docs/img/bloco5_simetria.png" width="48%" alt="Bloco 5">
  <img src="docs/img/bloco8_cnn_energia.png" width="48%" alt="Bloco 8">
</p>

## Estrutura do repositório

```
mlising/
├── notebooks/
│   └── mlising_colab.ipynb   caderno didático (Google Colab ou Jupyter); gera os próprios dados
├── src/                      programas do artigo: uma etapa por pergunta; parâmetros só em config.py
├── dados/                    configurações de Monte Carlo e saídas dos modelos (75 MB)
│   ├── dataset_L*.npz        L = 16, 32, 64, 128: 52 temperaturas × 2 cadeias × 300 configurações
│   ├── res_*.npz             saídas de cada modelo no conjunto de teste
│   ├── sementes/             dez sementes de treino por rede
│   ├── limiar/               séries de m para L = 16 a 1024
│   └── vazamento/            pares de cadeias do teste de vazamento de dados
├── figuras/                  figuras em PDF e PNG
├── docs/                     página do projeto: https://lnlsnb.github.io/mlising/
├── Makefile                  atalhos para refazer os resultados
├── environment.yml           ambiente conda; environment-lock.yml: versões exatas usadas no artigo
├── requirements.txt          bibliotecas para rodar só o caderno
├── CITATION.cff              como citar (botão "Cite this repository" do GitHub)
└── LICENSE                   CC BY-NC 4.0
```

## Refazer os resultados do artigo

```bash
git clone https://github.com/lnlsnb/mlising.git
cd mlising
mamba env create -f environment.yml && mamba activate mlising
make ambiente        # confere as bibliotecas
make rapido          # etapas 12 a 15, só leem dados/ (~2 min)
make figuras         # etapas 1 a 8 (~15 min em 2 núcleos; não precisa de placa de vídeo)
```

| Programa (`src/`) | O que faz | Figura do artigo |
|---|---|---|
| `etapa1_gerar_dados` | Monte Carlo e validação contra Onsager | 2 |
| `etapa2_pca` | PCA e fator de estrutura | 4, 5 |
| `etapa3_linear` | regressão logística e simetria Z₂ | 6 |
| `etapa4_redes` | redes densas e convolucional (PyTorch) | 8 |
| `etapa5_comparacao` | todos os modelos nas mesmas condições; T*(L) | 10, 11 |
| `etapa6_vazamento`, `etapa11`, `etapa11b` | vazamento de dados | 15 |
| `etapa7_beta_fluxo` | roteiro do trabalho; papel do expoente β | 1, 12 |
| `etapa8_binder_paisagem` | cumulante de Binder; paisagem de perda | 3, 9 |
| `etapa9_sementes`, `etapa13_sementes_fss` | variância entre sementes de treino | 13 |
| `etapa10_limiar_L_grande` | classificador-limiar até L = 1024 | 16 |
| `etapa12_teto` | melhor acurácia possível na janela crítica | — |
| `etapa14_cnn_energia` | o que a rede convolucional mede | 14 |
| `etapa15_colapso_tc` | invariância de escala em T = T_c | — |

A regressão logística é levada até a convergência (tolerância de 10⁻⁸, em precisão dupla). Com a tolerância padrão do
scikit-learn o ajuste para antes, e os pesos mudam com a versão da biblioteca (ver o Apêndice D do artigo).

Para usar configurações do seu próprio Monte Carlo em C ou Fortran, veja `src/importar_externo.py`.

## Rodar só o caderno no seu computador

```bash
pip install -r requirements.txt
jupyter lab notebooks/mlising_colab.ipynb
```

## Como citar

Se este material ajudou na sua aula, no seu TCC, na sua dissertação ou na sua pesquisa, **cite-o**: a citação é a
condição da licença.

**ABNT**

> BRITO, Lenilson Torres. **mlising**: o que uma rede neural realmente aprende sobre o modelo de Ising: código, dados e
> caderno didático. Versão 2.0. [S. l.]: Zenodo, 2026. DOI: <!-- DOI -->[10.5281/zenodo.25600637](https://doi.org/10.5281/zenodo.25600637)<!-- /DOI -->. Disponível em:
> https://github.com/lnlsnb/mlising. Acesso em: dia mês ano.

**BibTeX**

```bibtex
@misc{brito2026mlising,
  author       = {Brito, Lenilson Torres},
  title        = {mlising: o que uma rede neural realmente aprende sobre o modelo de {Ising}},
  year         = {2026},
  note         = {Código, dados e caderno didático, versão 2.0},
  howpublished = {\url{https://github.com/lnlsnb/mlising}},
  doi          = {10.5281/zenodo.25600637}
}
```

**Artigo:** <!-- ARTIGO -->BRITO, Lenilson Torres. *O que uma rede neural realmente aprende sobre o modelo de Ising? Simetria, escala de tamanho finito e armadilhas do aprendizado de máquina*. 2026. A referência completa, com o DOI da revista, entrará aqui depois da publicação.<!-- /ARTIGO -->

O botão **"Cite this repository"**, na lateral direita desta página, gera a citação em APA e BibTeX a partir do
arquivo `CITATION.cff`.

## Licença

[Creative Commons Atribuição-NãoComercial 4.0 Internacional (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/deed.pt_BR):
o código, os dados, as figuras e os textos deste repositório podem ser copiados, adaptados e compartilhados em
estudos, aulas, TCCs, dissertações, teses e artigos, **desde que a fonte seja citada**. **O uso comercial não é
permitido.** Veja o arquivo [LICENSE](LICENSE).

## Contato

Lenilson Torres Brito, leuespi@gmail.com
