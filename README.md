# Classificando a mesorregião de Pernambuco pela chuva mensal (kNN)

Projeto da disciplina **CIN0208 – Ciência de Dados** (CIn/UFPE, 2026.2, profa. Juscimara G. Avelino) — **Equipe 5**

**Equipe:** Gabriel Bueno, José Ricardo Torres, Mateus Henrique, Randell Almeida, Eric Nunes

## Problema

Dados os **12 totais mensais de chuva** de um posto pluviométrico em um ano, a qual das 5 mesorregiões de Pernambuco ele pertence (Sertão, Agreste, Mata, Metropolitana do Recife e São Francisco)? É um problema de **classificação** resolvido com **k-Nearest Neighbors (kNN)**.

Uma aplicação possível é conferir ou completar a mesorregião de postos com cadastro incerto, usando só o regime de chuva.

## Dados

- Arquivo: `data/raw/Dataset APAC - Página1.csv` (fonte: APAC, Agência Pernambucana de Águas e Clima).
- **5.104 registros** posto × ano (2010–2025, 319 postos) e **12 atributos** (chuva mensal, em mm).
- Alvo: `Mesorregiao` (5 classes), derivada do município do posto (`src/meso_map.py`, com 6 municípios corrigidos na issue #4).
- Classes desbalanceadas: Agreste 30,7%, Sertão 29,8%, Mata 20,1%, Metropolitana 9,7% e São Francisco 9,7%. Por isso a métrica principal é o **F1 macro**.
- O "-" no CSV é **dado ausente**. 31% dos registros (1.562) têm os 12 meses vazios.

## Como reproduzir

Ambiente: **Python 3.13** (testado em 3.13.18, Google Colab). Rode sempre a partir da raiz do repositório.

```bash
git clone https://github.com/mateuscresp/CienciaDados-Equipe5-Projeto.git
cd CienciaDados-Equipe5-Projeto
pip install -r requirements.txt
python src/grade_preproc.py --etapa tudo
```

No Google Colab, use as mesmas linhas com `!` na frente (`!git clone ...`, `%cd CienciaDados-Equipe5-Projeto`, `!pip install -r requirements.txt`, `!python src/grade_preproc.py --etapa tudo`).

- `--etapa tudo` roda a grade completa (1.620 experimentos) e gera a matriz de confusão média e a curva ROC do melhor modelo. **O tempo depende da máquina** (de cerca de 45 min a 2 h). Ele regrava `results/experimentos_preproc.csv` e `results/preproc/`, que já estão versionados com os resultados do relatório.
- **Teste rápido** (cerca de 1 min), sem sobrescrever os resultados oficiais:
  ```bash
  python src/grade_preproc.py --etapa grade --amostra 40 --saida results/teste_rapido.csv
  ```
- Etapas separadas: `--etapa grade` (só os experimentos) e `--etapa melhor` (só as figuras, a partir do CSV já gerado).
- Análises complementares (baseline, testes de significância e erros por posto, rápido): `python src/analise_extras.py`.

**Notebook de reprodução (Google Colab):** `notebooks/00_Projeto_Final_Colab.ipynb` clona este repositório, instala as dependências, mostra a tabela dos experimentos, a ROC e a matriz de confusão média, e tem uma célula opcional com o teste rápido. Link do Colab: [Abrir no Colab](https://colab.research.google.com/github/mateuscresp/CienciaDados-Equipe5-Projeto/blob/main/notebooks/00_Projeto_Final_Colab.ipynb)

## Protocolo experimental

- **Validação cruzada com 10 folds**, `StratifiedGroupKFold` (estratificada, com shuffle e semente 42), **agrupada por posto**: o mesmo posto, em anos diferentes, nunca aparece no treino e no teste ao mesmo tempo.
- **Pipeline** (imblearn): imputação → normalização → seleção de atributos → PCA → balanceamento → kNN. Tudo é ajustado só com o treino de cada fold. A única regra aplicada antes da divisão é descartar linhas com muitos meses vazios, que olha apenas os atributos e não o alvo.
- **kNN com configuração padrão em todos os experimentos** (k=5, pesos uniformes, distância euclidiana). Cada experimento é uma combinação de pré-processamento.
- **Métricas** (média ± desvio entre os folds): acurácia, acurácia balanceada, F1 macro, **AUC** (one-vs-rest, macro) e F1 e recall do São Francisco. Também geramos a **matriz de confusão média** e as **curvas ROC** do melhor modelo.

### Grade de experimentos: 1.620 combinações

| Etapa | Variações | Qtde |
|---|---|---|
| Ausentes: limite de meses vazios | até 4, até 6, sem limite | 3 |
| Ausentes: imputação | mediana, KNNImputer, zero | 3 |
| Normalização | sem, Min-Max, Z-score | 3 |
| Seleção de atributos | todos (12), importância (9), correlação (8), top-50% (6), top-25% (3) | 5 |
| Redução de dimensionalidade | sem PCA, PCA 90%, 95%, 99% | 4 |
| Balanceamento | sem, oversampling, undersampling | 3 |

Total: 3 × 3 × 3 × 5 × 4 × 3 = **1.620**, dos quais 1.283 têm resultados distintos entre si. Encoding de variáveis categóricas não se aplica, porque os 12 atributos são numéricos.

## Resultados

**Melhor configuração:** até 6 meses vazios (3.337 instâncias), imputação por zero, sem normalização, todos os 12 atributos, sem PCA e sem balanceamento.

| Métrica (média ± desvio, 10 folds) | Valor |
|---|---|
| F1 macro | 0,707 ± 0,061 |
| AUC (OvR macro) | 0,913 ± 0,023 |
| Acurácia | 0,741 ± 0,051 |
| Acurácia balanceada | 0,708 ± 0,065 |
| F1 / recall do São Francisco | 0,587 / 0,575 |

Os 10 melhores experimentos ficam entre 0,688 e 0,707 de F1 macro, dentro do desvio entre folds. O melhor modelo é, portanto, um entre vários equivalentes. Como ele foi escolhido nos mesmos folds em que foi avaliado, o valor é um pouco otimista.

**Efeito de cada técnica** (mudando um fator por vez a partir da melhor configuração):

| Técnica | F1 macro | Leitura |
|---|---|---|
| Sem limite de meses vazios | 0,565 (melhor entre as combinações sem limite; 0,550 com as outras escolhas iguais à melhor) | Maior efeito: linhas quase vazias prejudicam |
| Imputação por mediana / KNNImputer | 0,667 / 0,685 | O zero é melhor; o KNNImputer é ~6× mais lento |
| Z-score / Min-Max | 0,700 / 0,694 | Praticamente sem efeito (atributos já em mm) |
| Seleção: importância / top-50% / correlação / top-25% | 0,689 / 0,639 / 0,621 / 0,501 | Piora: todos os meses carregam informação |
| PCA 99% / 95% / 90% | 0,701 / 0,702 / 0,665 | Equivalente ou pior |
| Oversampling / undersampling | 0,675 / 0,665 | F1 cai, mas o recall do São Francisco sobe de 0,58 para ~0,75 |

**Onde o modelo erra:** os erros se concentram entre regiões vizinhas de perfil de chuva parecido. A maior confusão é São Francisco → Sertão (cerca de 35% dos casos do São Francisco), seguida de Mata → Agreste.

## Estrutura do repositório

```
data/raw/             dados brutos (não editar)
src/
  grade_preproc.py    grade final: 1.620 experimentos, 10 folds, AUC, matriz média e ROC
  analise_extras.py   baseline, testes de significância (Wilcoxon) e análise de erros por posto
  data.py             leitura dos dados e separação X, y, grupos
  meso_map.py         município → mesorregião
  eda_graficos.py     gráficos da EDA
  experimentos.py     estudo complementar (fase 1): 360 experimentos de hiperparâmetros do kNN
results/
  experimentos_preproc.csv   resultado dos 1.620 experimentos (grade final)
  preproc/                   melhor modelo (ROC, matriz média, métricas por fold) e análises complementares
  figuras/                   EDA (eda_*) e gráficos da fase 1 (experimentos_fator_*)
  experimentos_knn.csv, matriz_confusao.*, relatorio_melhor.txt   FASE 1 (5 folds, 360 experimentos): complementares, não são os resultados finais
  README.md                  explica qual arquivo pertence a qual protocolo
notebooks/            00_Projeto_Final_Colab.ipynb (reprodução) e análises da EDA e da fase 1 (ver notebooks/README.md)
docs/                 decisões de método, divisão de temas, issues e análises complementares
relatorio/            relatório final e apresentação (PDF)
```

## Estudo complementar (fase 1): hiperparâmetros do kNN

Antes da grade final, a equipe avaliou 360 experimentos variando também k, pesos e distância (5 folds, `python src/experimentos.py`). O melhor resultado (F1 macro 0,711) é praticamente igual ao da grade final com kNN padrão (0,707), o que indica que o pré-processamento pesa mais do que o ajuste dos hiperparâmetros. Esses resultados e os notebooks correspondentes são mantidos como histórico do trabalho.

## Documentação

- `docs/decisoes.md`: decisões de método e pendências.
- `docs/analise_encoding_balanceamento.md`: análise complementar de encoding e balanceamento (fase 1).
- `docs/divisao_de_temas.md` e `docs/issues_detalhadas.md`: divisão do trabalho e detalhe das issues.
