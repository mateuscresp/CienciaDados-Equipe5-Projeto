# Resultados

Esta pasta guarda os resultados de **duas etapas do projeto**, com protocolos diferentes. Para o relatório e a apresentação, valem apenas os resultados da **grade final**.

## Grade final (resultados do relatório)

Protocolo: 10 folds estratificados e agrupados por posto, kNN com configuração padrão, 1.620 combinações de pré-processamento. Gerados por `src/grade_preproc.py` e `src/analise_extras.py`.

| Arquivo | Conteúdo |
|---|---|
| `experimentos_preproc.csv` | Os 1.620 experimentos (média e desvio de cada métrica, tempo), ordenados por F1 macro |
| `preproc/melhor_roc.png` | Curvas ROC (one-vs-rest) do melhor modelo, média dos 10 folds |
| `preproc/melhor_matriz_confusao_media.png` e `.csv` | Matriz de confusão média entre os folds |
| `preproc/melhor_metricas_por_fold.csv` | Métricas do melhor modelo em cada um dos 10 folds |
| `preproc/baseline_10folds.csv` | Baselines Dummy no mesmo protocolo |
| `preproc/testes_wilcoxon.csv` | Melhor modelo contra variantes de um fator (Wilcoxon pareado por fold, correção de Holm) |
| `preproc/erros_por_posto.csv`, `erros_por_meses_ausentes.csv`, `erros_por_regiao.csv` | Análise de erros do melhor modelo |
| `preproc/fig_efeito_tecnicas.png`, `fig_erro_meses_ausentes.png` | Figuras do relatório |

## Fase 1 (estudo complementar de hiperparâmetros)

Protocolo anterior: **5 folds**, 360 experimentos que variam também k, pesos e distância do kNN (`src/experimentos.py`). O alvo já usa o mapeamento de mesorregiões corrigido na issue #4. **Não são os resultados finais do projeto**; ficam como histórico.

| Arquivo | Conteúdo |
|---|---|
| `experimentos_knn.csv` | Os 360 experimentos da fase 1 |
| `matriz_confusao.csv` e `.png` | Matriz de confusão (uma só, agregada) do melhor modelo da fase 1 |
| `relatorio_melhor.txt` | Precisão, recall e F1 por mesorregião do melhor modelo da fase 1 |
| `figuras/experimentos_fator_*.png` | Efeito de cada fator na grade de 360 experimentos |

## Análise exploratória

`figuras/eda_*.png`: distribuição das classes, boxplots por mês e mesorregião e correlação entre os meses (gerados por `src/eda_graficos.py`).
