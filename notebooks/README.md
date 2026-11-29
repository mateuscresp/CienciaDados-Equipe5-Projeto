# Notebooks

Os notebooks documentam o desenvolvimento do projeto (EDA, limpeza e a **fase 1** de experimentos). A **reprodução oficial dos resultados finais** é feita pelo script `src/grade_preproc.py` (ver o README da raiz do repositório). A numeração dos arquivos é histórica e não indica a ordem de leitura; use a tabela abaixo.

| Notebook | Etapa | O que faz |
|---|---|---|
| `00_Projeto_Final_Colab.ipynb` | Entrega | **Notebook de reprodução (Colab):** clona o repositório, mostra a tabela dos 1.620 experimentos, a ROC e a matriz de confusão média, e tem um teste rápido opcional |
| `01_EDA_Checkpoint.ipynb` | EDA | Carga dos dados, distribuição das classes, sazonalidade da chuva e correlação entre os meses |
| `05_Limpeza.ipynb` | Dados | Conferência do mapeamento município → mesorregião (issue #4), outliers e duplicatas |
| `05_Ausentes.ipynb` | Dados | Análise dos valores ausentes ("-"): padrão por mês e região |
| `02_Modelagem_KNN.ipynb` | Fase 1 | Protocolo inicial: grade de 360 experimentos (k, pesos, distância, imputação, normalização) |
| `03_Experimentos_Extras.ipynb` | Fase 1 | Testes por tema: imputar zero, outliers, normalizadores, seleção, PCA e balanceamento |
| `06_Analise_Experimentos.ipynb` | Fase 1 | Análise da grade de 360 experimentos e da EDA (issue #6), usando as figuras de `results/figuras/` |
| `02_Testes_Notebook.ipynb` | Auxiliar | Testes auxiliares durante o desenvolvimento |

Para executar um notebook, rode "Restart & run all" com o diretório de trabalho na **raiz do repositório** (alguns notebooks leem `data/raw/...` a partir da raiz).
