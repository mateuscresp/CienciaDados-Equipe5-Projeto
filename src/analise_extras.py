"""Análises complementares da melhor configuração (rigor estatístico e análise de erros).

Usa o MESMO protocolo de src/grade_preproc.py (10 folds, StratifiedGroupKFold por posto,
seed 42), então os números são diretamente comparáveis com results/experimentos_preproc.csv.

Gera em results/preproc/:
  baseline_10folds.csv        baselines Dummy no mesmo protocolo (10 folds, mesmas instâncias)
  testes_wilcoxon.csv         melhor modelo x variantes de um fator (Wilcoxon pareado por fold,
                              correção de Holm para 13 comparações)
  erros_por_posto.csv         taxa de erro do melhor modelo por posto
  erros_por_meses_ausentes.csv, erros_por_regiao.csv
  fig_efeito_tecnicas.png     variação de F1 macro de cada variante contra o melhor modelo
  fig_erro_meses_ausentes.png taxa de erro segundo o número de meses vazios do registro

Uso (da raiz do repositório):  python src/analise_extras.py
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipe

from data import carregar
from grade_preproc import (SEED, avaliar_folds, carregar_dados, filtrar,
                           folds_do_subconjunto, montar_pipe)

MELHOR = ('zero', 'sem', 'todos', None, 'sem')   # imputador, scaler, seleção, PCA, balanceamento
LIMITE = 6                                       # máx. de meses vazios da melhor configuração

VARIANTES = [
    ('Seleção: importância (9 meses)', ('zero', 'sem', 'importancia', None, 'sem')),
    ('Seleção: top-50% (6 meses)',     ('zero', 'sem', 'top50', None, 'sem')),
    ('Seleção: correlação (8 meses)',  ('zero', 'sem', 'correlacao', None, 'sem')),
    ('Seleção: top-25% (3 meses)',     ('zero', 'sem', 'top25', None, 'sem')),
    ('PCA 99%',                        ('zero', 'sem', 'todos', 0.99, 'sem')),
    ('PCA 95%',                        ('zero', 'sem', 'todos', 0.95, 'sem')),
    ('PCA 90%',                        ('zero', 'sem', 'todos', 0.90, 'sem')),
    ('Balanceamento: oversampling',    ('zero', 'sem', 'todos', None, 'over')),
    ('Balanceamento: undersampling',   ('zero', 'sem', 'todos', None, 'under')),
    ('Normalização: Z-score',          ('zero', 'zscore', 'todos', None, 'sem')),
    ('Normalização: Min-Max',          ('zero', 'minmax', 'todos', None, 'sem')),
    ('Imputação: mediana',             ('mediana', 'sem', 'todos', None, 'sem')),
    ('Imputação: KNNImputer',          ('knn', 'sem', 'todos', None, 'sem')),
]
METRICAS = ['acc', 'bal_acc', 'f1_macro', 'auc', 'f1_sf', 'recall_sf']


def curto(s):
    return (s.str.replace(' Pernambucana', '', regex=False).str.replace(' Pernambucano', '', regex=False)
             .str.replace(' do Recife', '', regex=False))


def resumo(d):
    return {m: f"{d[m].mean():.3f} ± {d[m].std():.3f}" for m in METRICAS}


def main(csv, pasta):
    warnings.filterwarnings('ignore')
    os.makedirs(pasta, exist_ok=True)
    df = carregar(csv).dropna(subset=['Mesorregiao'])
    X, y, g = filtrar(*carregar_dados(csv), LIMITE)
    classes = sorted(y.unique())
    splits = folds_do_subconjunto(X, y, g)
    melhor, preds = avaliar_folds(montar_pipe(*MELHOR), X, y, splits, classes, guardar_pred=True)

    # ---- 1) baselines no mesmo protocolo ------------------------------------------------
    linhas = []
    for nome, est in [('Dummy (classe mais frequente)', DummyClassifier(strategy='most_frequent')),
                      ('Dummy (sorteio pelas proporções)', DummyClassifier(strategy='stratified', random_state=SEED))]:
        pipe = SkPipe([('imp', SimpleImputer(strategy='constant', fill_value=0)), ('m', est)])
        d, _ = avaliar_folds(pipe, X, y, splits, classes)
        linhas.append(dict(modelo=nome, **resumo(d)))
    linhas.append(dict(modelo='kNN (melhor configuração)', **resumo(melhor)))
    pd.DataFrame(linhas).to_csv(os.path.join(pasta, 'baseline_10folds.csv'), index=False)
    print(pd.DataFrame(linhas).to_string(index=False))

    # ---- 2) Wilcoxon pareado por fold + correção de Holm -----------------------------------
    res = []
    for nome, cfg in VARIANTES:
        d, _ = avaliar_folds(montar_pipe(*cfg), X, y, splits, classes)
        dif = d.f1_macro.values - melhor.f1_macro.values
        try:
            p = wilcoxon(d.f1_macro.values, melhor.f1_macro.values).pvalue
        except ValueError:
            p = 1.0
        res.append(dict(variante=nome, f1_macro=d.f1_macro.mean(), delta_vs_melhor=dif.mean(),
                        folds_pior=int((dif < 0).sum()), folds_melhor=int((dif > 0).sum()),
                        p_wilcoxon=p, recall_sf=d.recall_sf.mean(), auc=d.auc.mean()))
    t = pd.DataFrame(res)
    m = len(t)
    ordem = t.p_wilcoxon.argsort().values
    holm, corrente = np.empty(m), 0.0
    for rank, i in enumerate(ordem):
        corrente = max(corrente, (m - rank) * t.p_wilcoxon.iloc[i])
        holm[i] = min(1.0, corrente)
    t['p_holm'] = holm
    t['significativo_5pct'] = np.where(t.p_holm < 0.05, 'sim', 'não')
    t.round(4).to_csv(os.path.join(pasta, 'testes_wilcoxon.csv'), index=False)
    print(t.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    tt = t.sort_values('delta_vs_melhor')
    cores = ['#c0392b' if s == 'sim' else '#95a5a6' for s in tt.significativo_5pct]
    ax.barh(tt.variante, tt.delta_vs_melhor, color=cores)
    ax.axvline(0, color='k', lw=1)
    ax.set_xlabel('Variação do F1 macro em relação ao melhor modelo (média de 10 folds)')
    ax.set_title('Efeito de cada técnica (vermelho: diferença significativa, Wilcoxon + Holm, p < 0,05)')
    ax.title.set_fontsize(10)
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, 'fig_efeito_tecnicas.png'), dpi=150)
    plt.close()

    # ---- 3) análise de erros por posto, por meses ausentes e por região -------------------
    linhas = []
    for te, yte, pred, _, _ in preds:
        linhas.append(pd.DataFrame({'idx': X.index[te], 'real': yte, 'previsto': pred}))
    r = pd.concat(linhas).set_index('idx').join(df[['Código', 'Posto', 'Cidade', 'Ano', 'Meses ausentes']])
    r['erro'] = (r.real != r.previsto).astype(int)
    r['real'], r['previsto'] = curto(r.real), curto(r.previsto)

    p = (r.groupby(['Código', 'Posto', 'real'])
          .agg(anos=('erro', 'size'), erros=('erro', 'sum'), taxa_erro=('erro', 'mean'),
               mais_previsto=('previsto', lambda s: s.value_counts().index[0]))
          .reset_index().sort_values(['taxa_erro', 'anos'], ascending=False))
    p.round(3).to_csv(os.path.join(pasta, 'erros_por_posto.csv'), index=False)
    ps = p.sort_values('erros', ascending=False)
    cum = ps.erros.cumsum() / ps.erros.sum()
    print(f"\nPostos: {len(p)} | sem nenhum erro: {(p.erros == 0).sum()} | erro em 100% dos anos: "
          f"{(p.taxa_erro == 1).sum()} | taxa de erro > 50%: {(p.taxa_erro > 0.5).sum()}")
    for k in (0.1, 0.2, 0.3):
        n = int(round(k * len(ps)))
        print(f"  {int(k * 100)}% dos postos ({n}) concentram {cum.iloc[n - 1] * 100:.0f}% dos erros")

    em = r.groupby('Meses ausentes').erro.agg(registros='size', taxa_erro='mean').round(3)
    em.to_csv(os.path.join(pasta, 'erros_por_meses_ausentes.csv'))
    er = r.groupby('real').erro.agg(registros='size', taxa_erro='mean').round(3)
    er.to_csv(os.path.join(pasta, 'erros_por_regiao.csv'))
    print(em.to_string()); print(er.to_string())

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(em.index.astype(str), em.taxa_erro * 100, color='#2c7a7b')
    for i, (n, v) in enumerate(zip(em.registros, em.taxa_erro)):
        ax.text(i, v * 100 + 0.8, f"{v * 100:.0f}%\n(n={n})", ha='center', fontsize=8)
    ax.set_xlabel('Número de meses vazios no registro')
    ax.set_ylabel('Taxa de erro (%)')
    ax.set_ylim(0, 50)
    ax.set_title('Registros com mais meses vazios são mais difíceis de classificar')
    ax.title.set_fontsize(10)
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, 'fig_erro_meses_ausentes.png'), dpi=150)
    plt.close()
    print(f"\nSalvo em {pasta}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='data/raw/Dataset APAC - Página1.csv')
    ap.add_argument('--pasta', default='results/preproc')
    a = ap.parse_args()
    main(a.csv, a.pasta)
