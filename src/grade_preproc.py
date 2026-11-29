"""Grade de experimentos de PRÉ-PROCESSAMENTO (kNN com configuração padrão).

Segue o PDF da disciplina (seções 4 e 5): cada experimento é uma combinação única de
estratégias de pré-processamento; o kNN é sempre KNeighborsClassifier() padrão
(k=5, pesos uniformes, distância euclidiana). Validação cruzada com 10 folds,
estratificada e agrupada por posto (o mesmo posto nunca fica em treino e teste).

Fatores da grade (3 x 3 x 3 x 5 x 4 x 3 = 1.620 combinações):
  ausentes        imputador (mediana | knn | zero) x limite de meses vazios (4 | 6 | sem)   -> 9
  normalização    sem | minmax | zscore                                                    -> 3
  seleção         todos | top50% (6) | top25% (3) | correlação (8) | importância (~9)       -> 5
  PCA             sem | 90% | 95% | 99% da variância                                        -> 4
  balanceamento   sem | oversampling | undersampling                                       -> 3
  (encoding: não se aplica, todos os atributos são numéricos; alvo é rótulo textual)

Tudo roda dentro de um Pipeline (imblearn): nada é ajustado fora do treino de cada fold.

Uso:
  python src/grade_preproc.py --etapa grade                # roda a grade completa
  python src/grade_preproc.py --etapa grade --amostra 40   # teste rápido (40 combinações)
  python src/grade_preproc.py --etapa melhor               # matriz média + ROC do melhor
  python src/grade_preproc.py --etapa tudo                 # grade + melhor
"""
import argparse
import itertools
import os
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler, label_binarize

from data import carregar, X_y_grupos

SEED = 42
FOLDS = 10
LIMIARES_CORR = 0.50   # |correlação| acima disso = atributo redundante (máx. entre meses é 0,69; com 0,50 sobram 8 de 12)

# --------------------------------------------------------------------------- fatores
IMPUTADORES = {
    'mediana': lambda: SimpleImputer(strategy='median'),
    'knn':     lambda: KNNImputer(n_neighbors=5),
    'zero':    lambda: SimpleImputer(strategy='constant', fill_value=0),
}
LIMITES = [4, 6, None]                                   # máx. de meses vazios por linha
SCALERS = {'sem': 'passthrough', 'minmax': MinMaxScaler, 'zscore': StandardScaler}
SELECOES = ['todos', 'top50', 'top25', 'correlacao', 'importancia']
PCAS = [None, 0.90, 0.95, 0.99]
BALANCEAMENTOS = ['sem', 'over', 'under']


class FiltroCorrelacao(BaseEstimator, TransformerMixin):
    """Remove atributos redundantes (|corr| > limiar com um atributo já mantido).
    Ajustado só com o treino de cada fold."""

    def __init__(self, limiar=LIMIARES_CORR):
        self.limiar = limiar

    def fit(self, X, y=None):
        c = np.abs(np.corrcoef(np.asarray(X, dtype=float), rowvar=False))
        c = np.nan_to_num(c)
        manter = []
        for j in range(c.shape[0]):
            if all(c[j, i] <= self.limiar for i in manter):
                manter.append(j)
        self.manter_ = np.array(manter)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.manter_]


def seletor(nome):
    if nome == 'todos':
        return 'passthrough'
    if nome == 'top50':
        return SelectKBest(f_classif, k=6)
    if nome == 'top25':
        return SelectKBest(f_classif, k=3)
    if nome == 'correlacao':
        return FiltroCorrelacao()
    if nome == 'importancia':
        return SelectFromModel(RandomForestClassifier(n_estimators=50, random_state=SEED, n_jobs=1),
                               threshold='0.75*mean')   # mantém meses com importância >= 75% da média (~9 de 12)
    raise ValueError(nome)


def balanceador(nome):
    return {'sem': 'passthrough',
            'over': RandomOverSampler(random_state=SEED),
            'under': RandomUnderSampler(random_state=SEED)}[nome]


def montar_pipe(imp, sc, sel, pca, bal):
    """imputação -> normalização -> seleção -> PCA -> balanceamento -> kNN (padrão)."""
    return Pipeline([
        ('imputer', IMPUTADORES[imp]()),
        ('scaler', SCALERS[sc]() if callable(SCALERS[sc]) else SCALERS[sc]),
        ('selecao', seletor(sel)),
        ('pca', 'passthrough' if pca is None else PCA(n_components=pca, random_state=SEED)),
        ('balanceamento', balanceador(bal)),
        ('knn', KNeighborsClassifier()),   # configuração padrão do scikit-learn
    ])


def filtrar(X, y, g, limite):
    """Descarta linhas com mais de `limite` meses vazios (regra que só olha os atributos)."""
    if limite is None:
        return X, y, g
    ok = X.isna().sum(axis=1) <= limite
    return X[ok], y[ok], g[ok]


def folds_do_subconjunto(X, y, g):
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return list(cv.split(X, y, g))


# --------------------------------------------------------------------------- avaliação
def avaliar_folds(pipe, X, y, splits, classes, guardar_pred=False):
    """Treina/testa em cada fold. Retorna métricas por fold (e predições se pedido)."""
    linhas, preds = [], []
    sf = 'São Francisco Pernambucano'
    for k, (tr, te) in enumerate(splits):
        pipe.fit(X.iloc[tr], y.iloc[tr])
        yte = y.iloc[te]
        pred = pipe.predict(X.iloc[te])
        proba = pipe.predict_proba(X.iloc[te])
        try:
            a = roc_auc_score(yte, proba, multi_class='ovr', average='macro', labels=list(pipe.classes_))
        except ValueError:
            a = np.nan
        p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=[sf], zero_division=0)
        linhas.append(dict(fold=k, acc=accuracy_score(yte, pred),
                           bal_acc=balanced_accuracy_score(yte, pred),
                           f1_macro=f1_score(yte, pred, average='macro', labels=classes, zero_division=0),
                           auc=a, f1_sf=f[0], recall_sf=r[0]))
        if guardar_pred:
            preds.append((te, yte.to_numpy(), pred, proba, list(pipe.classes_)))
    return pd.DataFrame(linhas), preds


def rodar_um(cfg, X, y, splits, classes):
    t0 = time.time()
    lim, imp, sc, sel, pca, bal = cfg
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        df, _ = avaliar_folds(montar_pipe(imp, sc, sel, pca, bal), X, y, splits, classes)
    r = dict(limite_ausentes='sem' if lim is None else lim, n_instancias=len(X), imputador=imp,
             scaler=sc, selecao=sel, pca='sem' if pca is None else pca, balanceamento=bal)
    for m in ['acc', 'bal_acc', 'f1_macro', 'auc', 'f1_sf', 'recall_sf']:
        r[m] = df[m].mean()
        r[m + '_std'] = df[m].std()
    r['seg'] = round(time.time() - t0, 2)
    return r


def carregar_dados(csv):
    df = carregar(csv)
    return X_y_grupos(df)


# --------------------------------------------------------------------------- etapa 1: grade
def etapa_grade(csv, saida, amostra, n_jobs):
    X0, y0, g0 = carregar_dados(csv)
    classes = sorted(y0.unique())
    combos = list(itertools.product(LIMITES, IMPUTADORES, SCALERS, SELECOES, PCAS, BALANCEAMENTOS))
    if amostra:
        rng = np.random.RandomState(SEED)
        combos = [combos[i] for i in sorted(rng.choice(len(combos), amostra, replace=False))]
    print(f"Experimentos distintos: {len(combos)} | folds: {FOLDS} | n_jobs: {n_jobs}", flush=True)

    # subconjunto e folds são calculados uma vez por limite -> comparações pareadas
    dados = {}
    for lim in LIMITES:
        X, y, g = filtrar(X0, y0, g0, lim)
        dados[lim] = (X, y, folds_do_subconjunto(X, y, g))

    def tarefa(cfg):
        X, y, splits = dados[cfg[0]]
        return rodar_um(cfg, X, y, splits, classes)

    os.makedirs(os.path.dirname(saida) or '.', exist_ok=True)
    resultados, t0 = [], time.time()
    gen = Parallel(n_jobs=n_jobs, return_as='generator')(delayed(tarefa)(c) for c in combos)
    for i, r in enumerate(gen, 1):
        resultados.append(r)
        if i % 25 == 0 or i == len(combos):
            pd.DataFrame(resultados).to_csv(saida, index=False)   # checkpoint
            dt = time.time() - t0
            print(f"[{i}/{len(combos)}] {dt/60:.1f} min decorridos | "
                  f"restante ~{dt/i*(len(combos)-i)/60:.1f} min | último f1_macro={r['f1_macro']:.3f}",
                  flush=True)
    res = pd.DataFrame(resultados).sort_values('f1_macro', ascending=False).reset_index(drop=True)
    res.insert(0, 'id', range(1, len(res) + 1))
    res.to_csv(saida, index=False)
    print(f"\nSalvo em {saida}\nTop 10:")
    print(res.head(10).round(3).to_string(index=False))


# --------------------------------------------------------------------------- etapa 2: melhor modelo
def etapa_melhor(csv, entrada, pasta, indice=0):
    res = pd.read_csv(entrada).sort_values('f1_macro', ascending=False).reset_index(drop=True)
    b = res.iloc[indice]
    lim = None if str(b['limite_ausentes']) == 'sem' else int(float(b['limite_ausentes']))
    pca = None if str(b['pca']) == 'sem' else float(b['pca'])
    print("Configuração avaliada:\n", b[['limite_ausentes', 'imputador', 'scaler', 'selecao', 'pca',
                                          'balanceamento', 'f1_macro', 'auc']].to_string())

    X0, y0, g0 = carregar_dados(csv)
    X, y, g = filtrar(X0, y0, g0, lim)
    classes = sorted(y.unique())
    splits = folds_do_subconjunto(X, y, g)
    pipe = montar_pipe(b['imputador'], b['scaler'], b['selecao'], pca, b['balanceamento'])
    df, preds = avaliar_folds(pipe, X, y, splits, classes, guardar_pred=True)
    os.makedirs(pasta, exist_ok=True)
    df.to_csv(os.path.join(pasta, 'melhor_metricas_por_fold.csv'), index=False)
    print("\nMédia ± desvio entre os 10 folds:")
    for m in ['acc', 'bal_acc', 'f1_macro', 'auc', 'f1_sf', 'recall_sf']:
        print(f"  {m:9s} {df[m].mean():.3f} ± {df[m].std():.3f}")

    # matriz de confusão MÉDIA entre folds (normalizada por classe real e em contagem média)
    cms = [confusion_matrix(yte, pred, labels=classes) for _, yte, pred, _, _ in preds]
    cm_media = np.mean(cms, axis=0)
    cm_norm = np.mean([c / c.sum(axis=1, keepdims=True) for c in cms], axis=0)
    pd.DataFrame(cm_media, index=classes, columns=classes).round(2).to_csv(
        os.path.join(pasta, 'melhor_matriz_confusao_media.csv'))
    curtos = [c.replace(' Pernambucano', '').replace(' Pernambucana', '').replace(' do Recife', '')
              for c in classes]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(pd.DataFrame(cm_media, index=curtos, columns=curtos), annot=True, fmt='.1f',
                cmap='Blues', ax=ax[0])
    ax[0].set_title('Matriz de confusão média por fold (contagem)')
    sns.heatmap(pd.DataFrame(cm_norm, index=curtos, columns=curtos), annot=True, fmt='.2f',
                cmap='Blues', ax=ax[1])
    ax[1].set_title('Matriz de confusão média (normalizada por classe real)')
    for a in ax:
        a.set_xlabel('Previsto'); a.set_ylabel('Real'); a.tick_params(axis='x', rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, 'melhor_matriz_confusao_media.png'), dpi=150)
    plt.close()

    # curvas ROC one-vs-rest: média entre folds por classe (interpolada)
    grade_fpr = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(7, 6))
    for j, c in enumerate(classes):
        tprs = []
        for _, yte, _, proba, cls in preds:
            ybin = (yte == c).astype(int)
            if ybin.sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(ybin, proba[:, cls.index(c)])
            tprs.append(np.interp(grade_fpr, fpr, tpr))
        tm = np.mean(tprs, axis=0); tm[0] = 0
        ax.plot(grade_fpr, tm, label=f"{curtos[j]} (AUC={auc(grade_fpr, tm):.2f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Acaso')
    ax.set_xlabel('Taxa de falsos positivos'); ax.set_ylabel('Taxa de verdadeiros positivos')
    ax.set_title('Curvas ROC (one-vs-rest), média dos 10 folds'); ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, 'melhor_roc.png'), dpi=150)
    plt.close()
    print(f"\nFiguras e tabelas salvas em {pasta}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--etapa', choices=['grade', 'melhor', 'tudo'], default='tudo')
    ap.add_argument('--csv', default='data/raw/Dataset APAC - Página1.csv')
    ap.add_argument('--saida', default='results/experimentos_preproc.csv')
    ap.add_argument('--pasta', default='results/preproc')
    ap.add_argument('--amostra', type=int, default=0, help='roda só N combinações (teste rápido)')
    ap.add_argument('--n_jobs', type=int, default=-1)
    ap.add_argument('--indice', type=int, default=0, help='posição no ranking para a etapa melhor')
    a = ap.parse_args()
    if a.etapa in ('grade', 'tudo'):
        etapa_grade(a.csv, a.saida, a.amostra, a.n_jobs)
    if a.etapa in ('melhor', 'tudo'):
        etapa_melhor(a.csv, a.saida, a.pasta, a.indice)
