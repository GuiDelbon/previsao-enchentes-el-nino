"""
Busca de modelos candidatos para o pipeline integral.

Treina múltiplos algoritmos (RF, ExtraTrees, HistGradientBoosting, XGBoost)
usando janelas temporais de treino e validação em anos passados (2020, 2022, 2023).
Nunca consulta os dados de 2024 (calibração) nem 2025–2026 (avaliação final).
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.utils import REPORT, dump, sha256
from src.bases.base_integral import BASE, AUDIT

SEARCH = REPORT / 'busca_modelos.json'
FOLDS = [2020, 2022, 2023]
SEED = 42


# ── Espaço de busca de hiperparâmetros ──────────────────────────────


def candidates():
    """Gera combinações de família, hiperparâmetros e janela de treino."""
    result = []
    # Janela zero usa todo o passado disponível; cinco limita o histórico recente.
    for window in [0, 5]:
        for family, params in [
            ('rf', {'max_depth': 16, 'min_samples_leaf': 10}),
            ('extra', {'max_depth': 20, 'min_samples_leaf': 10}),
            ('hist', {'max_leaf_nodes': 15, 'l2_regularization': 10.0}),
            ('hist', {'max_leaf_nodes': 31, 'l2_regularization': 30.0}),
            ('xgb', {'max_depth': 3, 'min_child_weight': 10}),
            ('xgb', {'max_depth': 5, 'min_child_weight': 20}),
        ]:
            result.append(
                {
                    'id': f'{family}_{len(result):02d}_janela{window}',
                    'familia': family,
                    'janela_anos': window,
                    'parametros': params,
                    'negativos_por_positivo': 30,
                }
            )
    return result


# ── Instanciação dos estimadores ────────────────────────────────────


def estimator(config):
    """Instancia o classificador configurado com semente fixa."""
    family = config['familia']
    params = config['parametros']

    if family == 'rf':
        return RandomForestClassifier(
            n_estimators=200,
            max_features=0.6,
            class_weight='balanced_subsample',
            n_jobs=4,
            random_state=SEED,
            **params,
        )
    if family == 'extra':
        return ExtraTreesClassifier(
            n_estimators=250,
            max_features=0.7,
            class_weight='balanced',
            n_jobs=4,
            random_state=SEED,
            **params,
        )
    if family == 'hist':
        return HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            min_samples_leaf=30,
            early_stopping=False,
            random_state=SEED,
            **params,
        )
    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        tree_method='hist',
        max_bin=128,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_lambda=10,
        n_jobs=4,
        random_state=SEED,
        eval_metric='logloss',
        **params,
    )


# ── Amostragem e ajuste ─────────────────────────────────────────────


def sample_training(frame, ratio, seed=SEED):
    """
    Subamostra apenas negativos do treino; calcula pesos de compensação.

    Pesos inversos corrigem a proporção amostrada no algoritmo de boosting.
    """
    positives = frame[frame.alagamento_registrado.eq(1)]
    negatives = frame[frame.alagamento_registrado.eq(0)]
    n_neg = min(len(negatives), ratio * len(positives))
    chosen = negatives.sample(n=n_neg, random_state=seed)

    sample = pd.concat([positives, chosen]).sort_index()
    weights = np.where(
        sample.alagamento_registrado.eq(1),
        1.0,
        len(negatives) / len(chosen),
    )
    return sample, weights


def fit_model(train, features, config):
    """Ajusta o estimador na amostra de treino e trata colunas constantes."""
    sample, weights = sample_training(train, config['negativos_por_positivo'])
    model = estimator(config)
    # Florestas já usam class_weight. No boosting, compensa-se a subamostragem
    # para não tratar a frequência artificial da amostra como a frequência real.
    kwargs = {} if config['familia'] in ['rf', 'extra'] else {'sample_weight': weights}

    if config['familia'] == 'hist':
        # A seleção usa somente o treino e fica dentro do pipeline salvo.
        # Assim, uma coluna constante não reaparece por variar na validação.
        active = [c for c in features if sample[c].nunique(dropna=True) > 1]
        assert active
        model = Pipeline(
            [
                (
                    'colunas',
                    ColumnTransformer([('ativas', 'passthrough', active)], remainder='drop'),
                ),
                ('modelo', model),
            ]
        )
        kwargs = {'modelo__sample_weight': weights}

    with threadpool_limits(limits=4):
        model.fit(sample[features], sample.alagamento_registrado, **kwargs)

    return model, len(sample)


def training_window(base, year, config):
    """Filtra dados de treino anteriores ao ano de validação informado."""
    mask = base.data.lt(f'{year}-01-01')
    if config['janela_anos']:
        mask &= base.data.ge(f'{year - config["janela_anos"]}-01-01')
    return base.loc[mask]


# ── Ranking compartilhado entre busca e refinamento ────────────────


def rank_rows(rows):
    """Agrupa e ordena resultados por média de Average Precision."""
    # Cada ano tem o mesmo peso; a pior AP anual desempata médias iguais.
    return (
        pd.DataFrame(rows)
        .groupby('id')
        .agg(
            ap_media=('average_precision', 'mean'),
            ap_minima=('average_precision', 'min'),
            ap_desvio=('average_precision', 'std'),
            auc_media=('roc_auc', 'mean'),
        )
        .sort_values(['ap_media', 'ap_minima'], ascending=False)
    )


# ── Execução da busca ───────────────────────────────────────────────


def main():
    """Avalia candidatos sem consultar calibração ou avaliação final."""
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    digest = sha256(BASE)
    assert digest == audit['base_sha256']

    base = pd.read_parquet(BASE)
    base = base[base.data.lt('2024-01-01')].copy()
    features = audit['variaveis']

    signature = {
        'base_sha256': digest,
        'codigo_sha256': sha256(Path(__file__)),
        'folds': FOLDS,
    }
    result = {
        'status': 'EM_EXECUCAO',
        'assinatura': signature,
        'criterio': 'media de Average Precision nos anos de validacao',
        'candidatos': candidates(),
        'resultados': [],
    }

    if SEARCH.exists():
        prior = json.loads(SEARCH.read_text(encoding='utf-8'))
        if prior.get('assinatura') == signature:
            result = prior
            result['status'] = 'EM_EXECUCAO'

    done = {(r['id'], r['ano_validacao']) for r in result['resultados']}
    # O checkpoint só é reaproveitado quando a base e o código conferem.

    for config in result['candidatos']:
        for year in FOLDS:
            if (config['id'], year) in done:
                continue

            started = time.monotonic()
            train = training_window(base, year, config)
            validation = base[base.data.dt.year.eq(year)]

            assert train.data.max() < validation.data.min()
            assert (
                train.alagamento_registrado.nunique()
                == validation.alagamento_registrado.nunique()
                == 2
            )

            print(f'Treinando {config["id"]} -> validação {year}', flush=True)
            model, n = fit_model(train, features, config)

            with threadpool_limits(limits=4):
                scores = model.predict_proba(validation[features])[:, 1]

            row = {
                'id': config['id'],
                'ano_validacao': year,
                'treino_original': len(train),
                'treino_amostrado': n,
                'validacao': len(validation),
                'positivos_validacao': int(validation.alagamento_registrado.sum()),
                'average_precision': float(
                    average_precision_score(validation.alagamento_registrado, scores)
                ),
                'roc_auc': float(roc_auc_score(validation.alagamento_registrado, scores)),
                'segundos': time.monotonic() - started,
            }
            result['resultados'].append(row)
            dump(SEARCH, result)
            print(
                f'AP={row["average_precision"]:.5f}; '
                f'AUC={row["roc_auc"]:.4f}; {row["segundos"]:.1f}s',
                flush=True,
            )
            del model
            gc.collect()

    # Ranking final ordenado por AP média
    ranks = rank_rows(result['resultados'])

    result['ranking'] = ranks.reset_index().to_dict('records')
    result['melhor_configuracao'] = next(
        c for c in result['candidatos'] if c['id'] == ranks.index[0]
    )
    result['status'] = 'BUSCA_INICIAL_CONCLUIDA'
    dump(SEARCH, result)
    print(ranks.to_string(), flush=True)


if __name__ == '__main__':
    main()
