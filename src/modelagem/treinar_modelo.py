"""
Baseline retrospectivo de Random Forest com teste temporal e diagnóstico espacial.

Treina com dados até dez/2023, escolhe limiar em 2024 e avalia em 2025+.
Usa apenas 8 variáveis (centroide, área, chuva Mirante e sazonalidade).
"""

import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from src.utils import ROOT, PROC, REPORT, dump, sha256, metricas, escolher_limiar
from src.bases.montar_base import BASE, FEATURES, construir_base

SEED = 42
MODEL_PATH = ROOT / 'models/random_forest_bacia_dia.joblib'
RESULT_PATH = REPORT / 'modelo_random_forest.json'
PARAMS = dict(
    n_estimators=150,
    max_depth=12,
    min_samples_leaf=10,
    max_features=0.8,
    max_samples=0.7,
    class_weight='balanced_subsample',
    random_state=SEED,
    n_jobs=4,
)


# ── Ajuste do modelo ───────────────────────────────────────────────


def ajustar(train, validation):
    """Treina Random Forest e escolhe limiar por F1 na validação."""
    assert train.data.max() < validation.data.min()
    assert train.alagamento_registrado.nunique() == validation.alagamento_registrado.nunique() == 2

    model = RandomForestClassifier(**PARAMS)
    model.fit(train[FEATURES], train.alagamento_registrado)

    # O teste não participa da escolha do ponto de operação.
    threshold = escolher_limiar(
        validation.alagamento_registrado,
        model.predict_proba(validation[FEATURES])[:, 1],
    )
    return model, threshold


# ── Pipeline principal ──────────────────────────────────────────────


def main():
    """Executa o baseline de oito variáveis, mantido como referência histórica."""
    # Carrega resultados anteriores para comparação
    previous = json.loads(RESULT_PATH.read_text(encoding='utf-8')) if RESULT_PATH.exists() else {}
    old_predictions_path = PROC / 'previsoes_teste.parquet'
    old_predictions = (
        pd.read_parquet(old_predictions_path) if old_predictions_path.exists() else None
    )
    dump(RESULT_PATH, {'status': 'EM_EXECUCAO'})

    # ── Monta base e separa partições ───────────────────────────────
    print('Montando exemplos de presença e ausência de registro...', flush=True)
    base, audit = construir_base()

    train = base[base.particao.eq('treino')]
    validation = base[base.particao.eq('validacao')]
    test = base[base.particao.eq('teste')]

    assert train.data.max() < validation.data.min() < test.data.min()
    assert validation.data.max() < test.data.min()
    assert base.groupby('data').particao.nunique().eq(1).all()

    # ── Treino e avaliação ──────────────────────────────────────────
    print(
        f'Treinando com {len(train)} exemplos; {int(train.alagamento_registrado.sum())} positivos.',
        flush=True,
    )
    model, threshold = ajustar(train, validation)
    probability = model.predict_proba(test[FEATURES])[:, 1]
    y = test.alagamento_registrado

    # Resumo das partições
    partition_summary = {
        name: {
            'inicio': str(part.data.min().date()),
            'fim': str(part.data.max().date()),
            'linhas': len(part),
            'positivos': int(part.alagamento_registrado.sum()),
            'negativos': int(part.alagamento_registrado.eq(0).sum()),
        }
        for name, part in base.groupby('particao')
    }

    # Métricas no teste e por cenário ONI
    metrics = metricas(y, probability, threshold)
    scenarios = {
        name: metricas(y[mask], probability[mask.to_numpy()], threshold)
        for name in sorted(test.cenario_oni.unique())
        for mask in [test.cenario_oni.eq(name)]
    }

    # ── Diagnóstico de generalização espacial ───────────────────────
    print('Conferindo generalização para blocos espaciais não usados no ajuste...', flush=True)
    blocks = sorted(base.bloco_espacial.unique())
    held_blocks = blocks[::5]
    # Reserva regiões inteiras; esse diagnóstico adicional não substitui o teste temporal.

    spatial_train = train[~train.bloco_espacial.isin(held_blocks)]
    spatial_val = validation[validation.bloco_espacial.isin(held_blocks)]
    spatial_test = test[test.bloco_espacial.isin(held_blocks)]
    assert set(spatial_train.bloco_espacial).isdisjoint(spatial_test.bloco_espacial)

    if all(
        part.alagamento_registrado.nunique() == 2
        for part in [spatial_train, spatial_val, spatial_test]
    ):
        spatial_model, spatial_threshold = ajustar(spatial_train, spatial_val)
        spatial_metrics = metricas(
            spatial_test.alagamento_registrado,
            spatial_model.predict_proba(spatial_test[FEATURES])[:, 1],
            spatial_threshold,
        )
        spatial = {
            'blocos_reservados': held_blocks,
            'limiar': spatial_threshold,
            'teste': spatial_metrics,
            'nota': (
                'Diagnostico unico em blocos de 10 km, sem buffer; '
                'nao substitui validacao espacial de 5 dobras.'
            ),
        }
    else:
        spatial = {
            'status': 'NAO_ESTIMAVEL',
            'motivo': 'Uma partição espacial não contém ambas as classes.',
        }

    # ── Persistência do modelo ──────────────────────────────────────
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            'modelo': model,
            'variaveis': FEATURES,
            'limiar': threshold,
            'alvo': 'ao menos um registro de alagamento na bacia/dia',
            'tipo': 'retrospectivo, com chuva do proprio dia',
            'sklearn': sklearn.__version__,
        },
        MODEL_PATH,
        compress=3,
    )

    # Salva previsões do teste
    predictions = test[['bacia_id', 'data', 'alagamento_registrado', 'cenario_oni']].copy()
    predictions['score'] = probability
    predictions['classe_predita'] = (probability >= threshold).astype('int8')
    predictions_path = PROC / 'previsoes_teste.parquet'

    # ── Comparação com execução anterior ────────────────────────────
    comparison = {}
    if (
        previous.get('status') == 'APROVADO_TECNICAMENTE_EXPERIMENTAL'
        and old_predictions is not None
    ):
        common = predictions.merge(
            old_predictions,
            on=['bacia_id', 'data'],
            suffixes=('_novo', '_anterior'),
            validate='one_to_one',
        )
        assert common.alagamento_registrado_novo.equals(
            common.alagamento_registrado_anterior,
        )
        comparison = {
            'particoes_anteriores': previous['particoes'],
            'teste_anterior_completo': previous['teste'],
            'nota': (
                'Elegibilidade mudou de duas estações para Mirante. '
                'Comparar também as mesmas bacias/dias.'
            ),
            'teste_comum_anterior': metricas(
                common.alagamento_registrado_anterior,
                common.score_anterior.to_numpy(),
                previous['limiar_escolhido_na_validacao'],
            ),
            'teste_comum_novo': metricas(
                common.alagamento_registrado_novo,
                common.score_novo.to_numpy(),
                threshold,
            ),
        }
    predictions.to_parquet(predictions_path, index=False)

    # Verifica persistência do modelo
    restored = joblib.load(MODEL_PATH)
    np.testing.assert_allclose(
        restored['modelo'].predict_proba(test[FEATURES].iloc[:100])[:, 1],
        probability[:100],
    )

    # ── Relatório final ─────────────────────────────────────────────
    result = {
        'status': 'APROVADO_TECNICAMENTE_EXPERIMENTAL',
        'base': audit,
        'particoes': partition_summary,
        'variaveis': FEATURES,
        'parametros': PARAMS,
        'limiar_escolhido_na_validacao': threshold,
        'teste': metrics,
        'comparacao_execucao_anterior': comparison,
        'teste_limiar_0_5': metricas(y, probability, 0.5),
        'baseline_sempre_zero': metricas(y, np.zeros(len(y)), 0.5),
        'baseline_score_constante_prevalencia_treino': metricas(
            y,
            np.full(len(y), train.alagamento_registrado.mean()),
            0.5,
        ),
        'teste_por_cenario_oni_mesmo_modelo': scenarios,
        'diagnostico_espacial': spatial,
        'importancia_gini': dict(
            zip(FEATURES, model.feature_importances_.tolist()),
        ),
        'versoes': {
            'scikit_learn': sklearn.__version__,
            'pandas': pd.__version__,
            'numpy': np.__version__,
        },
        'artefatos_sha256': {
            str(p.relative_to(ROOT)): sha256(p) for p in [BASE, MODEL_PATH, predictions_path]
        },
        'limitacoes': [
            'Classe zero significa ausencia de registro; cobertura continua da vigilancia nao foi comprovada.',
            'Somente 198 bacias inteiramente dentro de Sao Paulo; bacias parciais e externas excluidas.',
            'Chuva de Mirante compartilhada entre bacias; nao equivale a chuva local medida.',
            'Analise retrospectiva com chuva do proprio dia; nao e previsao antecipada ou alerta operacional.',
            'ONI usado somente para estratificar resultados, nao como preditor disponivel em tempo real.',
            'Atributos geograficos da camada atual aplicados retrospectivamente; sem altitude ou declividade numerica.',
            'Escores com pesos de classe nao sao probabilidades calibradas de alagamento.',
            'Baseline geral; nao reproduz os modelos separados, SHAP ou o protocolo completo do artigo.',
        ],
    }
    dump(RESULT_PATH, result)
    print(
        json.dumps(
            {'particoes': partition_summary, 'teste': metrics, 'limiar': threshold},
            indent=2,
        ),
        flush=True,
    )


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        dump(RESULT_PATH, {'status': 'REPROVADO', 'erro': repr(error)})
        raise
