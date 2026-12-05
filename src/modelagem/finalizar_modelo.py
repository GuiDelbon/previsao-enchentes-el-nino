"""
Treina a configuração selecionada nas validações e realiza a avaliação final.

Usa dados até 2023 no treino, calibra o limiar no ano de 2024 e avalia
no conjunto de 2025–2026. Persiste os modelos integral e Random Forest,
além de calcular importância de grupos, incerteza bootstrap e diagnóstico espacial.
"""

import gc
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits

from src.utils import (
    ROOT,
    PROC,
    REPORT,
    dump,
    sha256,
    metricas,
    escolher_limiar,
)
from src.bases.montar_base import conferir_entradas
from src.bases.base_integral import BASE, AUDIT
from src.modelagem.buscar_modelos import SEARCH, fit_model, training_window
from src.modelagem.refinar_modelos import REFINE, ABLATION
from src.processamento.relevo_uso_solo import AUDIT as NEW_SOURCES_AUDIT
from src.processamento.relevo_uso_solo import verify_new_sources

MODEL = ROOT / 'models/modelo_integral.joblib'
RF_MODEL = ROOT / 'models/random_forest_integral.joblib'
RESULT = REPORT / 'modelo_integral.json'
PREDICTIONS = PROC / 'previsoes_integral.parquet'


# ── Inferência e calibração ─────────────────────────────────────────


def score(model, frame, features):
    """Calcula o escore da classe positiva, sem assumir calibração probabilística."""
    with threadpool_limits(limits=4):
        return model.predict_proba(frame[features])[:, 1]


def fit_calibrate(base, features, config):
    """Treina antes de 2024 e escolhe o limiar que maximiza F1 em 2024."""
    train = training_window(base, 2024, config)
    calibration = base[base.particao.eq('calibracao')]
    assert train.data.max() < calibration.data.min()

    model, n = fit_model(train, features, config)
    probabilities = score(model, calibration, features)
    threshold = escolher_limiar(calibration.alagamento_registrado, probabilities)
    return model, threshold, probabilities, n


# ── Importância de grupos por permutação ─────────────────────────────


def group_importance(model, calibration, groups, features, original):
    """
    Permuta blocos inteiros de variáveis respeitando a estrutura do dado.

    Grupo espacial permuta por bacia; meteorologia permuta por dia;
    histórico permuta sequências entre bacias.
    """
    reference = average_precision_score(calibration.alagamento_registrado, original)
    output = {}

    for group, columns in groups.items():
        drops = []
        for seed in [42, 43, 44]:
            shuffled = calibration.copy()
            rng = np.random.default_rng(seed)

            if group in ['espacial', 'relevo', 'uso_solo']:
                # Em 2024 esses atributos são fixos por bacia: permuta a bacia inteira.
                table = calibration.groupby('bacia_id')[columns].first()
                values = table.to_numpy()[rng.permutation(len(table))]
                lookup = pd.DataFrame(values, index=table.index, columns=columns)
                shuffled[columns] = lookup.reindex(calibration.bacia_id).to_numpy()
            elif group in ['meteorologia', 'clima', 'calendario']:
                # Distâncias às estações são espaciais e não devem mudar com o dia.
                time_columns = [c for c in columns if 'distancia_estacao' not in c]
                table = calibration.groupby('data')[time_columns].first()
                lookup = pd.DataFrame(
                    table.to_numpy()[rng.permutation(len(table))],
                    index=table.index,
                    columns=time_columns,
                )
                shuffled[time_columns] = lookup.reindex(calibration.data).to_numpy()
            else:
                # Troca sequências entre bacias, mantendo a ordem das datas.
                ids = sorted(calibration.bacia_id.unique())
                mapping = dict(zip(ids, rng.permutation(ids)))
                lookup = calibration.set_index(['bacia_id', 'data'])[columns]
                keys = pd.MultiIndex.from_arrays(
                    [calibration.bacia_id.map(mapping), calibration.data]
                )
                shuffled[columns] = lookup.reindex(keys).to_numpy()

            new_score = score(model, shuffled, features)
            drops.append(
                float(
                    reference
                    - average_precision_score(calibration.alagamento_registrado, new_score)
                )
            )

        output[group] = {
            'queda_ap_media': float(np.mean(drops)),
            'queda_ap_desvio': float(np.std(drops)),
            'repeticoes': drops,
            'conjunto': 'calibracao_2024',
            'nota': 'Diagnostico, nao causal.',
        }
    return output


# ── Incerteza bootstrap agrupada por dia ─────────────────────────────


def bootstrap_days(test, probabilities, threshold, repetitions=100):
    """Calcula intervalos de confiança de 95% reamostrando dias inteiros."""
    groups = list(test.groupby('data', sort=False).indices.values())
    rng = np.random.default_rng(42)
    rows = []
    y = test.alagamento_registrado.to_numpy()

    for _ in range(repetitions):
        # Reamostra dias inteiros para conservar a dependência entre bacias no mesmo dia.
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].sum() == 0:
            continue
        m = metricas(pd.Series(y[idx]), probabilities[idx], threshold)
        rows.append({k: m[k] for k in ['average_precision', 'f1', 'recall', 'precisao', 'roc_auc']})

    return {
        'metodo': 'bootstrap por dia, todas as bacias juntas; intervalo percentil 95%',
        'repeticoes': len(rows),
        'intervalos': {
            k: np.quantile([r[k] for r in rows], [0.025, 0.975]).tolist() for k in rows[0]
        },
    }


# ── Execução principal de finalização ────────────────────────────────


def main():
    """Ajusta os vencedores e documenta a avaliação, sem retreinar no teste."""
    conferir_entradas()
    verify_new_sources()
    initial = json.loads(SEARCH.read_text(encoding='utf-8'))
    refinement = json.loads(REFINE.read_text(encoding='utf-8'))
    ablation = json.loads(ABLATION.read_text(encoding='utf-8'))
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))

    assert refinement['status'] == 'REFINAMENTO_CONCLUIDO'
    assert ablation['status'] == 'ABLACOES_CONCLUIDAS'
    assert sha256(BASE) == audit['base_sha256'] == initial['assinatura']['base_sha256']

    valid = json.loads((REPORT / 'validacao_integral.json').read_text(encoding='utf-8'))
    assert valid['status'] == 'APROVADO' and valid['base_sha256'] == sha256(BASE)

    dump(RESULT, {'status': 'EM_EXECUCAO'})

    # ── 1. Carrega dados e configurações campeãs ────────────────────
    base = pd.read_parquet(BASE)
    features = audit['variaveis']
    calibration = base[base.particao.eq('calibracao')]
    test = base[base.particao.eq('avaliacao_final')]
    assert calibration.data.max() < test.data.min()

    best = refinement['melhor_configuracao']
    all_configs = {c['id']: c for c in initial['candidatos'] + refinement['candidatos']}
    best_rf = next(
        all_configs[r['id']]
        for r in refinement['ranking_integral']
        if all_configs[r['id']]['familia'] == 'rf'
    )

    # ── 2. Treinamento e calibração dos modelos ─────────────────────
    print('Ajustando modelo integral escolhido:', best, flush=True)
    model, threshold, cal_scores, sample_size = fit_calibrate(base, features, best)

    print('Ajustando Random Forest de comparação...', flush=True)
    if best_rf['id'] == best['id']:
        forest, forest_threshold = model, threshold
    else:
        forest, forest_threshold, _, _ = fit_calibrate(base, features, best_rf)

    probabilities = score(model, test, features)
    forest_probabilities = score(forest, test, features)

    primary_metrics = metricas(test.alagamento_registrado, probabilities, threshold)
    forest_metrics = metricas(test.alagamento_registrado, forest_probabilities, forest_threshold)

    # A restrição de recall vale na calibração; não é uma garantia para o teste.
    precision, recall, thresholds = precision_recall_curve(
        calibration.alagamento_registrado,
        cal_scores,
    )
    possible = np.flatnonzero(recall[:-1] >= 0.5)
    recall_threshold = float(thresholds[possible[np.argmax(precision[:-1][possible])]])

    # ── 3. Persistência dos artefatos ───────────────────────────────
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    common = {
        'variaveis': features,
        'grupos': audit['grupos'],
        'alvo': 'registro municipal de alagamento por bacia e dia',
        'tipo': 'suscetibilidade retrospectiva com observacoes do mesmo dia',
        'base_sha256': sha256(BASE),
        'sklearn': sklearn.__version__,
    }
    joblib.dump(
        {**common, 'modelo': model, 'limiar': threshold, 'configuracao': best}, MODEL, compress=3
    )
    joblib.dump(
        {**common, 'modelo': forest, 'limiar': forest_threshold, 'configuracao': best_rf},
        RF_MODEL,
        compress=3,
    )

    predictions = test[
        ['bacia_id', 'data', 'alagamento_registrado', 'cenario_oni', 'bloco_espacial']
    ].copy()
    predictions['score_integral'] = probabilities
    predictions['classe_integral'] = (probabilities >= threshold).astype('int8')
    predictions['score_random_forest'] = forest_probabilities
    predictions.to_parquet(PREDICTIONS, index=False)

    for path, expected in [(MODEL, probabilities), (RF_MODEL, forest_probabilities)]:
        restored = joblib.load(path)
        np.testing.assert_allclose(
            score(restored['modelo'], test.iloc[:500], features), expected[:500]
        )

    # ── 4. Diagnósticos de incerteza e espacial ─────────────────────
    print('Calculando importância dos grupos e incerteza...', flush=True)
    importance = group_importance(model, calibration, audit['grupos'], features, cal_scores)
    uncertainty = bootstrap_days(test, probabilities, threshold)

    spatial = []
    blocks = sorted(base.bloco_espacial.unique())
    for fold in range(3):
        held = blocks[fold::3]
        train = training_window(base, 2024, best)
        train = train[~train.bloco_espacial.isin(held)]
        val = calibration[calibration.bloco_espacial.isin(held)]
        evaluation = test[test.bloco_espacial.isin(held)]
        assert set(train.bloco_espacial).isdisjoint(evaluation.bloco_espacial)

        print('Diagnóstico espacial', fold + 1, 'de 3', flush=True)
        spatial_model, _ = fit_model(train, features, best)
        spatial_threshold = escolher_limiar(
            val.alagamento_registrado, score(spatial_model, val, features)
        )
        spatial.append(
            {
                'dobra': fold,
                'blocos': held,
                'limiar': spatial_threshold,
                'teste': metricas(
                    evaluation.alagamento_registrado,
                    score(spatial_model, evaluation, features),
                    spatial_threshold,
                ),
            }
        )
        del spatial_model
        gc.collect()

    scenarios = {
        scenario: metricas(
            part.alagamento_registrado, probabilities[test.index.isin(part.index)], threshold
        )
        for scenario, part in test.groupby('cenario_oni')
    }

    comparison = {}
    old_path = PROC / 'previsoes_teste.parquet'
    old_report = REPORT / 'modelo_random_forest.json'
    if old_path.exists() and old_report.exists():
        old = pd.read_parquet(old_path)
        joined = predictions.merge(
            old, on=['bacia_id', 'data'], suffixes=('_novo', '_antigo'), validate='one_to_one'
        )
        assert np.array_equal(
            joined.alagamento_registrado_novo, joined.alagamento_registrado_antigo
        )
        old_metadata = json.loads(old_report.read_text(encoding='utf-8'))
        comparison = {
            'nota': 'Mesmo subconjunto das 198 bacias/dias elegíveis do baseline; modelos integrais cobrem 248 bacias.',
            'baseline': metricas(
                joined.alagamento_registrado_antigo,
                joined.score.to_numpy(),
                old_metadata['limiar_escolhido_na_validacao'],
            ),
            'integral': metricas(
                joined.alagamento_registrado_novo, joined.score_integral.to_numpy(), threshold
            ),
            'rf_integral': metricas(
                joined.alagamento_registrado_novo,
                joined.score_random_forest.to_numpy(),
                forest_threshold,
            ),
        }

    history_cal = calibration.historico__dias_com_registro_365d.fillna(0).to_numpy() / 365
    history_test = test.historico__dias_com_registro_365d.fillna(0).to_numpy() / 365
    history_threshold = escolher_limiar(calibration.alagamento_registrado, history_cal)
    rainy = test[['A701__chuva__sum', 'A771__chuva__sum']].max(axis=1).ge(1)
    rainy_metrics = metricas(
        test.loc[rainy, 'alagamento_registrado'], probabilities[rainy.to_numpy()], threshold
    )

    # ── 5. Relatório consolidado ────────────────────────────────────
    result = {
        'status': 'MODELO_INTEGRAL_AVALIADO',
        'selecionado': best,
        'melhor_random_forest': best_rf,
        'criterio_selecao': 'Average Precision média em 2020, 2022 e 2023; 2024 escolhe limiar; 2025-2026 avaliação exploratória.',
        'teste_ja_examinado_em_baselines': True,
        'base': audit,
        'treino_amostrado_final': sample_size,
        'particoes': {
            str(k): {
                'linhas': len(g),
                'positivos': int(g.alagamento_registrado.sum()),
                'inicio': str(g.data.min()),
                'fim': str(g.data.max()),
            }
            for k, g in base.groupby('particao')
        },
        'limiar': threshold,
        'teste': primary_metrics,
        'teste_random_forest': forest_metrics,
        'teste_dias_chuva_ao_menos_1mm': rainy_metrics,
        'limiar_random_forest': forest_threshold,
        'alternativa_recall_50_validacao': {
            'limiar': recall_threshold,
            'teste': metricas(test.alagamento_registrado, probabilities, recall_threshold),
        },
        'bootstrap': uncertainty,
        'importancia_grupos': importance,
        'importancia_gini_random_forest': dict(zip(features, forest.feature_importances_.tolist())),
        'teste_por_cenario': scenarios,
        'diagnostico_espacial': spatial,
        'comparacao_baseline_mesmas_amostras': comparison,
        'baseline_constante': metricas(test.alagamento_registrado, np.zeros(len(test)), 0.5),
        'baseline_frequencia_historica': {
            'limiar': history_threshold,
            'teste': metricas(test.alagamento_registrado, history_test, history_threshold),
        },
        'ranking_validacao': refinement['ranking_integral'],
        'ablacoes': ablation['resumo'],
        'hashes': {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                BASE,
                MODEL,
                RF_MODEL,
                PREDICTIONS,
                SEARCH,
                REFINE,
                ABLATION,
                NEW_SOURCES_AUDIT,
            ]
        },
        'versoes': {'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__},
        'codigos_sha256': {
            str(p.relative_to(ROOT)): sha256(p)
            for p in (ROOT / 'src').rglob('*.py')
            if not p.name.startswith('test_')
        },
        'limitacoes': [
            'Ausência de registro não comprova ausência de alagamento.',
            'Camadas espaciais atuais aplicadas retrospectivamente; datas completas de disponibilidade não conhecidas.',
            'Reservatórios pre-2016 fornecem somente limite de ano; contagens históricas são de infraestrutura documentada, não prova de inexistência antes dele.',
            'Meteorologia de duas estações não resolve toda a variabilidade espacial da chuva.',
            'Histórico passado usa registros até sete dias antes; atrasos reais de notificação não foram fornecidos.',
            'Sem antecipação temporal: clima e ONI/RONI são retrospectivos.',
            'Bacias parciais incluem áreas externas como contexto; alvo continua municipal.',
            'Escores brutos não são probabilidades calibradas; incerteza bootstrap condicionada ao modelo ajustado.',
            'Diagnóstico espacial sem buffer; histórico passado conhecido nas bacias reservadas.',
            'Melhor entre configurações avaliadas, sem garantia de ótimo absoluto.',
        ],
    }
    dump(RESULT, result)
    print(
        json.dumps(
            {
                'selecionado': best,
                'teste': primary_metrics,
                'random_forest': forest_metrics,
                'comparacao': comparison,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        dump(RESULT, {'status': 'REPROVADO', 'erro': repr(error)})
        raise
