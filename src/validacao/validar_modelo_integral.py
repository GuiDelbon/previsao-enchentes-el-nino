"""
Audita o modelo integral vencedor persistido contra os resultados reportados.

Recalcula predições a partir dos artefatos joblib, reconfere o limiar
na partição de calibração e assegura independência dos rótulos na inferência.
"""

import json

import joblib
import numpy as np
import pandas as pd

from src.utils import (
    ROOT,
    dump,
    sha256,
    metricas,
    escolher_limiar,
)
from src.bases.montar_base import conferir_entradas
from src.bases.base_integral import BASE, AUDIT
from src.modelagem.buscar_modelos import SEARCH, FOLDS, training_window
from src.modelagem.refinar_modelos import REFINE, ABLATION, rank_rows
from src.modelagem.finalizar_modelo import RESULT, MODEL, RF_MODEL, PREDICTIONS, score
from src.modelagem.prever_integral import predict
from src.processamento.relevo_uso_solo import verify_new_sources


# ── Proveniência e escolha dos modelos ─────────────────────────────


def validar_integridade(report):
    """Recusa artefatos ou código diferentes dos registrados na execução."""
    for name, digest in report['hashes'].items():
        assert sha256(ROOT / name) == digest, name
    for name, digest in report['codigos_sha256'].items():
        assert sha256(ROOT / name) == digest, name


def validar_selecao(report):
    """Reconstitui o ranking e confere as dobras das buscas e ablações."""
    initial = json.loads(SEARCH.read_text(encoding='utf-8'))
    refined = json.loads(REFINE.read_text(encoding='utf-8'))
    ablated = json.loads(ABLATION.read_text(encoding='utf-8'))

    configs = {c['id']: c for c in initial['candidatos'] + refined['candidatos']}
    trials = initial['resultados'] + refined['resultados']
    assert len(trials) == len(configs) * len(FOLDS)

    for identifier in configs:
        assert sorted(row['ano_validacao'] for row in trials if row['id'] == identifier) == FOLDS

    ranking = rank_rows(trials)
    # O vencedor deve vir das validações; as métricas do teste não entram no ranking.
    assert ranking.index[0] == report['selecionado']['id']

    assert len(ablated['resultados']) == 7 * len(FOLDS)
    assert {r['id'] for r in ablated['resultados']} == {
        'sem_espacial',
        'sem_meteorologia',
        'sem_clima',
        'sem_historico',
        'sem_relevo',
        'sem_uso_solo',
        'sem_novos_dados',
    }

    return trials, ablated


# ── Reexecução da inferência e conferência dos diagnósticos ─────────


def validar_previsoes(base, features, report):
    """Recalcula escores, limiares e métricas dos dois arquivos salvos."""
    calibration = base[base.particao.eq('calibracao')]
    test = base[base.particao.eq('avaliacao_final')]

    predictions = pd.read_parquet(PREDICTIONS)
    assert not predictions.duplicated(['bacia_id', 'data']).any()
    pd.testing.assert_frame_equal(
        predictions[['bacia_id', 'data', 'alagamento_registrado']].reset_index(drop=True),
        test[['bacia_id', 'data', 'alagamento_registrado']].reset_index(drop=True),
    )

    models_to_check = [
        (MODEL, 'score_integral', 'teste'),
        (RF_MODEL, 'score_random_forest', 'teste_random_forest'),
    ]

    for path, score_column, metric_key in models_to_check:
        artifact = joblib.load(path)
        assert artifact['variaveis'] == features
        train = training_window(base, 2024, artifact['configuracao'])
        assert train.data.max() < calibration.data.min() < test.data.min()

        actual = score(artifact['modelo'], test, features)
        np.testing.assert_allclose(actual, predictions[score_column], rtol=1e-8, atol=1e-10)

        # Reproduz a escolha de 2024, sem procurar um limiar melhor no teste.
        threshold = escolher_limiar(
            calibration.alagamento_registrado, score(artifact['modelo'], calibration, features)
        )
        assert abs(threshold - artifact['limiar']) < 1e-9

        m = metricas(test.alagamento_registrado, actual, threshold)
        for name in [
            'f1',
            'precisao',
            'recall',
            'roc_auc',
            'average_precision',
            'gini_discriminacao',
        ]:
            assert abs(m[name] - report[metric_key][name]) < 1e-9, name

        # Confere que predição independe do rótulo na entrada
        subset = test.iloc[:100].copy()
        before = predict(subset, artifact)
        subset['alagamento_registrado'] = 1 - subset.alagamento_registrado
        after = predict(subset, artifact)
        pd.testing.assert_frame_equal(before, after)
        np.testing.assert_allclose(before.score, actual[:100])


def validar_diagnosticos(report):
    """Confere os grupos analisados, as importâncias e os testes espaciais."""
    assert abs(sum(report['importancia_gini_random_forest'].values()) - 1) < 1e-8
    assert set(report['importancia_grupos']) == {
        'espacial',
        'meteorologia',
        'clima',
        'calendario',
        'historico',
        'relevo',
        'uso_solo',
    }
    for fold in report['diagnostico_espacial']:
        assert fold['teste']['positivos'] > 0


# ── Execução e registro da validação ────────────────────────────────


def main():
    """Valida a entrega sem reajustar modelos ou escolher um novo limiar."""
    conferir_entradas()
    verify_new_sources()
    report = json.loads(RESULT.read_text(encoding='utf-8'))
    assert report['status'] == 'MODELO_INTEGRAL_AVALIADO'
    validar_integridade(report)
    trials, ablated = validar_selecao(report)

    base = pd.read_parquet(BASE)
    features = json.loads(AUDIT.read_text(encoding='utf-8'))['variaveis']
    test = base[base.particao.eq('avaliacao_final')]
    validar_previsoes(base, features, report)
    validar_diagnosticos(report)

    # Atualiza apenas a certificação; os resultados avaliados são preservados.
    report['validacao_entrega'] = {
        'status': 'APROVADO',
        'ajustes_busca_conferidos': len(trials),
        'ablacoes_conferidas': len(ablated['resultados']),
        'previsoes_conferidas_por_modelo': len(test),
        'checagens': [
            'fontes atuais',
            'hashes e códigos',
            'vencedor pelas validações',
            'grupos completos',
            'cortes temporais',
            'limiar somente em 2024',
            'predicoes de ambos modelos persistidos',
            'metricas e Gini',
            'interface de inferencia sem uso do rotulo',
        ],
    }
    dump(RESULT, report)
    print(json.dumps(report['validacao_entrega'], indent=2))


if __name__ == '__main__':
    main()
