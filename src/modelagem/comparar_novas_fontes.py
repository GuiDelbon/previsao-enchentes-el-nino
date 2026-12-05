"""Controle pareado com o vencedor anterior; recomenda por validação, nunca pelo teste."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.utils import ROOT, REPORT, dump, sha256, metricas, escolher_limiar
from src.bases.base_integral import BASE, AUDIT
from src.bases.montar_base import conferir_entradas
from src.modelagem.buscar_modelos import FOLDS
from src.modelagem.refinar_modelos import REFINE, ABLATION, evaluate
from src.modelagem.finalizar_modelo import MODEL, RESULT, fit_calibrate, score
from src.modelagem.prever_integral import predict
from src.processamento.relevo_uso_solo import verify_new_sources

OUT = REPORT / 'comparacao_novas_fontes.json'
RECOMMENDED = ROOT / 'models/modelo_recomendado.joblib'
PRIOR = REPORT / 'referencia_191'


# ── Entradas auditadas e referência anterior ───────────────────────


def load_comparison_inputs():
    """Confere a entrega integral e recupera o esquema do controle anterior."""
    conferir_entradas()
    verify_new_sources()
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    full_report = json.loads(RESULT.read_text(encoding='utf-8'))
    assert full_report['validacao_entrega']['status'] == 'APROVADO'
    for name, digest in full_report['hashes'].items():
        assert sha256(ROOT / name) == digest, name
    for name, digest in full_report['codigos_sha256'].items():
        assert sha256(ROOT / name) == digest, name
    assert sha256(BASE) == audit['base_sha256'] == full_report['base']['base_sha256']
    old_audit = json.loads((PRIOR / 'base_integral.json').read_text(encoding='utf-8'))
    old_refine = json.loads((PRIOR / 'refinamento_modelos.json').read_text(encoding='utf-8'))
    features = old_audit['variaveis']
    config = old_refine['melhor_configuracao']
    assert len(features) == 191 and set(features).issubset(audit['variaveis'])
    assert not any(c.startswith(('mde__', 'uso_solo__')) for c in features)
    return audit, old_audit, features, config


# ── Candidatos avaliados somente nas dobras de desenvolvimento ─────


def comparison_choices(audit, full, ablated, features, config, reference_ap, full_ap):
    """Reúne controle, modelo completo e ablações já avaliadas."""
    assert ablated['assinatura']['melhor_configuracao'] == full['configuracao']
    choices = [
        {
            'nome': 'controle_191_variaveis',
            'ap_media': reference_ap,
            'variaveis': features,
            'configuracao': config,
        },
        {
            'nome': 'com_novas_fontes',
            'ap_media': full_ap,
            'variaveis': full['variaveis'],
            'configuracao': full['configuracao'],
        },
    ]
    for group in [
        'espacial',
        'meteorologia',
        'clima',
        'historico',
        'relevo',
        'uso_solo',
        'novos_dados',
    ]:
        trials = [r for r in ablated['resultados'] if r['id'] == 'sem_' + group]
        assert sorted(r['ano_validacao'] for r in trials) == FOLDS
        removed = (
            audit['grupos']['relevo'] + audit['grupos']['uso_solo']
            if group == 'novos_dados'
            else audit['grupos'][group]
        )
        choices.append(
            {
                'nome': 'sem_' + group,
                'ap_media': float(np.mean([r['average_precision'] for r in trials])),
                'variaveis': [c for c in full['variaveis'] if c not in removed],
                'configuracao': full['configuracao'],
            }
        )
    return choices


# ── Ajuste e persistência da recomendação escolhida ─────────────────


def fit_recommendation(selection, full, reference, reference_scores, full_scores, base, test):
    """Reaproveita modelos completos ou ajusta o subconjunto selecionado."""
    if selection['nome'] == 'controle_191_variaveis':
        chosen, expected = reference, reference_scores
    elif selection['nome'] == 'com_novas_fontes':
        chosen, expected = full, full_scores
    else:
        selected_features = selection['variaveis']
        selected_model, selected_threshold, _, _ = fit_calibrate(
            base, selected_features, selection['configuracao']
        )
        groups = {
            g: [c for c in cols if c in selected_features]
            for g, cols in full['grupos'].items()
            if set(cols).intersection(selected_features)
        }
        chosen = {
            **full,
            'modelo': selected_model,
            'variaveis': selected_features,
            'grupos': groups,
            'limiar': selected_threshold,
        }
        expected = score(selected_model, test, selected_features)
    chosen = {**chosen, 'selecao_atributos': selection['nome']}
    return chosen, expected


def save_and_verify(chosen, expected, base, test):
    """Confere o arquivo salvo e o limiar de 2024 após a serialização."""
    joblib.dump(chosen, RECOMMENDED, compress=3)
    restored = joblib.load(RECOMMENDED)
    np.testing.assert_allclose(predict(test, restored).score, expected, rtol=1e-7)
    calibration = base[base.particao.eq('calibracao')]
    actual_threshold = escolher_limiar(
        calibration.alagamento_registrado,
        score(restored['modelo'], calibration, restored['variaveis']),
    )
    assert abs(actual_threshold - restored['limiar']) < 1e-12


# ── Comparação e relatório final ────────────────────────────────────


def main():
    """Seleciona por AP de validação e só então avalia o período final."""
    audit, old_audit, features, config = load_comparison_inputs()
    base = pd.read_parquet(BASE)
    # Reavalia o controle nos mesmos anos, usando as mesmas linhas da base.
    development = base[base.data.lt('2024-01-01')].copy()
    rows = []
    for year in FOLDS:
        print('Controle com 191 variáveis:', year, flush=True)
        rows.append(evaluate(development, features, config, year))
    reference_ap = float(np.mean([r['average_precision'] for r in rows]))
    refined = json.loads(REFINE.read_text(encoding='utf-8'))
    full_ap = refined['ranking_integral'][0]['ap_media']
    full = joblib.load(MODEL)
    ablated = json.loads(ABLATION.read_text(encoding='utf-8'))
    choices = comparison_choices(audit, full, ablated, features, config, reference_ap, full_ap)
    # A escolha é fixada antes de calcular qualquer métrica de avaliação final.
    # max preserva a primeira opção em empate: o controle vem primeiro.
    selection = max(choices, key=lambda c: c['ap_media'])
    print('AP validação: controle=', reference_ap, 'novas fontes=', full_ap, flush=True)
    model, threshold, _, sample_size = fit_calibrate(base, features, config)
    test = base[base.particao.eq('avaliacao_final')]
    reference_scores = score(model, test, features)
    full_scores = score(full['modelo'], test, full['variaveis'])
    reference = {
        **full,
        'modelo': model,
        'variaveis': features,
        'grupos': old_audit['grupos'],
        'limiar': threshold,
        'configuracao': config,
    }
    chosen, expected = fit_recommendation(
        selection,
        full,
        reference,
        reference_scores,
        full_scores,
        base,
        test,
    )
    save_and_verify(chosen, expected, base, test)

    # O relatório mantém lado a lado as opções; o teste não altera a escolha.
    result = {
        'status': 'COMPARACAO_VALIDADA',
        'criterio': 'Maior AP media em 2020, 2022 e 2023 entre controle, completo e ablacoes de grupos; empate conserva controle. Teste nao seleciona.',
        'controle': {
            'configuracao': config,
            'variaveis': len(features),
            'validacoes': rows,
            'ap_media': reference_ap,
            'treino_amostrado': sample_size,
            'teste': metricas(test.alagamento_registrado, reference_scores, threshold),
        },
        'com_novas_fontes': {
            'configuracao': full['configuracao'],
            'variaveis': len(full['variaveis']),
            'ap_media': full_ap,
            'teste': metricas(test.alagamento_registrado, full_scores, full['limiar']),
        },
        'delta_ap_validacao_novas_menos_controle': full_ap - reference_ap,
        'recomendado': selection['nome'],
        'ranking_recomendacao': [
            {**c, 'variaveis': len(c['variaveis'])}
            for c in sorted(choices, key=lambda c: c['ap_media'], reverse=True)
        ],
        'delta_ap_validacao_recomendado_menos_controle': selection['ap_media'] - reference_ap,
        'teste_recomendado': metricas(test.alagamento_registrado, expected, chosen['limiar']),
        'modelo_recomendado': str(RECOMMENDED.relative_to(ROOT)),
        'previsoes_recalculadas': len(test),
        'limiar_revalidado_em_2024': True,
        'nota': 'Avaliacao final exploratoria. Ganho pequeno nao prova superioridade estatistica ou operacional.',
        'hashes': {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                BASE,
                MODEL,
                RECOMMENDED,
                RESULT,
                REFINE,
                PRIOR / 'base_integral.json',
                PRIOR / 'refinamento_modelos.json',
                Path(__file__),
            ]
        },
    }
    dump(OUT, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
