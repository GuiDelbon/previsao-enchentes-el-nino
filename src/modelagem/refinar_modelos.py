"""
Segunda rodada de busca adaptativa e ablações de grupos de variáveis.

Refina as duas melhores famílias da busca inicial explorando variações de
profundidade, regularização, amostragem de negativos e janela histórica.
Executa ablações sistemáticas nos grupos para avaliar a contribuição de cada fonte.
"""

import gc
import json
import time
from copy import deepcopy
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.utils import REPORT, dump, sha256
from src.modelagem.buscar_modelos import SEARCH, FOLDS, fit_model, training_window, rank_rows
from src.bases.base_integral import BASE, AUDIT

REFINE = REPORT / 'refinamento_modelos.json'
ABLATION = REPORT / 'ablacoes_modelos.json'


# ── Geração de variantes refinadas ──────────────────────────────────


def make_candidates(initial):
    """
    Gera variações das duas melhores famílias da busca inicial.

    Explora variações: raso, profundo, negativos15, negativos60,
    janela3 e janela10.
    """
    configs = {c['id']: c for c in initial['candidatos']}
    chosen = []
    families = set()

    for row in initial['ranking']:
        # Diversifica a busca: escolhe famílias diferentes, não apenas os dois IDs líderes.
        conf = configs[row['id']]
        if conf['familia'] not in families:
            chosen.append(conf)
            families.add(conf['familia'])
        if len(chosen) == 2:
            break

    result = []
    for original in chosen:
        for variant in [
            'raso',
            'profundo',
            'negativos15',
            'negativos60',
            'janela3',
            'janela10',
        ]:
            c = deepcopy(original)
            # Cada variante altera sua própria configuração; preserva o candidato original.
            c['id'] = f'{original["id"]}_{variant}'

            if variant == 'negativos15':
                c['negativos_por_positivo'] = 15
            elif variant == 'negativos60':
                c['negativos_por_positivo'] = 60
            elif variant == 'janela3':
                c['janela_anos'] = 3
            elif variant == 'janela10':
                c['janela_anos'] = 10
            elif c['familia'] in ['rf', 'extra']:
                c['parametros'].update(
                    max_depth=10 if variant == 'raso' else 24,
                    min_samples_leaf=20 if variant == 'raso' else 5,
                )
            elif c['familia'] == 'hist':
                c['parametros'].update(
                    max_leaf_nodes=7 if variant == 'raso' else 47,
                    l2_regularization=30.0 if variant == 'raso' else 10.0,
                )
            else:
                c['parametros'].update(
                    max_depth=2 if variant == 'raso' else 6,
                    min_child_weight=20 if variant == 'raso' else 5,
                )
            result.append(c)
    return result


# ── Avaliação de uma configuração em uma dobra ──────────────────────


def evaluate(base, features, config, year):
    """Ajusta e avalia um modelo em um ano de validação específico."""
    started = time.monotonic()
    train = training_window(base, year, config)
    validation = base[base.data.dt.year.eq(year)]
    assert train.data.max() < validation.data.min()

    model, n = fit_model(train, features, config)
    # Só o treino é amostrado. A validação mantém a prevalência observada.
    with threadpool_limits(limits=4):
        scores = model.predict_proba(validation[features])[:, 1]

    row = {
        'id': config['id'],
        'ano_validacao': year,
        'treino_amostrado': n,
        'variaveis': len(features),
        'average_precision': float(
            average_precision_score(validation.alagamento_registrado, scores)
        ),
        'roc_auc': float(roc_auc_score(validation.alagamento_registrado, scores)),
        'segundos': time.monotonic() - started,
    }
    del model
    gc.collect()
    return row


# ── Execução de refinamento e ablações ───────────────────────────────


def main():
    """Refina a busca e mede a contribuição de cada grupo nas mesmas dobras."""
    initial = json.loads(SEARCH.read_text(encoding='utf-8'))
    assert initial['status'] == 'BUSCA_INICIAL_CONCLUIDA'

    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    assert sha256(BASE) == audit['base_sha256'] == initial['assinatura']['base_sha256']

    validation = json.loads((REPORT / 'validacao_integral.json').read_text(encoding='utf-8'))
    assert validation['status'] == 'APROVADO' and validation['base_sha256'] == audit['base_sha256']

    base = pd.read_parquet(BASE)
    base = base[base.data.lt('2024-01-01')].copy()
    features = audit['variaveis']

    # ── 1. Refinamento de hiperparâmetros ────────────────────────────
    signature = {
        'base_sha256': sha256(BASE),
        'busca_sha256': sha256(SEARCH),
        'codigo_sha256': sha256(Path(__file__)),
    }
    result = {
        'status': 'EM_EXECUCAO',
        'assinatura': signature,
        'candidatos': make_candidates(initial),
        'resultados': [],
    }

    if REFINE.exists():
        prior = json.loads(REFINE.read_text(encoding='utf-8'))
        if prior.get('assinatura') == signature:
            result = prior

    done = {(r['id'], r['ano_validacao']) for r in result['resultados']}

    for c in result['candidatos']:
        for year in FOLDS:
            if (c['id'], year) in done:
                continue
            print('Refinamento:', c['id'], year, flush=True)
            row = evaluate(base, features, c, year)
            result['resultados'].append(row)
            dump(REFINE, result)
            print(f'AP={row["average_precision"]:.5f}, {row["segundos"]:.1f}s', flush=True)

    ranking = rank_rows(initial['resultados'] + result['resultados'])
    all_configs = {c['id']: c for c in initial['candidatos'] + result['candidatos']}
    best = all_configs[ranking.index[0]]

    result['ranking_integral'] = ranking.reset_index().to_dict('records')
    result['melhor_configuracao'] = best
    result['status'] = 'REFINAMENTO_CONCLUIDO'
    dump(REFINE, result)
    print('Melhor configuração:', best, flush=True)

    # ── 2. Experimentos de ablação por grupo ─────────────────────────
    signature2 = {
        'base_sha256': audit['base_sha256'],
        'melhor_configuracao': best,
        'codigo_sha256': sha256(Path(__file__)),
    }
    ablations = {
        'status': 'EM_EXECUCAO',
        'assinatura': signature2,
        'resultados': [],
    }

    if ABLATION.exists():
        prior = json.loads(ABLATION.read_text(encoding='utf-8'))
        if prior.get('assinatura') == signature2:
            ablations = prior

    done = {(r['id'], r['ano_validacao']) for r in ablations['resultados']}

    for group in [
        'espacial',
        'meteorologia',
        'clima',
        'historico',
        'relevo',
        'uso_solo',
        'novos_dados',
    ]:
        # Mantém os hiperparâmetros do vencedor: o que muda é o conjunto de entradas.
        config = deepcopy(best)
        config['id'] = f'sem_{group}'
        removed = (
            audit['grupos']['relevo'] + audit['grupos']['uso_solo']
            if group == 'novos_dados'
            else audit['grupos'][group]
        )
        selected = [c for c in features if c not in removed]

        for year in FOLDS:
            if (config['id'], year) in done:
                continue
            print('Ablação:', group, year, flush=True)
            row = evaluate(base, selected, config, year)
            ablations['resultados'].append(row)
            dump(ABLATION, ablations)

    summary = rank_rows(ablations['resultados'])
    complete_ap = float(ranking.iloc[0].ap_media)
    summary['ganho_ap_modelo_completo'] = complete_ap - summary.ap_media

    ablations['resumo'] = summary.reset_index().to_dict('records')
    ablations['ap_modelo_completo'] = complete_ap
    ablations['status'] = 'ABLACOES_CONCLUIDAS'
    dump(ABLATION, ablations)
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    main()
