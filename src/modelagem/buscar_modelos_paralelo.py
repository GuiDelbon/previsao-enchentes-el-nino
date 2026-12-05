"""Mesma busca inicial, com dois ajustes independentes e checkpoints no processo principal.

Compartilha a base somente para leitura. Estimadores, amostras e sementes são
independentes; o limite de threads nativas permanece 4 durante toda a execução.
O comando sequencial pode retomar estes resultados e vice-versa.
"""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.utils import dump, sha256, REPORT
from src.bases.base_integral import BASE, AUDIT
from src.modelagem import buscar_modelos as search
from src.modelagem.refinar_modelos import evaluate, rank_rows


def main():
    """Executa os ajustes pendentes e grava seus resultados no processo principal."""
    # ── Entradas e assinatura compatível com a busca sequencial ─────
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    digest = sha256(BASE)
    assert digest == audit['base_sha256']
    validation = json.loads((REPORT / 'validacao_integral.json').read_text(encoding='utf-8'))
    assert validation['status'] == 'APROVADO' and validation['base_sha256'] == digest
    signature = {
        'base_sha256': digest,
        'codigo_sha256': sha256(Path(search.__file__)),
        'folds': search.FOLDS,
    }
    result = {
        'status': 'EM_EXECUCAO',
        'assinatura': signature,
        'criterio': 'media de Average Precision nos anos de validacao',
        'candidatos': search.candidates(),
        'resultados': [],
    }
    executor = {
        'ajustes_simultaneos': 2,
        'codigo_sha256': sha256(Path(__file__)),
        'avaliacao_sha256': sha256(Path(evaluate.__code__.co_filename)),
    }
    if search.SEARCH.exists():
        # Um resultado parcial não pode misturar bases ou versões do avaliador.
        prior = json.loads(search.SEARCH.read_text(encoding='utf-8'))
        if prior.get('assinatura') == signature and prior.get('executor') in [None, executor]:
            result = prior
    result['status'] = 'EM_EXECUCAO'
    result['executor'] = executor
    base = pd.read_parquet(BASE)
    # Calibração e teste ficam fora da memória compartilhada pelos ajustes.
    base = base[base.data.lt('2024-01-01')].copy()
    done = {(r['id'], r['ano_validacao']) for r in result['resultados']}
    pending = [
        (c, y) for c in result['candidatos'] for y in search.FOLDS if (c['id'], y) not in done
    ]
    total = len(result['candidatos']) * len(search.FOLDS)
    print(f'Busca: {len(done)} ajustes reaproveitados; {len(pending)} pendentes', flush=True)
    # O contexto externo impede que contextos internos restaurem outro limite
    # enquanto outro ajuste ainda usa BLAS/OpenMP.
    with threadpool_limits(limits=4), ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(evaluate, base, audit['variaveis'], c, y): (c, y) for c, y in pending
        }
        for future in as_completed(futures):
            config, year = futures[future]
            # Propaga falhas do ajuste; não registra uma execução incompleta como válida.
            row = future.result()
            val = base[base.data.dt.year.eq(year)]
            row.update(
                treino_original=len(search.training_window(base, year, config)),
                validacao=len(val),
                positivos_validacao=int(val.alagamento_registrado.sum()),
            )
            result['resultados'].append(row)
            dump(search.SEARCH, result)
            print(
                f'{len(result["resultados"])}/{total} {config["id"]} {year}: AP={row["average_precision"]:.5f}',
                flush=True,
            )
    # ── Ranking consolidado após concluir todas as dobras ───────────
    ranking = rank_rows(result['resultados'])
    result['ranking'] = ranking.reset_index().to_dict('records')
    result['melhor_configuracao'] = next(
        c for c in result['candidatos'] if c['id'] == ranking.index[0]
    )
    result['status'] = 'BUSCA_INICIAL_CONCLUIDA'
    dump(search.SEARCH, result)
    print(ranking.to_string(), flush=True)


if __name__ == '__main__':
    main()
