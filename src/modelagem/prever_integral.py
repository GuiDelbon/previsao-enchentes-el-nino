"""
Interface CLI para aplicar o modelo integral salvo a novos dados.

Aceita uma tabela Parquet com o mesmo esquema de variáveis da
base de treinamento. Não utiliza o rótulo como entrada.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.utils import ROOT


# ── Inferência ──────────────────────────────────────────────────────


def predict(frame, artifact):
    """
    Aplica o modelo integral a um DataFrame com as variáveis esperadas.

    Retorna identificadores (bacia_id, data) + score + classe predita.
    Não depende de rótulos na entrada.
    """
    features = artifact['variaveis']
    # O esquema salvo define a ordem e o subconjunto usados no treinamento.

    # Valida presença de todas as variáveis
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f'Variáveis ausentes na entrada: {missing}')

    values = frame[features].astype('float32')
    if np.isinf(values.to_numpy()).any():
        raise ValueError('Entrada contém valores infinitos.')

    # Predição com limite de threads
    with threadpool_limits(limits=4):
        scores = artifact['modelo'].predict_proba(values)[:, 1]

    # Monta resultado com identificadores disponíveis
    identifiers = [c for c in ['bacia_id', 'data'] if c in frame]
    result = frame[identifiers].copy()
    result['score'] = scores
    result['classe_predita'] = (scores >= artifact['limiar']).astype('int8')
    return result


# ── CLI ─────────────────────────────────────────────────────────────


def main():
    """Aplica o recomendado quando disponível; --modelo permite outra versão."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--entrada',
        type=Path,
        default=ROOT / 'data/processed/base_integral_bacia_dia.parquet',
    )
    parser.add_argument(
        '--modelo',
        type=Path,
        default=(
            ROOT / 'models/modelo_recomendado.joblib'
            if (ROOT / 'models/modelo_recomendado.joblib').exists()
            else ROOT / 'models/modelo_integral.joblib'
        ),
    )
    parser.add_argument(
        '--data',
        help='Filtra a data local YYYY-MM-DD, se informada.',
    )
    parser.add_argument(
        '--bacia',
        type=int,
        help='Filtra o FID da bacia, se informado.',
    )
    parser.add_argument(
        '--saida',
        type=Path,
        help='Parquet com escores; omitido: mostra até 20 linhas no terminal.',
    )
    args = parser.parse_args()

    # Carrega e filtra dados
    frame = pd.read_parquet(args.entrada)
    if args.data:
        frame = frame[frame.data.eq(pd.Timestamp(args.data))]
    if args.bacia is not None:
        frame = frame[frame.bacia_id.eq(args.bacia)]
    if frame.empty:
        raise ValueError('Nenhuma observação corresponde aos filtros.')

    # Aplica modelo e exibe/exporta
    artifact = joblib.load(args.modelo)
    result = predict(frame, artifact)

    if args.saida:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.saida, index=False)

    print(result.head(20).to_string(index=False))
    print(
        f'{len(result)} linhas. Limiar: {artifact["limiar"]:.6f}. '
        f'Score retrospectivo, não alerta antecipado.'
    )


if __name__ == '__main__':
    main()
