"""
Meteorologia completa do INMET para duas estações (Mirante e Interlagos).

Produz estatísticas diárias com janelas passadas, tratamento de ausências
explícitas e direção de vento circular (seno/cosseno).
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.utils import ROOT, CLIMA, INTER, REPORT, dump, sha256, norm

OUT = INTER / 'meteorologia_diaria.parquet'
AUDIT = REPORT / 'meteorologia.json'

# Ordem das variáveis horárias no layout INMET
FIELDS = [
    'chuva', 'pressao', 'pressao_max', 'pressao_min', 'radiacao',
    'temperatura', 'orvalho', 'temperatura_max', 'temperatura_min',
    'orvalho_max', 'orvalho_min', 'umidade_max', 'umidade_min',
    'umidade', 'vento_direcao', 'vento_rajada', 'vento_velocidade',
]


def build_weather(force=False):
    """
    Constrói meteorologia diária das duas estações, com cache por hash.

    Falta de dados nunca equivale a ausência de chuva. Uma estação
    completa já permite usar o dia.
    """
    # ── Verificação de cache ────────────────────────────────────────
    files = sorted(
        p for p in (CLIMA / 'inmet').rglob('*')
        if p.is_file() and p.suffix.lower() == '.csv'
    )
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in files}

    if not force and AUDIT.exists() and OUT.exists():
        audit = json.loads(AUDIT.read_text(encoding='utf-8'))
        if (
            audit.get('fontes_sha256') == hashes
            and audit.get('codigo_sha256') == sha256(Path(__file__))
        ):
            assert audit['produto_sha256'] == sha256(OUT)
            return pd.read_parquet(OUT), audit

    # ── Leitura e validação dos CSVs horários ───────────────────────
    tables, inventory, quality = [], [], []

    for path in files:
        with path.open(encoding='latin-1') as f:
            metadata = dict(next(f).strip().split(';', 1) for _ in range(8))
            header = next(f).strip().split(';')

        metadata = {norm(k).rstrip(':'): v for k, v in metadata.items()}
        station = metadata['CODIGO (WMO)']
        assert len(header) >= 19, path

        selected = station in ['A701', 'A771'] and metadata['UF'] == 'SP'
        inventory.append({
            'arquivo': str(path.relative_to(ROOT)),
            'estacao': station,
            'incluido': selected,
            'cabecalho': header[:19],
        })
        if not selected:
            continue

        # Lê as 19 primeiras colunas (data, hora + 17 variáveis)
        frame = pd.read_csv(
            path, sep=';', encoding='latin-1',
            skiprows=8, usecols=list(range(19)), dtype=str,
        )
        frame.columns = ['data', 'hora', *FIELDS]

        # Monta timestamp UTC
        hour = (
            frame.hora.str.replace(' UTC', '', regex=False)
            .str.replace(':', '', regex=False).str.zfill(4)
        )
        frame['instante_utc'] = pd.to_datetime(
            frame.data.str.replace('/', '-', regex=False) + ' ' + hour,
            format='%Y-%m-%d %H%M', utc=True,
        )

        # Limpeza de sentinelas e validação de faixas
        for field in FIELDS:
            values = pd.to_numeric(
                frame[field].str.replace(',', '.', regex=False),
                errors='raise',
            )
            missing = values.isin([-9999, -999, -99])
            values = values.mask(missing)

            # Faixas válidas por tipo de variável
            if field.startswith('umidade'):
                valid = values.between(0, 100)
            elif field.startswith('pressao'):
                valid = values.between(800, 1100)
            elif field.startswith(('temperatura', 'orvalho')):
                valid = values.between(-30, 60)
            elif field == 'vento_direcao':
                valid = values.between(0, 360)
            else:
                valid = values.ge(0)

            quality.append({
                'arquivo': str(path.relative_to(ROOT)),
                'variavel': field,
                'sentinelas': int(missing.sum()),
                'fora_faixa': int((values.notna() & ~valid).sum()),
            })
            frame[field] = values.where(valid)

        frame['estacao'] = station
        tables.append(frame[['estacao', 'instante_utc', *FIELDS]])

    # ── Agregação diária ────────────────────────────────────────────
    hourly = pd.concat(tables, ignore_index=True)
    assert not hourly.duplicated(['estacao', 'instante_utc']).any()

    # Converte para data local São Paulo
    hourly['data'] = (
        hourly.instante_utc.dt.tz_convert('America/Sao_Paulo')
        .dt.tz_localize(None).dt.normalize()
    )

    # Horas esperadas por dia (inclui horário de verão)
    calendar = pd.date_range(hourly.data.min(), hourly.data.max(), freq='D')
    bounds = pd.date_range(
        calendar.min(), calendar.max() + pd.Timedelta(days=1), freq='D',
    ).tz_localize('America/Sao_Paulo', nonexistent='shift_forward')
    expected = pd.Series(
        np.diff(bounds.as_unit('ns').asi8) / 3.6e12, index=calendar,
    )

    daily = pd.DataFrame(index=calendar)

    for station in ['A701', 'A771']:
        frame = hourly[hourly.estacao.eq(station)].copy()

        # Direção circular: seno/cosseno evitam média 359°↔1° = 180°
        frame['vento_dir_seno'] = np.sin(np.deg2rad(frame.vento_direcao))
        frame['vento_dir_cosseno'] = np.cos(np.deg2rad(frame.vento_direcao))

        for field in [*FIELDS, 'vento_dir_seno', 'vento_dir_cosseno']:
            if field == 'vento_direcao':
                continue

            grouped = (
                frame.groupby('data')[field]
                .agg(['mean', 'min', 'max', 'sum', 'count'])
                .reindex(calendar)
            )
            count = grouped['count'].fillna(0)

            # Chuva e radiação exigem 100% das horas; demais, 75%
            required = (
                expected if field in ['chuva', 'radiacao']
                else np.ceil(expected * .75)
            )
            complete = count.ge(required)
            daily[f'{station}__{field}__fracao_horas'] = count / expected

            # Seleciona estatísticas conforme o tipo de variável
            if field in ['chuva', 'radiacao']:
                statistics = ['sum', 'max'] if field == 'chuva' else ['sum']
            else:
                statistics = ['mean']

            if field in ['temperatura', 'pressao', 'umidade', 'vento_rajada']:
                statistics += ['min', 'max']

            for stat in statistics:
                daily[f'{station}__{field}__{stat}'] = (
                    grouped[stat].where(complete)
                )

        # Janelas de chuva passada
        rain = daily[f'{station}__chuva__sum']
        for window in [1, 3, 7, 14]:
            daily[f'{station}__chuva__passado_{window}d'] = (
                rain.shift(1).rolling(window, min_periods=window).sum()
            )

        # Variação de pressão em 1 dia
        daily[f'{station}__pressao__variacao_1d'] = (
            daily[f'{station}__pressao__mean'].diff()
        )

    # Diferença entre estações e indicador de observação
    daily['chuva_entre_estacoes_diferenca'] = (
        daily.A701__chuva__sum - daily.A771__chuva__sum
    )
    daily['chuva_dia_observada'] = (
        daily[['A701__chuva__sum', 'A771__chuva__sum']].notna().any(axis=1)
    )

    # ── Exportação ──────────────────────────────────────────────────
    daily = daily.rename_axis('data').reset_index()
    daily.to_parquet(OUT, index=False)

    audit = {
        'fontes_sha256': hashes,
        'codigo_sha256': sha256(Path(__file__)),
        'produto_sha256': sha256(OUT),
        'arquivos': inventory,
        'qualidade': quality,
        'colunas': daily.columns.tolist(),
        'inicio': str(daily.data.min()),
        'fim': str(daily.data.max()),
        'dias_ao_menos_uma_estacao_chuva_completa': int(
            daily.chuva_dia_observada.sum()
        ),
        'nota': (
            'Dados do mesmo dia para suscetibilidade retrospectiva; '
            'não disponíveis antecipadamente. Ausências são preservadas.'
        ),
    }
    dump(AUDIT, audit)
    print(
        'Meteorologia:', len(daily), 'dias e',
        len(daily.columns), 'colunas', flush=True,
    )
    return daily, audit


if __name__ == '__main__':
    build_weather()
