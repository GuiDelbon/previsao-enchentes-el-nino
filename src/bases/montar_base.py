"""
Constrói exemplos bacia/dia para o baseline com 198 bacias e 8 variáveis.

Classe 0 indica ausência de registro (não prova ausência de alagamento).
O universo espacial vem da camada, independente da presença de positivos.
"""
import json

import numpy as np
import pandas as pd
import pyogrio

from src.utils import ROOT, GEOSAMPA, INTER, PROC, REPORT, CRS, sha256
from src.processamento.processar import listar_fontes

BACIAS = GEOSAMPA / 'bacia_hidrografica/dados/bacia_hidrografica.gpkg'
BASE = PROC / 'base_bacia_dia.parquet'
FEATURES = [
    'centro_x_m', 'centro_y_m', 'area_km2', 'mes_seno', 'mes_cosseno',
] + [
    f'{metric}_{station}'
    for station in ['A701']
    for metric in ['chuva_dia_mm', 'max_hora_mm', 'chuva_3dias_anteriores_mm']
]


# ── Verificação de integridade das entradas ─────────────────────────

def conferir_entradas():
    """
    Recusa produtos ou fontes modificados desde o processamento validado.

    Confere hashes do resumo, dos produtos e de todas as fontes brutas.
    """
    validation = json.loads(
        (REPORT / 'validacao.json').read_text(encoding='utf-8')
    )
    assert validation['status'] == 'APROVADO', 'Execute python -m src.validacao.validar.'
    assert validation['resumo_sha256'] == sha256(REPORT / 'resumo_execucao.json')

    summary = json.loads(
        (REPORT / 'resumo_execucao.json').read_text(encoding='utf-8')
    )
    for name, digest in summary['produtos_sha256'].items():
        assert sha256(ROOT / name) == digest, name

    # Confere que nenhuma fonte foi adicionada ou removida
    manifest = pd.read_csv(REPORT / 'manifesto_fontes.csv')
    current = {str(p.relative_to(ROOT)) for p in listar_fontes()}
    if current != set(manifest.arquivo):
        raise ValueError(
            'Fontes adicionadas ou removidas. '
            'Execute processar.py e validar.py antes de treinar.'
        )
    for row in manifest.itertuples():
        assert sha256(ROOT / row.arquivo) == row.sha256, row.arquivo

    return summary


# ── Agregação de chuva diária ───────────────────────────────────────

def chuva_diaria(hourly):
    """
    Agrega precipitação horária em totais diários para Mirante (A701).

    Exige todas as horas do dia local; respeita dias de 23/25 horas
    no horário de verão. Janelas com lacunas não são preenchidas.
    """
    hourly = hourly.loc[hourly.estacao.eq('A701')].copy()
    if hourly.empty:
        raise ValueError('Estação Mirante (A701) ausente.')
    assert not hourly.duplicated(['estacao', 'instante_utc']).any()

    # Converte para data local (São Paulo)
    hourly['data'] = (
        hourly.instante_utc
        .dt.tz_convert('America/Sao_Paulo')
        .dt.tz_localize(None)
        .dt.normalize()
    )

    # Calcula horas esperadas por dia (inclui horário de verão)
    calendar = pd.date_range(hourly.data.min(), hourly.data.max(), freq='D')
    boundaries = pd.date_range(
        calendar.min(), calendar.max() + pd.Timedelta(days=1), freq='D',
    )
    local = boundaries.tz_localize(
        'America/Sao_Paulo', nonexistent='shift_forward',
    )
    expected_hours = pd.Series(
        np.diff(local.as_unit('ns').asi8) / 3.6e12, index=calendar,
    )

    # Agrega por dia com exigência de completude
    daily = pd.DataFrame(index=calendar)
    for station in ['A701']:
        station_data = hourly[hourly.estacao.eq(station)]
        grouped = station_data.groupby('data').precipitacao_mm.agg(
            ['sum', 'max', 'count'],
        )
        complete = grouped['count'].eq(expected_hours.reindex(grouped.index))
        total = grouped['sum'].where(complete).reindex(calendar)

        daily[f'chuva_dia_mm_{station}'] = total
        daily[f'max_hora_mm_{station}'] = (
            grouped['max'].where(complete).reindex(calendar)
        )
        # Janela antecedente: shift(1) garante que não usa o próprio dia
        daily[f'chuva_3dias_anteriores_mm_{station}'] = (
            total.shift(1).rolling(3, min_periods=3).sum()
        )

    return daily.rename_axis('data').reset_index()


# ── Rotulação bacia × dia ──────────────────────────────────────────

def rotular(regions, days, events):
    """
    Cria o produto cartesiano regiões × dias e conta registros por célula.

    Inclui regiões sem qualquer positivo como negativos legítimos.
    """
    base = regions.merge(days, how='cross')
    counts = (
        events.groupby(['bacia_id', 'data'])
        .size()
        .rename('n_registros')
        .reset_index()
    )
    base = base.merge(
        counts, on=['bacia_id', 'data'],
        how='left', validate='one_to_one',
    )
    base['n_registros'] = base.n_registros.fillna(0).astype('int32')
    base['alagamento_registrado'] = base.n_registros.gt(0).astype('int8')
    assert not base.duplicated(['bacia_id', 'data']).any()
    return base


# ── Construção completa da base ─────────────────────────────────────

def construir_base():
    """
    Monta a base completa bacia/dia com partições temporais fixas.

    Treino: até dez/2023 | Validação: 2024 | Teste: 2025+
    """
    summary = conferir_entradas()

    # Carrega bacias inteiramente dentro do município
    basins = pyogrio.read_dataframe(BACIAS, fid_as_index=True).to_crs(CRS)
    regions = basins.loc[basins.tx_abrangencia.eq('Dentro')].copy()
    assert regions.geometry.is_valid.all() and not regions.geometry.is_empty.any()

    # Atributos geográficos da bacia
    regions['bacia_id'] = regions.index.astype(int)
    regions['centro_x_m'] = regions.geometry.centroid.x
    regions['centro_y_m'] = regions.geometry.centroid.y
    regions['area_km2'] = regions.geometry.area / 1e6
    regions['bloco_espacial'] = (
        (regions.centro_x_m // 10000).astype(int).astype(str)
        + '_'
        + (regions.centro_y_m // 10000).astype(int).astype(str)
    )
    region_table = pd.DataFrame(
        regions[['bacia_id', 'centro_x_m', 'centro_y_m', 'area_km2', 'bloco_espacial']]
    )

    # Carrega ocorrências e filtra bacias válidas
    events = pd.read_parquet(PROC / 'alagamentos_enriquecidos.parquet')
    assert events.bacia_hidrografica__n_intersecoes.eq(1).all(), (
        'Revisar ocorrências sem bacia única.'
    )
    events['bacia_id'] = events.bacia_hidrografica__atributo_fid.astype(int)
    inside = events[events.bacia_id.isin(regions.bacia_id)].copy()

    # Determina dias elegíveis: com inventário E meteorologia completa
    observed = []
    for path in sorted(
        (GEOSAMPA / 'ocorrencia_de_alagamentos_serie_historica/dados').glob('*.gpkg')
    ):
        for layer, _ in pyogrio.list_layers(path):
            dates = pyogrio.read_dataframe(
                path, layer=layer, columns=['data'], read_geometry=False,
            )['data']
            observed.append(pd.to_datetime(dates, errors='coerce').dropna())

    observed = pd.concat(observed, ignore_index=True).dt.normalize()
    months = set(observed.dt.to_period('M'))

    daily = chuva_diaria(
        pd.read_parquet(INTER / 'precipitacao_inmet_horaria.parquet')
    )
    in_period = (
        daily.data.between(observed.min(), observed.max())
        & daily.data.dt.to_period('M').isin(months)
    )
    rain_cols = [c for c in daily if c != 'data']
    usable = in_period & daily[rain_cols].notna().all(axis=1)
    days = daily.loc[usable].copy()

    if days.empty:
        raise ValueError(
            'Nenhum dia com cobertura meteorológica e inventário elegíveis.'
        )

    # Variáveis temporais cíclicas e ENSO
    days['mes_seno'] = np.sin(2 * np.pi * (days.data.dt.month - 1) / 12)
    days['mes_cosseno'] = np.cos(2 * np.pi * (days.data.dt.month - 1) / 12)
    days['mes'] = days.data.dt.to_period('M').dt.to_timestamp()

    enso = pd.read_parquet(INTER / 'enso_mensal.parquet')[['mes', 'oni']]
    days = days.merge(
        enso, on='mes', how='left', validate='many_to_one',
    ).drop(columns='mes')
    days['cenario_oni'] = np.where(
        days.oni.isna(), 'sem_indice',
        np.where(days.oni.ge(.5), 'oni_ge_0_5', 'oni_lt_0_5'),
    )

    # Monta base e define partições temporais fixas
    base = rotular(region_table, days, inside)
    base = base.sort_values(['data', 'bacia_id']).reset_index(drop=True)
    base['particao'] = np.where(
        base.data.lt('2024-01-01'), 'treino',
        np.where(base.data.lt('2025-01-01'), 'validacao', 'teste'),
    )

    # ── Validações finais ───────────────────────────────────────────
    eligible_events = inside[inside.data.isin(days.data)]
    assert base.n_registros.sum() == len(eligible_events)
    assert len(base) == len(regions) * len(days)
    assert base[FEATURES].notna().all().all()
    for _, part in base.groupby('particao'):
        assert part.alagamento_registrado.nunique() == 2
    assert set(base.particao) == {'treino', 'validacao', 'teste'}

    base.to_parquet(BASE, index=False)

    audit = {
        'unidade': 'bacia inteiramente dentro do municipio / dia local',
        'estacao_referencia': 'A701 - Mirante',
        'bacias': len(regions),
        'area_total_km2': float(regions.area_km2.sum()),
        'dias_elegiveis': len(days),
        'dias_excluidos_chuva_ou_janela': int((in_period & ~usable).sum()),
        'dias_excluidos_inventario': int((~in_period).sum()),
        'ocorrencias_fora_das_bacias_selecionadas': len(events) - len(inside),
        'ocorrencias_fora_dos_dias_elegiveis_nas_bacias': (
            len(inside) - len(eligible_events)
        ),
        'ocorrencias_incluidas': len(eligible_events),
        'validacao_base': (
            'APROVADO: chaves unicas, produto cartesiano '
            'e conservacao dos positivos'
        ),
        'entradas_sha256': {
            **summary['produtos_sha256'],
            str(BACIAS.relative_to(ROOT)): sha256(BACIAS),
        },
    }
    return base, audit


if __name__ == '__main__':
    frame, audit = construir_base()
    print(json.dumps(
        {**audit, 'linhas': len(frame), 'positivos': int(frame.alagamento_registrado.sum())},
        indent=2,
    ))
