"""
Base integral de suscetibilidade municipal por bacia/dia.

Combina atributos espaciais (248 bacias), meteorologia de duas estações,
histórico de chamados com atraso de 7 dias e índices ENSO/RONI.
Grupos de variáveis são auditáveis para ablação.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import shapely

from src.utils import ROOT, GEOSAMPA, INTER, PROC, REPORT, CRS, norm, sha256, dump
from src.bases.montar_base import conferir_entradas
from src.processamento.atributos_espaciais import build_spatial, load_layer, SPATIAL, RESERVOIRS
from src.processamento.atributos_meteorologicos import build_weather, OUT as WEATHER
from src.processamento.relevo_uso_solo import build_new_sources, TERRAIN, LAND

BASE = PROC / 'base_integral_bacia_dia.parquet'
AUDIT = REPORT / 'base_integral.json'


# ── Histórico defasado de chamados ──────────────────────────────────

def history_features(counts, calendar, delay=7):
    """
    Calcula janelas históricas de registros com atraso de segurança.

    Usa apenas dias até t-7 para evitar vazamento de informação.
    Os lags são calculados antes de excluir dias sem meteorologia.
    """
    history = counts.reindex(calendar, fill_value=0).shift(delay)
    result = {}

    for window in [30, 90, 365]:
        result[f'historico__registros_{window}d'] = (
            history.rolling(window, min_periods=window).sum()
        )

    result['historico__dias_com_registro_365d'] = (
        counts.reindex(calendar, fill_value=0)
        .gt(0).astype(float)
        .shift(delay)
        .rolling(365, min_periods=365).sum()
    )

    return pd.DataFrame(result, index=calendar)


# ── Construção da base integral ─────────────────────────────────────

def construir_base_integral():
    """
    Monta a base completa com esquema auditado e partições temporais.

    Desenvolvimento: até dez/2023 | Calibração: 2024 | Avaliação final: 2025+
    """
    summary = conferir_entradas()

    # ── Carrega atributos pré-computados ────────────────────────────
    spatial, reservoirs, spatial_audit = build_spatial()
    weather, weather_audit = build_weather()
    terrain, land, new_audit = build_new_sources()

    # ── Carrega e valida ocorrências ────────────────────────────────
    events = pd.read_parquet(PROC / 'alagamentos_enriquecidos.parquet')
    events['bacia_id'] = events.bacia_hidrografica__atributo_fid.astype(int)
    assert events.bacia_id.isin(spatial.bacia_id).all(), (
        'Ocorrências fora do universo espacial.'
    )

    # ── Carrega todos os chamados (alagamentos + outros tipos) ─────
    basins, _ = load_layer('bacia_hidrografica')
    basins = basins.loc[spatial.bacia_id].rename_axis('bacia_join')

    all_events = []
    for path in sorted(
        (GEOSAMPA / 'ocorrencia_de_alagamentos_serie_historica/dados').glob('*.gpkg')
    ):
        for layer, _ in pyogrio.list_layers(path):
            table = pyogrio.read_dataframe(
                path, layer=layer, columns=['data', 'ocorrencia'],
            ).to_crs(CRS)
            table['data'] = pd.to_datetime(
                table.data, errors='coerce',
            ).dt.normalize()
            table['tipo'] = table.ocorrencia.map(norm)
            table.geometry = shapely.force_2d(table.geometry)
            all_events.append(table[['data', 'tipo', 'geometry']])

    all_events = gpd.GeoDataFrame(
        pd.concat(all_events, ignore_index=True), crs=CRS,
    )
    assert all_events.data.notna().all()

    # Associa chamados às bacias (somente correspondência única)
    joined = gpd.sjoin(
        all_events, basins[['geometry']],
        how='left', predicate='intersects',
    )
    unique = ~joined.index.duplicated(keep=False) & joined.bacia_join.notna()
    all_matched = joined.loc[unique].copy()
    all_matched['bacia_id'] = all_matched.bacia_join.astype(int)

    # ── Monta calendário e histórico por bacia ──────────────────────
    months = set(all_events.data.dt.to_period('M'))
    calendar = pd.date_range(
        all_events.data.min(),
        min(weather.data.max(), all_events.data.max()),
        freq='D',
    )

    counts = events.groupby(['bacia_id', 'data']).size()
    other = (
        all_matched[all_matched.tipo.ne('ALAGAMENTO')]
        .groupby(['bacia_id', 'data']).size()
    )

    rows = []
    for bid in spatial.bacia_id:
        # Histórico de alagamentos desta bacia
        basin_counts = (
            counts.loc[bid]
            if bid in counts.index.get_level_values(0)
            else pd.Series(dtype=float)
        )
        daily = pd.DataFrame({'data': calendar, 'bacia_id': bid})
        daily['n_registros'] = basin_counts.reindex(
            calendar, fill_value=0,
        ).to_numpy()
        daily['alagamento_registrado'] = daily.n_registros.gt(0).astype('int8')

        # Janelas históricas de alagamentos e outros chamados
        history = history_features(basin_counts, calendar)
        other_counts = (
            other.loc[bid]
            if bid in other.index.get_level_values(0)
            else pd.Series(dtype=float)
        )
        other_history = history_features(other_counts, calendar).add_prefix('outros_')

        daily = pd.concat(
            [daily, history.reset_index(drop=True), other_history.reset_index(drop=True)],
            axis=1,
        )
        rows.append(daily)

    base = pd.concat(rows, ignore_index=True)

    # ── Merge com atributos espaciais, reservatórios e meteorologia ─
    base = base.merge(spatial, on='bacia_id', validate='many_to_one')
    base['ano'] = base.data.dt.year
    base = base.merge(terrain, on='bacia_id', validate='many_to_one')
    base = base.merge(land, on=['bacia_id', 'ano'], validate='many_to_one', how='left')
    base = base.merge(reservoirs, on=['bacia_id', 'ano'], validate='many_to_one')
    base = base.merge(weather, on='data', validate='many_to_one')

    # ── Filtra dias elegíveis ───────────────────────────────────────
    eligible = (
        base.data.dt.to_period('M').isin(months)
        & base.chuva_dia_observada.fillna(False)
    )
    excluded_positive = int(base.loc[~eligible, 'alagamento_registrado'].sum())
    base = base.loc[eligible].copy()

    # ── Variáveis temporais cíclicas ────────────────────────────────
    base['mes_seno'] = np.sin(2 * np.pi * (base.data.dt.month - 1) / 12)
    base['mes_cosseno'] = np.cos(2 * np.pi * (base.data.dt.month - 1) / 12)
    base['dia_semana_seno'] = np.sin(2 * np.pi * base.data.dt.dayofweek / 7)
    base['dia_semana_cosseno'] = np.cos(2 * np.pi * base.data.dt.dayofweek / 7)

    # ── Merge com ENSO ──────────────────────────────────────────────
    base['mes'] = base.data.dt.to_period('M').dt.to_timestamp()
    climate = pd.read_parquet(INTER / 'enso_mensal.parquet')[['mes', 'oni', 'roni']]
    base = base.merge(
        climate, on='mes', validate='many_to_one', how='left',
    ).drop(columns='mes')
    base['cenario_oni'] = np.where(
        base.oni.isna(), 'sem_indice',
        np.where(base.oni.ge(.5), 'oni_ge_0_5', 'oni_lt_0_5'),
    )

    # ── Distâncias às estações meteorológicas ───────────────────────
    station_paths = sorted((ROOT / 'data/raw/clima/inmet').rglob('*.CSV'))
    coords = {}
    for path in station_paths:
        with path.open(encoding='latin-1') as f:
            meta = dict(next(f).strip().split(';', 1) for _ in range(8))
        code = meta.get('CODIGO (WMO):')
        if code in ['A701', 'A771'] and code not in coords:
            coords[code] = (
                float(meta['LONGITUDE:'].replace(',', '.')),
                float(meta['LATITUDE:'].replace(',', '.')),
            )

    for code, (lon, lat) in coords.items():
        point = gpd.GeoSeries(
            gpd.points_from_xy([lon], [lat]), crs=4326,
        ).to_crs(CRS).iloc[0]
        base[f'{code}__distancia_estacao_km'] = (
            np.hypot(base.centro_x_m - point.x, base.centro_y_m - point.y)
            / 1000
        )

    # ── Blocos espaciais e partições temporais ──────────────────────
    base['bloco_espacial'] = (
        (base.centro_x_m // 10000).astype(int).astype(str)
        + '_'
        + (base.centro_y_m // 10000).astype(int).astype(str)
    )
    base['particao'] = np.where(
        base.data.lt('2024-01-01'), 'desenvolvimento',
        np.where(base.data.lt('2025-01-01'), 'calibracao', 'avaliacao_final'),
    )

    # ── Definição dos grupos de variáveis ───────────────────────────
    groups = {
        'relevo': [c for c in terrain if c != 'bacia_id'],
        'uso_solo': [c for c in land if c not in ['bacia_id', 'ano']],
        'espacial': (
            [c for c in spatial if c != 'bacia_id']
            + [c for c in reservoirs if c not in ['bacia_id', 'ano']]
        ),
        'meteorologia': (
            [c for c in weather if c not in ['data', 'chuva_dia_observada']]
            + [c for c in base if 'distancia_estacao_km' in c]
        ),
        'clima': ['oni', 'roni'],
        'calendario': [
            'mes_seno', 'mes_cosseno', 'dia_semana_seno', 'dia_semana_cosseno',
        ],
        'historico': [c for c in base if 'historico__' in c],
    }
    features = sum(groups.values(), [])

    # ── Validações finais ───────────────────────────────────────────
    assert len(features) == len(set(features))
    assert not set(features) & {
        'alagamento_registrado', 'n_registros',
        'bacia_id', 'data', 'ano', 'particao',
    }

    base[features] = base[features].astype('float32')
    assert not np.isinf(base[features].to_numpy()).any()
    base = base.sort_values(['data', 'bacia_id']).reset_index(drop=True)
    assert not base.duplicated(['bacia_id', 'data']).any()
    assert base.groupby('data').size().eq(len(spatial)).all()

    included = events[events.data.isin(base.data.unique())]
    assert int(base.n_registros.sum()) == len(included)

    # ── Exportação ──────────────────────────────────────────────────
    base.to_parquet(BASE, index=False)

    audit = {
        'status': 'CONSTRUIDA',
        'grupos': groups,
        'variaveis': features,
        'bacias': len(spatial),
        'linhas': len(base),
        'positivos': int(base.alagamento_registrado.sum()),
        'registros_incluidos': len(included),
        'positivos_excluidos_por_cobertura': excluded_positive,
        'outros_eventos_sem_bacia_unica': len(all_events) - len(all_matched),
        'atraso_historico_dias': 7,
        'inicio': str(base.data.min()),
        'fim': str(base.data.max()),
        'base_sha256': sha256(BASE),
        'codigo_sha256': sha256(Path(__file__)),
        'fontes_sha256': summary['produtos_sha256'],
        'atributos_sha256': {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [SPATIAL, RESERVOIRS, WEATHER, TERRAIN, LAND]
        },
        'observacoes': [
            'Alvo municipal por bacia, incluindo bacias parciais como contexto hidrologico.',
            'Todas as fontes tem uso; IDs, URLs, enderecos e textos administrativos nao sao preditores.',
            'Indices ONI/RONI e clima do mesmo dia usados retrospectivamente, sem alegar disponibilidade antecipada.',
            'Capacidade e geometria de reservatorios sao cadastro atual; ano conhecido restringe uso, sem comprovar operacao.',
            'Teste 2025-2026 ja examinado em experimentos anteriores: avaliacao exploratoria, nao teste virgem.',
        ],
    }
    dump(AUDIT, audit)
    print(
        'Base integral:', len(base), 'linhas,',
        len(features), 'variáveis,',
        audit['positivos'], 'positivos', flush=True,
    )
    return base, audit


if __name__ == '__main__':
    construir_base_integral()
