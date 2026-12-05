"""
Extrai atributos zonais de todas as camadas físicas por bacia.

Calcula proporções de classes (declividade, geotecnia, infiltração),
densidade de drenagem e reservatórios acumulados por ano, sem consultar
os rótulos de alagamento.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import shapely

from src.utils import ROOT, GEOSAMPA, INTER, REPORT, CRS, dump, sha256, norm

SPATIAL = INTER / 'atributos_bacias.parquet'
RESERVOIRS = INTER / 'reservatorios_bacia_ano.parquet'
AUDIT = REPORT / 'atributos_espaciais.json'

# Mapa de camadas e campos categóricos de interesse
LAYERS = {
    'bacia':        ('bacia_hidrografica', []),
    'declividade':  ('declividade', ['nm_classe_declividade']),
    'geotecnia':    ('carta_geotecnica_2024', [
        'tx_unidade_geotecnica', 'tx_tipo_rocha', 'tx_tipo_relevo',
    ]),
    'infiltracao':  ('potencial_infiltracao', ['dc_potencial_infiltracao']),
    'drenagem':     ('rede_drenagem', [
        'nm_tipo_curso_hidrografia', 'nm_tipo_trecho',
    ]),
    'reservatorio': ('reservatorio_amortecimento', []),
}


# ── Carregamento de camadas ─────────────────────────────────────────

def load_layer(folder):
    """Carrega GeoPackage, força 2D e repara geometrias inválidas."""
    path = next((GEOSAMPA / folder / 'dados').glob('*.gpkg'))
    frame = pyogrio.read_dataframe(path, fid_as_index=True).to_crs(CRS)
    frame.geometry = shapely.force_2d(frame.geometry)

    bad = ~frame.geometry.is_valid
    frame.loc[bad, 'geometry'] = frame.loc[bad].geometry.make_valid()
    assert frame.geometry.notna().all() and frame.geometry.is_valid.all()

    return frame, path


# ── Interseção exata por bacia ──────────────────────────────────────

def clip_measure(regions, layer, dimension):
    """
    Calcula área ou comprimento da interseção de cada feição com cada bacia.

    Usa índice espacial para eficiência. Não rasteriza as classes.
    """
    rows = []
    for bid, geometry in regions.geometry.items():
        candidates = layer.sindex.query(geometry, predicate='intersects')
        if not len(candidates):
            continue

        clipped = shapely.intersection(
            layer.geometry.iloc[candidates].to_numpy(), geometry,
        )
        values = (
            shapely.area(clipped) if dimension == 'area'
            else shapely.length(clipped)
        )
        positive = values > 1e-8
        rows.append(pd.DataFrame({
            'bacia_id': bid,
            'fonte_id': layer.index.to_numpy()[candidates][positive],
            'medida': values[positive],
        }))

    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame(columns=['bacia_id', 'fonte_id', 'medida'])


# ── Frações categóricas por bacia ───────────────────────────────────

def categorical_shares(result, measures, layer, fields, prefix, denominator, mapping):
    """
    Calcula a fração de cada categoria dentro de cada bacia.

    Mantém a categoria original no dicionário; usa fração da área
    ou densidade linear conforme a dimensão.
    """
    for field in fields:
        categories = (
            layer[field].fillna('NAO_INFORMADO')
            .map(norm)
            .replace('', 'NAO_INFORMADO')
        )
        values = measures.assign(
            categoria=measures.fonte_id.map(categories),
        )
        pivot = values.pivot_table(
            index='bacia_id', columns='categoria',
            values='medida', aggfunc='sum', fill_value=0,
        )
        for i, category in enumerate(sorted(pivot.columns)):
            name = f'{prefix}__{field}__{i:02d}'
            result[name] = (
                pivot[category].reindex(result.index, fill_value=0)
                / denominator
            )
            mapping[name] = {
                'fonte': prefix, 'campo': field, 'categoria': category,
            }


# ── Construção dos atributos espaciais ──────────────────────────────

def build_spatial(force=False):
    """
    Calcula todos os atributos espaciais por bacia, com cache por hash.

    Reutiliza resultados anteriores quando código e fontes não mudaram.
    """
    # Verifica se o cache é válido
    sources = {
        key: next((GEOSAMPA / folder / 'dados').glob('*.gpkg'))
        for key, (folder, _) in LAYERS.items()
    }
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in sources.values()}

    if not force and AUDIT.exists() and SPATIAL.exists() and RESERVOIRS.exists():
        audit = json.loads(AUDIT.read_text(encoding='utf-8'))
        if (
            audit.get('fontes_sha256') == hashes
            and audit.get('codigo_sha256') == sha256(Path(__file__))
        ):
            assert audit['produtos_sha256'] == {
                str(p.relative_to(ROOT)): sha256(p)
                for p in [SPATIAL, RESERVOIRS]
            }
            return pd.read_parquet(SPATIAL), pd.read_parquet(RESERVOIRS), audit

    # ── Carrega bacias (dentro e parcial) ───────────────────────────
    basins, _ = load_layer('bacia_hidrografica')
    basins = basins[basins.tx_abrangencia.isin(['Dentro', 'Parcial'])].copy()

    result = pd.DataFrame(index=basins.index.rename('bacia_id'))
    result['centro_x_m'] = basins.geometry.centroid.x
    result['centro_y_m'] = basins.geometry.centroid.y

    area = basins.geometry.area
    result['area_km2'] = area / 1e6
    result['perimetro_km'] = basins.geometry.length / 1000
    result['compacidade'] = 4 * np.pi * area / basins.geometry.length.pow(2)
    result['bacia_parcial'] = basins.tx_abrangencia.eq('Parcial').astype(float)

    mapping, quality = {}, {}

    # ── Atributos de camadas poligonais e lineares ──────────────────
    for key in ['declividade', 'geotecnia', 'infiltracao', 'drenagem']:
        print('Atributos espaciais:', key, flush=True)
        folder, fields = LAYERS[key]
        layer, _ = load_layer(folder)

        dimension = 'length' if key == 'drenagem' else 'area'
        measures = clip_measure(basins, layer, dimension)
        totals = measures.groupby('bacia_id').medida.sum().reindex(
            result.index, fill_value=0,
        )
        denominator = area / 1000 if dimension == 'length' else area

        categorical_shares(
            result, measures, layer, fields, key, denominator, mapping,
        )

        if dimension == 'area':
            fraction = totals / area
            result[f'{key}__cobertura'] = fraction.clip(upper=1)
            result[f'{key}__sobreposicao_excesso'] = (fraction - 1).clip(lower=0)
            quality[key] = {
                'feicoes': len(layer),
                'bacias_sem_cobertura': int(totals.eq(0).sum()),
                'cobertura_media': float(fraction.clip(upper=1).mean()),
                'maior_soma_fracoes': float(fraction.max()),
            }
        else:
            result['drenagem__km_por_km2'] = totals / denominator
            points = gpd.GeoDataFrame(
                geometry=basins.geometry.representative_point(), crs=CRS,
            )
            nearest = gpd.sjoin_nearest(
                points, layer[['geometry']], distance_col='distancia_m',
            )
            result['drenagem__distancia_ponto_interno_m'] = (
                nearest.groupby(level=0).distancia_m.min()
            )
            quality[key] = {
                'feicoes': len(layer),
                'comprimento_intersectado_km': float(totals.sum() / 1000),
            }

    # ── Reservatórios acumulados por ano de construção ──────────────
    print('Atributos espaciais: reservatórios por ano', flush=True)
    reservoirs, _ = load_layer('reservatorio_amortecimento')
    measures = clip_measure(basins, reservoirs, 'area')

    # Extrai ano de construção e capacidade
    years = (
        reservoirs.an_construcao.astype('string')
        .str.extract(r'(\d{4})', expand=False)
    )
    years = pd.to_numeric(years, errors='coerce')

    capacity = pd.to_numeric(
        reservoirs.qt_volume_maximo_capacidade, errors='coerce',
    ).combine_first(
        pd.to_numeric(reservoirs.qt_volume_metro, errors='coerce'),
    )

    measures['ano_referencia'] = measures.fonte_id.map(years)
    measures['capacidade_m3'] = measures.fonte_id.map(capacity)
    measures['fracao_reservatorio'] = (
        measures.medida / measures.fonte_id.map(reservoirs.geometry.area)
    )
    measures['capacidade_proporcional'] = (
        measures.capacidade_m3 * measures.fracao_reservatorio
    )

    # Acumula reservatórios disponíveis a cada ano
    yearly = []
    for year in range(2013, 2027):
        known = measures[measures.ano_referencia.lt(year)]
        table = pd.DataFrame(index=result.index)
        table['reservatorio__area_fracao'] = (
            known.groupby('bacia_id').medida.sum()
            .reindex(result.index, fill_value=0) / area
        )
        table['reservatorio__numero'] = (
            known.groupby('bacia_id').fonte_id.nunique()
            .reindex(result.index, fill_value=0)
        )
        table['reservatorio__capacidade_m3'] = (
            known.groupby('bacia_id').capacidade_proporcional.sum()
            .reindex(result.index, fill_value=0)
        )
        table['reservatorio__capacidade_desconhecida'] = (
            known.assign(ausente=known.capacidade_m3.isna())
            .groupby('bacia_id').ausente.sum()
            .reindex(result.index, fill_value=0)
        )
        table['ano'] = year
        yearly.append(table.reset_index())

    yearly = pd.concat(yearly, ignore_index=True)
    quality['reservatorio'] = {
        'feicoes': len(reservoirs),
        'sem_ano': int(years.isna().sum()),
        'anos_originais': (
            reservoirs.an_construcao.fillna('ausente')
            .value_counts().to_dict()
        ),
        'regra': (
            'Ativo apenas em anos posteriores ao ano informado; '
            'pre-AAAA entra depois de AAAA conservadoramente.'
        ),
    }

    # ── Validação e exportação ──────────────────────────────────────
    result = result.reset_index()
    assert len(result) == 248 and result.bacia_id.is_unique
    assert np.isfinite(result.select_dtypes('number')).all().all()

    result.to_parquet(SPATIAL, index=False)
    yearly.to_parquet(RESERVOIRS, index=False)

    audit = {
        'fontes_sha256': hashes,
        'codigo_sha256': sha256(Path(__file__)),
        'categorias': mapping,
        'qualidade': quality,
        'bacias': len(result),
        'colunas': result.columns.tolist(),
        'nota': (
            'Atributos de toda a bacia; alvo restrito aos chamados municipais. '
            'Camadas atuais retrospectivas.'
        ),
        'produtos_sha256': {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [SPATIAL, RESERVOIRS]
        },
    }
    dump(AUDIT, audit)
    return result, yearly, audit


if __name__ == '__main__':
    build_spatial()
