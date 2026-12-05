"""
Extrai relevo métrico e uso fiscal do solo por bacia, sem consultar o alvo.

O MDE fornece estatísticas na grade UTM; as quadras são intersectadas com as
bacias. Cada ano recebe apenas uma safra anterior, preservando ausências.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
import shapely

from src.utils import ROOT, GEOSAMPA, INTER, REPORT, CRS, sha256, dump
from src.processamento.atributos_espaciais import load_layer, clip_measure

TERRAIN = INTER / 'relevo_bacias.parquet'
LAND = INTER / 'uso_solo_bacia_ano.parquet'
AUDIT = REPORT / 'relevo_uso_solo.json'

SOURCE_FOLDERS = ['MDE_ESP_v2', 'uso_solo']
LAND_YEARS = [2014, 2018, 2021]
RESOLUTION_M = 30
LAND_FIELD = 'tx_uso_h_predominante_simples'


# ── Inventário e integridade das fontes ─────────────────────────────


def source_paths():
    """Inclui dados e auxiliares para detectar alterações no download."""
    return sorted(
        path
        for folder in SOURCE_FOLDERS
        for path in (GEOSAMPA / folder).iterdir()
        if path.is_file()
    )


def verify_new_sources():
    """Recusa fontes, código ou produtos novos/alterados após extração."""
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    current = {str(path.relative_to(ROOT)) for path in source_paths()}
    recorded = {p for p in audit['fontes_sha256'] if 'bacia_hidrografica' not in p}
    assert current == recorded, 'Novas fontes: reconstrua a base integral.'
    for key in ['fontes_sha256', 'codigos_sha256', 'produtos_sha256']:
        for name, digest in audit[key].items():
            assert sha256(ROOT / name) == digest, name


# ── Regras temporais e estatísticas do relevo ───────────────────────


def reference_year(year):
    """Safra anterior ao ano observado; não retropropaga 2014 para 2013."""
    return max((y for y in LAND_YEARS if y < year), default=None)


def terrain_stats(z, inside, resolution=RESOLUTION_M):
    """Derivadas em metros; vizinhos NoData invalidam a declividade local."""
    valid = inside & np.isfinite(z)
    values = z[valid]
    out = {'mde__cobertura': float(valid.sum() / max(inside.sum(), 1))}
    for key in [
        'altitude_media_m',
        'altitude_std_m',
        'altitude_p10_m',
        'altitude_p50_m',
        'altitude_p90_m',
        'amplitude_p90_p10_m',
        'declividade_media_graus',
        'declividade_p90_graus',
    ]:
        out['mde__' + key] = np.nan
    if not len(values):
        return out
    # Percentis reduzem a influência de extremos isolados do raster.
    q = np.percentile(values, [10, 50, 90])
    out.update(dict(zip(['mde__altitude_p10_m', 'mde__altitude_p50_m', 'mde__altitude_p90_m'], q)))
    out.update(
        mde__altitude_media_m=float(values.mean()),
        mde__altitude_std_m=float(values.std()),
        mde__amplitude_p90_p10_m=float(q[2] - q[0]),
    )
    # O halo entra na derivada, mas só pixels internos entram nas estatísticas.
    dy, dx = np.gradient(z, resolution, resolution)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    values = slope[valid & np.isfinite(slope)]
    if len(values):
        out['mde__declividade_media_graus'] = float(values.mean())
        out['mde__declividade_p90_graus'] = float(np.percentile(values, 90))
    return out


# ── Extração do MDE por janelas ────────────────────────────────────


def extract_terrain(basins):
    """Lê apenas as janelas das bacias em uma grade virtual de 30 m."""
    rows = []
    dem = GEOSAMPA / 'MDE_ESP_v2/MDE_ESP_v2.tif'
    with rasterio.open(dem) as source:
        # Reprojeção virtual mantém leitura restrita às janelas das bacias.
        left, bottom, right, top = basins.total_bounds + np.array([-90, -90, 90, 90])
        with WarpedVRT(
            source,
            crs=CRS,
            transform=from_origin(left, top, RESOLUTION_M, RESOLUTION_M),
            width=int(np.ceil((right - left) / RESOLUTION_M)),
            height=int(np.ceil((top - bottom) / RESOLUTION_M)),
            resampling=Resampling.bilinear,
            nodata=np.nan,
            dtype='float32',
        ) as vrt:
            # Derivadas na grade UTM de 30 metros, nunca em graus geográficos.
            assert abs(vrt.transform.a + vrt.transform.e) < 1e-6
            resolution = vrt.transform.a
            for bid, geom in basins.geometry.items():
                window = geometry_window(vrt, [geom], pad_x=2, pad_y=2)
                z = vrt.read(1, window=window, masked=True).filled(np.nan)
                inside = geometry_mask([geom], z.shape, vrt.window_transform(window), invert=True)
                rows.append({'bacia_id': bid, **terrain_stats(z, inside, resolution)})
            raster_info = {
                'crs_original': str(source.crs),
                'nodata_original': source.nodata,
                'resolucao_m': resolution,
                'reamostragem': 'bilinear',
                'regra_zonal': 'centro do pixel; halo de 2 pixels para derivadas',
            }
    terrain = pd.DataFrame(rows)
    return terrain, raster_info


# ── Interseção das quadras e composição anual ──────────────────────


def extract_land_snapshots(basins):
    """Calcula proporções de área e cobertura para cada safra fiscal."""
    snapshots, quality = {}, {}
    field = LAND_FIELD
    layers = {}
    for year in LAND_YEARS:
        path = next((GEOSAMPA / 'uso_solo').glob(f'*_{year}_*.gpkg'))
        layer = pyogrio.read_dataframe(path, fid_as_index=True).to_crs(CRS)
        assert layer.an_referencia.eq(year).all()
        layer.geometry = shapely.force_2d(layer.geometry).make_valid()
        layers[year] = layer
    # Um vocabulário comum mantém o significado das colunas entre safras.
    categories = sorted(
        set(v for layer in layers.values() for v in layer[field].fillna('NAO_INFORMADO'))
    )
    mapping = {f'uso_solo__classe_{i:02d}_fracao': cat for i, cat in enumerate(categories)}
    for year, layer in layers.items():
        print('Uso do solo:', year, flush=True)
        measures = clip_measure(basins, layer, 'area')
        measures['classe'] = measures.fonte_id.map(layer[field].fillna('NAO_INFORMADO'))
        total = measures.groupby('bacia_id').medida.sum().reindex(basins.index, fill_value=0)
        table = pd.DataFrame(index=basins.index.rename('bacia_id'))
        table['uso_solo__cobertura'] = (total / basins.area).clip(upper=1)
        table['uso_solo__sobreposicao_excesso'] = (total / basins.area - 1).clip(lower=0)
        # Sem quadra na bacia, a proporção é desconhecida, e não zero.
        for col, cat in mapping.items():
            areas = measures.loc[measures.classe.eq(cat)].groupby('bacia_id').medida.sum()
            table[col] = (areas.reindex(basins.index, fill_value=0) / basins.area).where(
                total.gt(0)
            )
        snapshots[year] = table
        quality[str(year)] = {
            'feicoes': len(layer),
            'cobertura_media': float(table['uso_solo__cobertura'].mean()),
            'bacias_sem_cobertura': int(total.eq(0).sum()),
        }
    return snapshots, mapping, quality


def annual_land_features(snapshots):
    """Associa a cada ano a última safra estritamente anterior."""
    yearly = []
    # Não preenche 2013–2014 com uma safra que ainda estava no futuro.
    for year in range(2013, 2027):
        ref = reference_year(year)
        table = snapshots[ref].copy() if ref else snapshots[2014].copy() * np.nan
        table['uso_solo__idade_anos'] = year - ref if ref else np.nan
        table['ano'] = year
        yearly.append(table.reset_index())
    land = pd.concat(yearly, ignore_index=True)
    return land


# ── Construção dos intermediários com cache ────────────────────────


def build_new_sources(force=False):
    """Orquestra extração e exportação; reutiliza somente cache íntegro."""
    # ── 1. Confere fontes, código e produtos antes de usar o cache ──
    paths = source_paths()
    basin_path = next((GEOSAMPA / 'bacia_hidrografica/dados').glob('*.gpkg'))
    signature = {str(p.relative_to(ROOT)): sha256(p) for p in paths + [basin_path]}
    codes = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in [Path(__file__), ROOT / 'src/processamento/atributos_espaciais.py']
    }
    if not force and all(p.exists() for p in [AUDIT, TERRAIN, LAND]):
        audit = json.loads(AUDIT.read_text(encoding='utf-8'))
        if (
            audit['fontes_sha256'] == signature
            and audit['codigos_sha256'] == codes
            and audit['produtos_sha256']
            == {str(p.relative_to(ROOT)): sha256(p) for p in [TERRAIN, LAND]}
        ):
            return pd.read_parquet(TERRAIN), pd.read_parquet(LAND), audit
    basins, _ = load_layer('bacia_hidrografica')
    basins = basins[basins.tx_abrangencia.isin(['Dentro', 'Parcial'])]

    # ── 2. Extrai relevo e classes de uso do solo de cada safra ──────
    terrain, raster_info = extract_terrain(basins)
    snapshots, mapping, quality = extract_land_snapshots(basins)
    land = annual_land_features(snapshots)

    # ── 3. Persiste tabelas e evidência de proveniência ──────────────
    terrain.to_parquet(TERRAIN, index=False)
    land.to_parquet(LAND, index=False)
    audit = {
        'fontes_sha256': signature,
        'codigos_sha256': codes,
        'raster': raster_info,
        'categorias': mapping,
        'qualidade_uso_solo': quality,
        'regra_temporal': 'Safra estritamente anterior ao ano; antes de 2015 ausente. Ano de referencia nao comprova disponibilidade publica historica.',
        'limitacoes': [
            'Uso predominante por quadra fiscal nao mede impermeabilizacao nem cobertura vegetal.',
            'MDE estatico aplicado retrospectivamente; declividade derivada da grade reprojetada.',
        ],
        'produtos_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in [TERRAIN, LAND]},
    }
    dump(AUDIT, audit)
    return terrain, land, audit


if __name__ == '__main__':
    build_new_sources()
