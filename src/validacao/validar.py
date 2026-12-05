"""
Valida conservação de registros, proveniência e produtos do ETL.

Relê as camadas brutas, confere integridade de hashes, contagens,
correspondências espaciais e precipitação contra os CSVs originais.
"""
import json

import geopandas as gpd
import pandas as pd

from src.utils import ROOT, INTER, PROC, REPORT, GEOSAMPA, sha256, dump
from src.processamento.processar import processar_camadas, preparar_ocorrencias, listar_fontes


def main():
    report = REPORT
    summary = json.loads(
        (report / 'resumo_execucao.json').read_text(encoding='utf-8')
    )

    # ── Verifica hashes dos produtos gerados ────────────────────────
    for filename, expected_hash in summary['produtos_sha256'].items():
        assert sha256(ROOT / filename) == expected_hash, filename

    # ── Recalcula qualidade das camadas ─────────────────────────────
    layers, quality, events = processar_camadas()
    assert quality == summary['camadas']
    assert all(
        q['entrada'] == q['saida'] + q['sem_geometria_util']
        for q in quality
    )

    # ── Confere inventário de fontes ────────────────────────────────
    manifest = pd.read_csv(report / 'manifesto_fontes.csv')
    current = {str(p.relative_to(ROOT)) for p in listar_fontes()}
    assert current == set(manifest.arquivo), (
        'Inventário desatualizado; reprocessar.'
    )
    for r in manifest.itertuples():
        assert sha256(ROOT / r.arquivo) == r.sha256, r.arquivo

    # ── Valida tabela final de alagamentos ──────────────────────────
    all_events, expected_target = preparar_ocorrencias(events)
    assert len(all_events) == summary['ocorrencias_todos_tipos']

    flat = pd.read_parquet(PROC / 'alagamentos_enriquecidos.parquet')
    geo = gpd.GeoDataFrame(
        flat,
        geometry=gpd.points_from_xy(flat.x_utm_m, flat.y_utm_m),
        crs=31983,
    )
    assert len(flat) == len(expected_target) == summary['alagamentos']
    assert flat.registro_id.is_unique and flat.alagamento_registrado.eq(1).all()
    assert set(flat.registro_id) == set(expected_target.registro_id)
    assert geo.geometry.is_valid.all() and not geo.geometry.is_empty.any()

    pd.testing.assert_frame_equal(
        flat[expected_target.columns.drop('geometry')],
        pd.DataFrame(expected_target.drop(columns='geometry')),
    )
    assert flat.tipo_ocorrencia.eq('ALAGAMENTO').all()

    # ── Verifica distâncias não-negativas ───────────────────────────
    for c in flat.filter(like='__distancia_m_atual'):
        assert flat[c].notna().all() and flat[c].ge(0).all()

    # ── Conferência de distâncias em amostra determinística ─────────
    for key in ['rede_drenagem', 'reservatorio_amortecimento', 'pluviometro']:
        if key + '__distancia_m_atual' not in flat:
            assert key == 'pluviometro' and not (GEOSAMPA / key).exists()
            continue
        source = layers[key]
        for idx in [0, len(geo) // 2, len(geo) - 1]:
            expected = source.geometry.distance(geo.geometry.iloc[idx]).min()
            actual = flat[key + '__distancia_m_atual'].iloc[idx]
            assert abs(expected - actual) < 1e-6, (key, idx)

    # ── Verifica joins poligonais ───────────────────────────────────
    for key in [
        'bacia_hidrografica', 'carta_geotecnica_2024',
        'declividade', 'potencial_infiltracao',
    ]:
        assert flat.loc[
            flat[key + '__n_intersecoes'].ne(1), key + '__atributo_fid'
        ].isna().all()

    # ── Valida séries climáticas ────────────────────────────────────
    enso = pd.read_parquet(INTER / 'enso_mensal.parquet')
    assert enso.mes.is_unique
    assert not enso[['oni', 'roni']].isin([-99, -99.9, -9999]).any().any()

    # ── Valida precipitação INMET ───────────────────────────────────
    rain = pd.read_parquet(INTER / 'precipitacao_inmet_horaria.parquet')
    assert not rain.duplicated(['estacao', 'instante_utc']).any()
    assert rain.estacao.isin(['A701', 'A771']).all()
    assert str(rain.instante_utc.dt.tz) == 'UTC'
    assert rain.precipitacao_mm.dropna().ge(0).all()

    inmet = pd.DataFrame(summary['inmet_arquivos'])
    assert set(rain.fonte_arquivo) == set(inmet.loc[inmet.incluido, 'arquivo'])

    # Compara chuva exportada com cada CSV original
    for source, rows in rain.groupby('fonte_arquivo'):
        raw = pd.read_csv(
            ROOT / source, sep=';', encoding='latin-1',
            skiprows=8, usecols=[2], decimal=',',
        ).iloc[:, 0]
        expected_rain = raw.mask(raw.lt(0)).reset_index(drop=True)
        actual_rain = (
            rows.sort_values('instante_utc')
            .precipitacao_mm.reset_index(drop=True)
        )
        pd.testing.assert_series_equal(
            actual_rain, expected_rain,
            check_names=False, check_dtype=False,
        )

    # ── Resultado da validação ──────────────────────────────────────
    result = {
        'status': 'APROVADO',
        'camadas_validadas': len(quality),
        'fontes_com_hash_conferido': len(manifest),
        'alagamentos_validados': len(flat),
        'verificacoes': [
            'conservacao de linhas', 'CRS e geometrias',
            'originais inalterados', 'filtro de alvo',
            'joins sem multiplicacao',
            'ambiguidades sem atribuicao arbitraria',
            'distancias nao negativas',
            'sentinelas ENSO removidas',
            'integridade dos produtos e correspondencia com os chamados brutos',
            'estacoes e horarios INMET',
        ],
    }
    result['resumo_sha256'] = sha256(report / 'resumo_execucao.json')
    dump(report / 'validacao.json', result)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        REPORT.mkdir(parents=True, exist_ok=True)
        dump(REPORT / 'validacao.json', {'status': 'REPROVADO', 'erro': repr(error)})
        raise
