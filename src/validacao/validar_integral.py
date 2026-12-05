"""
Auditoria independente dos produtos integrais, rótulos, fontes e regras temporais.

Verifica conformidade dos hashes das fontes e intermediários, conservação dos
registros de alagamento, integridade do calendário e janelas defasadas de histórico.
"""

import json

import numpy as np
import pandas as pd

from src.utils import ROOT, REPORT, sha256, dump
from src.bases.montar_base import conferir_entradas
from src.bases.base_integral import BASE, AUDIT
from src.processamento.relevo_uso_solo import verify_new_sources, reference_year


# ── Verificações por componente da base ────────────────────────────


def validar_fontes(metadata):
    """Confere os produtos e relê os hashes das fontes inventariadas."""
    for name, digest in metadata['atributos_sha256'].items():
        assert sha256(ROOT / name) == digest, name

    for filename in ['atributos_espaciais.json', 'meteorologia.json', 'relevo_uso_solo.json']:
        audit = json.loads((REPORT / filename).read_text(encoding='utf-8'))
        for name, digest in audit['fontes_sha256'].items():
            assert sha256(ROOT / name) == digest, name


def validar_esquema(base, metadata):
    """Confere preditores, chaves únicas e uma partição por dia."""
    required = {
        'espacial',
        'meteorologia',
        'clima',
        'calendario',
        'historico',
        'relevo',
        'uso_solo',
    }
    assert set(metadata['grupos']) == required
    assert set(metadata['variaveis']) == set(sum(metadata['grupos'].values(), []))

    forbidden = {'alagamento_registrado', 'n_registros', 'particao', 'bacia_id', 'data', 'ano'}
    assert not forbidden.intersection(metadata['variaveis'])

    keys = pd.MultiIndex.from_frame(base[['bacia_id', 'data']])
    assert not keys.duplicated().any()
    assert base.groupby('data').size().eq(248).all()
    assert base.groupby('data').particao.nunique().eq(1).all()
    assert base.data.min().year == 2013


def validar_relevo_uso_solo(base, metadata):
    """Reconstrói as associações anuais e confere cobertura e proporções."""
    land_cols = metadata['grupos']['uso_solo']
    assert base.loc[base.ano.le(2014), land_cols].isna().all().all()
    assert base['mde__cobertura'].between(0, 1).all()
    assert base['mde__altitude_p10_m'].le(base['mde__altitude_p90_m']).all()
    for year, rows in base.groupby('ano'):
        ref = reference_year(year)
        if ref:
            assert rows['uso_solo__idade_anos'].eq(year - ref).all()
    land = pd.read_parquet(ROOT / 'data/interim/uso_solo_bacia_ano.parquet')
    terrain = pd.read_parquet(ROOT / 'data/interim/relevo_bacias.parquet')
    assert not land.duplicated(['bacia_id', 'ano']).any()
    land_audit = json.loads((REPORT / 'relevo_uso_solo.json').read_text(encoding='utf-8'))
    classes = list(land_audit['categorias'])
    available = land['uso_solo__cobertura'].notna()
    # A soma das classes inclui eventuais sobreposições; a cobertura é limitada a 1.
    np.testing.assert_allclose(
        land.loc[available, classes].sum(axis=1),
        land.loc[available, 'uso_solo__cobertura']
        + land.loc[available, 'uso_solo__sobreposicao_excesso'],
        atol=1e-6,
    )
    keys_land = pd.MultiIndex.from_frame(base[['bacia_id', 'ano']])
    # Confere cada associação, não apenas médias ou contagens agregadas.
    expected_land = land.set_index(['bacia_id', 'ano']).reindex(keys_land)[land_cols]
    np.testing.assert_allclose(base[land_cols], expected_land, rtol=1e-6, equal_nan=True)
    terrain_cols = metadata['grupos']['relevo']
    np.testing.assert_allclose(
        base[terrain_cols],
        terrain.set_index('bacia_id').reindex(base.bacia_id)[terrain_cols],
        rtol=1e-6,
        equal_nan=True,
    )


def validar_rotulos(base):
    """Refaz o alvo a partir das ocorrências, sem confiar no rótulo da base."""
    keys = pd.MultiIndex.from_frame(base[['bacia_id', 'data']])
    events = pd.read_parquet(ROOT / 'data/processed/alagamentos_enriquecidos.parquet')
    event_keys = pd.MultiIndex.from_arrays(
        [events.bacia_hidrografica__atributo_fid.astype(int), events.data]
    )
    assert np.array_equal(base.alagamento_registrado.to_numpy(), keys.isin(event_keys))
    assert int(base.n_registros.sum()) == int(events.data.isin(base.data.unique()).sum())

    return events


def validar_historico(base, events):
    """Recalcula uma janela de 30 dias em datas de controle."""
    for date in pd.to_datetime(['2016-08-01', '2021-07-01', '2025-01-15']):
        rows = base[base.data.eq(date)]
        if rows.empty:
            continue
        # A janela inclusiva t-36 até t-7 tem 30 dias e respeita o atraso do histórico.
        start = date - pd.Timedelta(days=36)
        end = date - pd.Timedelta(days=7)
        expected = (
            events.loc[events.data.between(start, end)]
            .groupby('bacia_hidrografica__atributo_fid')
            .size()
        )
        np.testing.assert_array_equal(
            rows.historico__registros_30d, rows.bacia_id.map(expected).fillna(0)
        )


def validar_atributos_espaciais():
    """Confere conservação de áreas e crescimento do cadastro de reservatórios."""
    spatial = pd.read_parquet(ROOT / 'data/interim/atributos_bacias.parquet')
    spatial_audit = json.loads((REPORT / 'atributos_espaciais.json').read_text(encoding='utf-8'))
    categories = spatial_audit['categorias']

    for prefix in ['declividade', 'geotecnia', 'infiltracao']:
        fields = {v['campo'] for v in categories.values() if v['fonte'] == prefix}
        for field in fields:
            columns = [
                k for k, v in categories.items() if v['fonte'] == prefix and v['campo'] == field
            ]
            total = spatial[columns].sum(axis=1)
            np.testing.assert_allclose(
                total,
                spatial[prefix + '__cobertura'] + spatial[prefix + '__sobreposicao_excesso'],
                atol=1e-6,
            )

    reservoirs = pd.read_parquet(ROOT / 'data/interim/reservatorios_bacia_ano.parquet')
    assert not reservoirs.duplicated(['bacia_id', 'ano']).any()
    assert reservoirs.groupby('bacia_id').reservatorio__numero.diff().dropna().ge(0).all()


def validar_meteorologia():
    """Confronta totais diários com as observações horárias das estações."""
    weather = pd.read_parquet(ROOT / 'data/interim/meteorologia_diaria.parquet')
    assert weather.loc[weather.data.lt('2018-03-14'), 'A771__chuva__sum'].isna().all()

    hourly = pd.read_parquet(ROOT / 'data/interim/precipitacao_inmet_horaria.parquet')
    hourly['data'] = (
        hourly.instante_utc.dt.tz_convert('America/Sao_Paulo').dt.tz_localize(None).dt.normalize()
    )
    for station in ['A701', 'A771']:
        for date in pd.to_datetime(['2013-01-05', '2019-02-16', '2025-01-10']):
            sample = hourly[hourly.estacao.eq(station) & hourly.data.eq(date)]
            value = weather.loc[weather.data.eq(date), station + '__chuva__sum'].iloc[0]
            if pd.notna(value):
                assert sample.precipitacao_mm.notna().all()
                assert abs(value - sample.precipitacao_mm.sum()) < 1e-6


# ── Execução e relatório da auditoria ───────────────────────────────


def main():
    """Executa todas as verificações antes de registrar a aprovação."""
    conferir_entradas()
    verify_new_sources()
    metadata = json.loads(AUDIT.read_text(encoding='utf-8'))
    assert sha256(BASE) == metadata['base_sha256']
    validar_fontes(metadata)

    base = pd.read_parquet(BASE)
    validar_esquema(base, metadata)
    validar_relevo_uso_solo(base, metadata)
    events = validar_rotulos(base)
    validar_historico(base, events)
    validar_atributos_espaciais()
    validar_meteorologia()

    # Só publica APROVADO depois de concluir todas as verificações.
    result = {
        'status': 'APROVADO',
        'base_sha256': sha256(BASE),
        'linhas': len(base),
        'positivos': int(base.alagamento_registrado.sum()),
        'variaveis': len(metadata['variaveis']),
        'verificacoes': [
            'fontes atuais e hashes',
            'todos os grupos de dados',
            'rotulos por ocorrencias',
            'conservacao de registros',
            'calendario uniforme',
            'historico atrasado',
            'composicao espacial e cobertura',
            'reservatorios por ano',
            'chuva horaria contra diaria',
            'MDE e uso do solo associados a todas as linhas',
            'safras anteriores e conservacao das fracoes de uso do solo',
        ],
    }
    dump(REPORT / 'validacao_integral.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        dump(REPORT / 'validacao_integral.json', {'status': 'REPROVADO', 'erro': repr(error)})
        raise
