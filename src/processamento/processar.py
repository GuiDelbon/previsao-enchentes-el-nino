"""
ETL reproduzível dos arquivos locais GeoSampa, índices ENSO e precipitação INMET.

Lê as fontes brutas, padroniza CRS e geometrias, consolida ocorrências de
alagamento, cruza espacialmente com as camadas de contexto e exporta uma
tabela final enriquecida. Não altera os arquivos fonte.
"""
import platform

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely

from src.utils import (
    ROOT, GEOSAMPA, CLIMA, INTER, PROC, REPORT, CRS,
    sha256, dump, to_csv, norm,
)


# ── Descoberta e registro de fontes ─────────────────────────────────

def listar_fontes():
    """Descobre todos os arquivos brutos, incluindo eventuais novos."""
    return sorted([
        *GEOSAMPA.glob('*/dados/*.gpkg'),
        *GEOSAMPA.glob('*/metadados.xml'),
        *(CLIMA / 'el_nino').glob('*.csv'),
        *[
            p for p in (CLIMA / 'inmet').rglob('*')
            if p.is_file() and p.suffix.lower() == '.csv'
        ],
    ])


def registrar_fontes():
    """Registra hashes SHA-256 para garantir que as fontes não foram alteradas."""
    for p in [INTER, PROC, REPORT]:
        p.mkdir(parents=True, exist_ok=True)

    sources = listar_fontes()
    manifest = [
        {
            'arquivo': str(p.relative_to(ROOT)),
            'bytes': p.stat().st_size,
            'sha256': sha256(p),
        }
        for p in sources
    ]
    to_csv(pd.DataFrame(manifest), REPORT / 'manifesto_fontes.csv')
    return sources


# ── Processamento das camadas GeoSampa ──────────────────────────────

def processar_camadas():
    """
    Padroniza atributos, CRS e geometrias de todas as camadas GeoSampa.

    Repara geometrias inválidas, força 2D e separa as ocorrências
    das camadas de contexto espacial.
    """
    layers, quality, events = {}, [], []

    for p in sorted(GEOSAMPA.glob('*/dados/*.gpkg')):
        for layer, geom_type in pyogrio.list_layers(p):
            print('Processando', p.name, layer, flush=True)
            g = pyogrio.read_dataframe(p, layer=layer, fid_as_index=True)
            if g.crs is None:
                raise ValueError(f'CRS ausente: {p}')

            # Rastreabilidade: preserva o FID e a origem de cada feição
            g['fonte_fid'] = g.index
            g = g.reset_index(drop=True)
            g['fonte_arquivo'] = str(p.relative_to(ROOT))
            g['fonte_camada'] = layer

            # Limpa strings vazias
            for c in g.columns.drop('geometry'):
                if pd.api.types.is_string_dtype(g[c]):
                    g[c] = g[c].str.strip().replace('', pd.NA)

            # Repara geometrias em CRS métrico
            g = g.to_crs(CRS)
            z_count = int(g.geometry.has_z.sum())
            g.geometry = shapely.force_2d(g.geometry)

            invalid = g.geometry.notna() & ~g.geometry.is_valid
            g.loc[invalid, 'geometry'] = g.loc[invalid].geometry.make_valid()
            usable = (
                g.geometry.notna()
                & ~g.geometry.is_empty
                & g.geometry.is_valid
            )

            # Registra qualidade da camada
            q = {
                'arquivo': str(p.relative_to(ROOT)),
                'camada': layer,
                'entrada': len(g),
                'invalidas_reparadas': int(invalid.sum()),
                'geometrias_z_reduzidas_2d': z_count,
                'sem_geometria_util': int((~usable).sum()),
            }
            g = g.loc[usable].copy()
            q['saida'] = len(g)
            quality.append(q)

            assert g.crs.to_epsg() == 31983 and g.fonte_fid.is_unique

            # Separa ocorrências das camadas de contexto
            if 'riscoocorrencia' in layer:
                events.append(g)
            else:
                layers[p.parent.parent.name] = g

    if not events:
        raise ValueError(
            f"Nenhuma camada de ocorrências encontrada em {GEOSAMPA}"
        )
    return layers, quality, events


# ── Consolidação de ocorrências ─────────────────────────────────────

def preparar_ocorrencias(events):
    """
    Consolida chamados, sinaliza duplicatas e filtra alagamentos.

    Retorna a tabela completa de eventos e a tabela filtrada de alagamentos
    com coordenadas UTM e geográficas.
    """
    e = gpd.GeoDataFrame(pd.concat(events, ignore_index=True), crs=CRS)

    # Normaliza campos de data e tipo
    e['subprefeitura'] = e['subprefeit'].combine_first(e['subpreit'])
    e['data_original'] = e['data'].astype('string')
    e['data'] = pd.to_datetime(e['data'], errors='coerce').dt.normalize()
    e['tipo_ocorrencia'] = e['ocorrencia'].map(norm)
    e['registro_id'] = e['fonte_camada'] + ':' + e['fonte_fid'].astype(str)

    # Sinaliza duplicatas candidatas sem excluir
    e['duplicata_exata_candidata'] = pd.DataFrame({
        'data': e['data'],
        'tipo': e['tipo_ocorrencia'],
        'name': e['name'],
        'wkb': e.geometry.to_wkb(),
    }).duplicated(keep=False)

    # Filtra apenas alagamentos e adiciona coordenadas
    target = (
        e[e['tipo_ocorrencia'].eq('ALAGAMENTO')]
        .copy()
        .reset_index(drop=True)
    )
    target['alagamento_registrado'] = 1
    target['x_utm_m'] = target.geometry.x
    target['y_utm_m'] = target.geometry.y

    ll = target.to_crs(4326)
    target['longitude'] = ll.geometry.x
    target['latitude'] = ll.geometry.y

    return e, target


# ── Enriquecimento espacial ─────────────────────────────────────────

def enriquecer_espacialmente(target, layers):
    """
    Associa polígonos e distâncias em metros aos pontos de alagamento.

    Polígonos fornecem atributos apenas quando a correspondência é única.
    Empates de vizinho preservam a distância sem atribuição arbitrária.
    """
    join_stats = []

    # Mapa de camadas poligonais e seus campos de interesse
    polygon_fields = {
        'bacia_hidrografica': [
            'cd_identificador_bacia_hidrografica',
            'nm_bacia_hidrografica',
            'nm_bacia_hidrografica_principal',
        ],
        'carta_geotecnica_2024': [
            'tx_unidade_geotecnica', 'tx_tipo_rocha', 'tx_tipo_relevo',
        ],
        'declividade': [
            'cd_classe_declividade', 'nm_classe_declividade',
        ],
        'potencial_infiltracao': ['dc_potencial_infiltracao'],
    }

    # Cruzamento com camadas poligonais
    for key, cols in polygon_fields.items():
        print('Cruzando polígonos:', key, flush=True)
        right = layers[key][['fonte_fid', *cols, 'geometry']].rename(
            columns={'fonte_fid': 'atributo_fid'}
        )
        joined = gpd.sjoin(
            target[['registro_id', 'geometry']],
            right, how='inner', predicate='intersects',
        )
        counts = joined.groupby('registro_id').size()
        target[key + '__n_intersecoes'] = (
            target.registro_id.map(counts).fillna(0).astype(int)
        )

        # Só atribui correspondência única (sem escolha arbitrária)
        unique = joined[joined.registro_id.map(counts).eq(1)].set_index(
            'registro_id'
        )
        for c in ['atributo_fid', *cols]:
            target[key + '__' + c] = target.registro_id.map(unique[c])

        join_stats.append({
            'camada': key,
            'sem_correspondencia': int(
                (target[key + '__n_intersecoes'] == 0).sum()
            ),
            'ambiguos': int((target[key + '__n_intersecoes'] > 1).sum()),
        })

    # Cálculo de distâncias às camadas lineares e pontuais
    for key in ['rede_drenagem', 'reservatorio_amortecimento', 'pluviometro']:
        if key == 'pluviometro' and key not in layers:
            print(f'Camada ausente: {key}; distância não calculada.', flush=True)
            continue

        print('Calculando distâncias:', key, flush=True)
        right = layers[key][['fonte_fid', 'geometry']].rename(
            columns={'fonte_fid': 'vizinho_fid'}
        )
        joined = gpd.sjoin_nearest(
            target[['registro_id', 'geometry']],
            right, how='left', distance_col='distancia_m',
        )
        counts = joined.groupby('registro_id').size()
        target[key + '__distancia_m_atual'] = target.registro_id.map(
            joined.groupby('registro_id').distancia_m.min()
        )
        unique = joined[joined.registro_id.map(counts).eq(1)].set_index(
            'registro_id'
        )
        target[key + '__vizinho_fid'] = target.registro_id.map(
            unique.vizinho_fid
        )
        target[key + '__n_vizinhos_empatados'] = target.registro_id.map(counts)

    return target, join_stats


# ── Processamento ENSO ──────────────────────────────────────────────

def processar_enso():
    """
    Limpa sentinelas dos índices mensais ONI/RONI.

    Categorias de limiar são apenas descritivas, não classificações
    oficiais de episódios ENSO.
    """
    climate = None
    climate_quality = []

    for name in ['oni', 'roni']:
        c = pd.read_csv(CLIMA / 'el_nino' / f'{name}.csv')
        c.columns = ['mes', name]
        c['mes'] = pd.to_datetime(c['mes'], errors='raise')

        # Remove sentinelas de ausência
        values = pd.to_numeric(c[name], errors='raise')
        missing = values.isin([-99, -99.9, -9999])
        c[name] = values.mask(missing)
        assert not c.mes.duplicated().any()

        climate_quality.append({
            'indice': name,
            'linhas': len(c),
            'sentinelas_ausencia': int(missing.sum()),
            'inicio_valido': c.loc[c[name].notna(), 'mes'].min(),
            'fim_valido': c.loc[c[name].notna(), 'mes'].max(),
        })

        # Categorias descritivas por limiar (não oficiais)
        c[name + '_limiar_descritivo'] = pd.Series(
            pd.NA, index=c.index, dtype='string'
        )
        c.loc[c[name].notna(), name + '_limiar_descritivo'] = 'entre_-0.5_e_0.5'
        c.loc[c[name] >= 0.5, name + '_limiar_descritivo'] = 'maior_igual_0.5'
        c.loc[c[name] <= -0.5, name + '_limiar_descritivo'] = 'menor_igual_-0.5'

        climate = (
            c if climate is None
            else climate.merge(c, on='mes', how='outer', validate='one_to_one')
        )

    climate = climate.sort_values('mes')
    climate.to_parquet(INTER / 'enso_mensal.parquet', index=False)
    return climate, climate_quality


# ── Processamento INMET ─────────────────────────────────────────────

def processar_inmet():
    """
    Extrai chuva horária de Mirante (A701) e Interlagos (A771).

    Registra no inventário todas as estações encontradas. Precipitação
    negativa vira ausência; zero é preservado como observação válida.
    """
    tables, inventory = [], []

    for path in sorted(
        p for p in (CLIMA / 'inmet').rglob('*')
        if p.is_file() and p.suffix.lower() == '.csv'
    ):
        # O INMET usa 8 linhas de metadados, ponto-e-vírgula e vírgula decimal
        with path.open(encoding='latin-1') as stream:
            metadata = dict(
                line.strip().split(';', 1)
                for line in [next(stream) for _ in range(8)]
            )
        metadata = {norm(key).rstrip(':'): value for key, value in metadata.items()}
        station = metadata['CODIGO (WMO)']
        selected = metadata['UF'] == 'SP' and station in {'A701', 'A771'}

        inventory.append({
            'arquivo': str(path.relative_to(ROOT)),
            'estacao': station,
            'nome': metadata.get('ESTACAO', metadata.get('ESTAC?O')),
            'uf': metadata['UF'],
            'incluido': selected,
        })
        if not selected:
            continue

        # Lê dados horários de precipitação
        frame = pd.read_csv(
            path, sep=';', decimal=',', encoding='latin-1',
            skiprows=8, usecols=[0, 1, 2], dtype=str,
        )
        frame.columns = ['data', 'hora', 'precipitacao_mm']
        hour = (
            frame.hora.str.replace(' UTC', '', regex=False)
            .str.replace(':', '', regex=False)
            .str.zfill(4)
        )
        timestamp = pd.to_datetime(
            frame.data.str.replace('/', '-', regex=False) + ' ' + hour,
            format='%Y-%m-%d %H%M', utc=True, errors='raise',
        )
        rain = pd.to_numeric(
            frame.precipitacao_mm.str.replace(',', '.', regex=False),
            errors='raise',
        )

        tables.append(pd.DataFrame({
            'estacao': station,
            'instante_utc': timestamp,
            'precipitacao_mm': rain.mask(rain.lt(0)),
            'fonte_arquivo': str(path.relative_to(ROOT)),
        }))

    if not tables:
        raise ValueError('Nenhum CSV INMET de Mirante/Interlagos encontrado.')

    # Consolida e valida duplicatas
    hourly = (
        pd.concat(tables, ignore_index=True)
        .sort_values(['estacao', 'instante_utc'])
    )
    if hourly.duplicated(['estacao', 'instante_utc']).any():
        raise ValueError('INMET contém horários duplicados para a mesma estação.')

    hourly.to_parquet(INTER / 'precipitacao_inmet_horaria.parquet', index=False)

    quality = (
        hourly.groupby('estacao')
        .agg(
            inicio=('instante_utc', 'min'),
            fim=('instante_utc', 'max'),
            registros=('instante_utc', 'size'),
            validos=('precipitacao_mm', 'count'),
        )
        .reset_index()
        .to_dict('records')
    )
    return inventory, quality


# ── Orquestração principal ──────────────────────────────────────────

def main():
    # 1. Registra as fontes e invalida a aprovação anterior
    sources = registrar_fontes()
    (REPORT / 'validacao.json').unlink(missing_ok=True)

    # 2. Processa camadas GeoSampa e enriquece alagamentos
    layers, quality, events = processar_camadas()
    e, target = preparar_ocorrencias(events)
    target, coverage = enriquecer_espacialmente(target, layers)

    # 3. Processa séries climáticas e meteorológicas
    climate, enso_quality = processar_enso()
    inmet_inventory, rain_quality = processar_inmet()

    # 4. Associa ENSO e exporta tabela final
    target['mes'] = target.data.dt.to_period('M').dt.to_timestamp()
    target = target.merge(climate, on='mes', how='left', validate='many_to_one')

    flat = pd.DataFrame(target.drop(columns='geometry'))
    flat.to_parquet(PROC / 'alagamentos_enriquecidos.parquet', index=False)

    # 5. Relatório de execução com hashes de proveniência
    products = [
        PROC / 'alagamentos_enriquecidos.parquet',
        INTER / 'enso_mensal.parquet',
        INTER / 'precipitacao_inmet_horaria.parquet',
    ]
    summary = {
        'arquivos_fonte': len(sources),
        'camadas': quality,
        'ocorrencias_todos_tipos': len(e),
        'alagamentos': len(flat),
        'data_min': flat.data.min(),
        'data_max': flat.data.max(),
        'datas_ausentes': int(flat.data.isna().sum()),
        'duplicatas_candidatas_alagamentos': int(
            flat.duplicata_exata_candidata.sum()
        ),
        'cobertura': coverage,
        'enso': enso_quality,
        'inmet_arquivos': inmet_inventory,
        'inmet_qualidade': rain_quality,
        'ausentes_por_campo': flat.isna().sum().to_dict(),
        'produtos_sha256': {
            str(p.relative_to(ROOT)): sha256(p) for p in products
        },
        'pronto_para_treino': False,
        'versoes': {
            'python': platform.python_version(),
            'geopandas': gpd.__version__,
            'pandas': pd.__version__,
            'pyogrio': pyogrio.__version__,
            'shapely': shapely.__version__,
        },
    }
    dump(REPORT / 'resumo_execucao.json', summary)
    print(
        f'Processamento concluído: {len(flat)} alagamentos. '
        f'Execute python -m src.validacao.validar.',
        flush=True,
    )


if __name__ == '__main__':
    main()
