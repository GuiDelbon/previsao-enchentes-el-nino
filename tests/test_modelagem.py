"""
Testes unitários de integridade da modelagem baseline (bacia/dia).

Verifica cálculos de janelas meteorológicas, tratamento de horário de verão,
conservação de positivos e independência temporal.
"""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.utils import ROOT
from src.bases.montar_base import chuva_diaria, rotular, conferir_entradas


class TestBase(unittest.TestCase):
    def horas(self, start='2023-01-01', end='2023-01-10'):
        """Gera série horária sintética para as duas estações."""
        times = pd.date_range(
            start, end, freq='h', tz='America/Sao_Paulo', inclusive='left',
        ).tz_convert('UTC')
        return pd.concat([
            pd.DataFrame({'estacao': s, 'instante_utc': times, 'precipitacao_mm': 1.0})
            for s in ['A701', 'A771']
        ], ignore_index=True)

    def test_zero_preservado_e_dia_incompleto_nao_vira_seco(self):
        """Dia com hora faltante deve ser NaN, não zero silencioso."""
        hourly = self.horas()
        hourly.loc[hourly.instante_utc.ge(pd.Timestamp('2023-01-06 03:00', tz='UTC')), 'precipitacao_mm'] = 0.0
        hourly.loc[0, 'precipitacao_mm'] = np.nan

        daily = chuva_diaria(hourly).set_index('data')
        self.assertTrue(pd.isna(daily.loc['2023-01-01', 'chuva_dia_mm_A701']))
        self.assertEqual(daily.loc['2023-01-07', 'chuva_dia_mm_A701'], 0.0)
        self.assertTrue(pd.isna(daily.loc['2023-01-04', 'chuva_3dias_anteriores_mm_A701']))
        self.assertEqual(daily.loc['2023-01-05', 'chuva_3dias_anteriores_mm_A701'], 72.0)

    def test_mirante_sem_interlagos_desde_2013(self):
        """Mirante funciona mesmo sem dados de Interlagos nos anos iniciais."""
        hourly = self.horas('2013-01-01', '2013-01-10')
        daily = chuva_diaria(hourly[hourly.estacao.eq('A701')]).set_index('data')
        self.assertEqual(daily.loc['2013-01-05', 'chuva_3dias_anteriores_mm_A701'], 72.0)
        self.assertFalse(any('A771' in c for c in daily.columns))

    def test_arquivo_novo_exige_reprocessamento(self):
        """Inclusão de arquivo não inventariado deve disparar erro."""
        validation = json.dumps({'status': 'APROVADO', 'resumo_sha256': 'abc'})
        summary = json.dumps({'produtos_sha256': {}})
        manifest = pd.DataFrame({'arquivo': ['antigo.csv'], 'sha256': ['abc']})

        with patch('pathlib.Path.read_text', side_effect=[validation, summary]), \
             patch('src.bases.montar_base.sha256', return_value='abc'), \
             patch('src.bases.montar_base.pd.read_csv', return_value=manifest), \
             patch('src.bases.montar_base.listar_fontes', return_value=[ROOT / 'antigo.csv', ROOT / 'novo.csv']):
            with self.assertRaisesRegex(ValueError, 'adicionadas ou removidas'):
                conferir_entradas()

    def test_dia_de_25_horas_nao_e_descartado(self):
        """Transição de horário de verão (dia de 25h) deve ser aceita normalmente."""
        daily = chuva_diaria(self.horas('2019-02-15', '2019-02-20')).set_index('data')
        self.assertEqual(daily.loc['2019-02-16', 'chuva_dia_mm_A701'], 25.0)

    def test_regiao_sem_positivo_e_multiplos_chamados(self):
        """Regiões sem chamados devem ter rótulo 0; contagem preserva total de chamados."""
        regions = pd.DataFrame({'bacia_id': [1, 2, 3]})
        days = pd.DataFrame({'data': pd.date_range('2023-01-01', periods=2)})
        events = pd.DataFrame({'bacia_id': [1, 1, 2], 'data': pd.to_datetime(['2023-01-01'] * 3)})

        result = rotular(regions, days, events)
        self.assertEqual(len(result), 6)
        self.assertEqual(result.alagamento_registrado.sum(), 2)
        self.assertEqual(result.n_registros.sum(), 3)
        self.assertTrue(result.loc[result.bacia_id.eq(3), 'alagamento_registrado'].eq(0).all())

    def test_janela_antecedente_nao_usa_chuva_do_dia(self):
        """Chuva dos 3 dias anteriores deve usar apenas t-1, t-2, t-3."""
        hourly = self.horas()
        before = chuva_diaria(hourly).set_index('data')
        hourly.loc[hourly.instante_utc.ge(pd.Timestamp('2023-01-05 03:00', tz='UTC')), 'precipitacao_mm'] = 100.0
        after = chuva_diaria(hourly).set_index('data')

        self.assertEqual(
            before.loc['2023-01-05', 'chuva_3dias_anteriores_mm_A701'],
            after.loc['2023-01-05', 'chuva_3dias_anteriores_mm_A701'],
        )


if __name__ == '__main__':
    unittest.main()
