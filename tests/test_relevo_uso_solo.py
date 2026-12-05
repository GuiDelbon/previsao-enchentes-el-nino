"""Casos sintéticos independentes de relevo, NoData e safra histórica."""
import unittest
import numpy as np
from src.processamento.relevo_uso_solo import terrain_stats, reference_year


class TestNewSources(unittest.TestCase):
    def test_plano_inclinado_em_metros(self):
        z = np.tile(np.arange(7, dtype=float) * 30, (7, 1)) + 700
        inside = np.zeros((7, 7), dtype=bool)
        inside[2:5, 2:5] = True
        result = terrain_stats(z, inside)
        self.assertAlmostEqual(result['mde__declividade_media_graus'], 45)
        self.assertAlmostEqual(result['mde__altitude_media_m'], 790)
        self.assertEqual(result['mde__cobertura'], 1)

    def test_nodata_nao_vira_altitude_zero(self):
        z = np.full((5, 5), 800.)
        z[2, 2] = np.nan
        result = terrain_stats(z, np.ones((5, 5), dtype=bool))
        self.assertEqual(result['mde__cobertura'], 24/25)
        self.assertEqual(result['mde__altitude_media_m'], 800)
        self.assertEqual(result['mde__declividade_media_graus'], 0)
        missing = terrain_stats(z * np.nan, np.ones((5, 5), dtype=bool))
        self.assertTrue(np.isnan(missing['mde__altitude_media_m']))

    def test_safra_nunca_vem_do_futuro(self):
        for year, expected in [(2013, None), (2014, None), (2015, 2014),
                               (2018, 2014), (2019, 2018), (2021, 2018),
                               (2022, 2021), (2026, 2021)]:
            self.assertEqual(reference_year(year), expected)
