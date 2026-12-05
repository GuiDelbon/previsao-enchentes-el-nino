"""
Testes unitários de integridade da modelagem integral.

Verifica interseções geométricas exatas, defasagem estrita de histórico
(atraso de 7 dias), filtragem de colunas constantes e amostragem com pesos.
"""
import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from src.bases.base_integral import history_features
from src.processamento.atributos_espaciais import clip_measure
from src.modelagem.buscar_modelos import sample_training, fit_model


class TestIntegral(unittest.TestCase):
    def test_intersecao_preserva_area_e_limites(self):
        """Área intersectada entre geometrias deve ser conservada exatamente."""
        regions = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], index=[5], crs=31983)
        layer = gpd.GeoDataFrame(geometry=[box(-1, 0, 1, 2), box(1, 0, 3, 2)], index=[7, 8], crs=31983)

        measures = clip_measure(regions, layer, 'area')
        self.assertEqual(measures.medida.sum(), 4.0)
        self.assertEqual(set(measures.fonte_id), {7, 8})

    def test_historico_exclui_presente_e_seis_dias_anteriores(self):
        """Janela histórica deve excluir estritamente t até t-6 (atraso de 7 dias)."""
        dates = pd.date_range('2013-01-01', periods=400)
        counts = pd.Series(0, index=dates)
        counts.iloc[390] = 1

        features = history_features(counts, dates)
        self.assertEqual(features.iloc[396].historico__registros_30d, 0)
        self.assertEqual(features.iloc[397].historico__registros_30d, 1)

        changed = counts.copy()
        changed.iloc[398:] = 100
        pd.testing.assert_frame_equal(
            features.iloc[:398],
            history_features(changed, dates).iloc[:398],
        )

    def test_hist_filtra_constantes_somente_no_treino(self):
        """Pipeline do HistGradientBoosting deve descartar colunas invariantes do treino."""
        frame = pd.DataFrame({
            'alagamento_registrado': [1] * 10 + [0] * 100,
            'constante': 0.0,
            'vazia': np.nan,
            'variavel': np.arange(110, dtype=float),
        })
        config = {
            'familia': 'hist',
            'parametros': {'max_leaf_nodes': 7, 'l2_regularization': 10.0},
            'negativos_por_positivo': 10,
        }
        model, _ = fit_model(frame, ['constante', 'vazia', 'variavel'], config)
        self.assertEqual(model.named_steps['colunas'].transformers_[0][2], ['variavel'])

        changed = frame.copy()
        changed['constante'] = 100.0
        changed['vazia'] = 500.0
        np.testing.assert_allclose(
            model.predict_proba(frame[['constante', 'vazia', 'variavel']]),
            model.predict_proba(changed[['constante', 'vazia', 'variavel']]),
        )

    def test_amostragem_conserva_positivos_e_pesos(self):
        """Subamostragem de negativos preserva todos os positivos e a soma dos pesos."""
        frame = pd.DataFrame({'alagamento_registrado': [1] * 10 + [0] * 1000})
        sampled, weights = sample_training(frame, 10)

        self.assertEqual(sampled.alagamento_registrado.sum(), 10)
        self.assertEqual(len(sampled), 110)
        self.assertEqual(weights[sampled.alagamento_registrado.eq(0)].sum(), 1000.0)


if __name__ == '__main__':
    unittest.main()
