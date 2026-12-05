"""
Utilitários compartilhados entre os módulos do projeto RP2.

Centraliza constantes de caminhos, funções de I/O, normalização de texto
e métricas de avaliação de modelos para evitar duplicação entre pipelines.
"""
from pathlib import Path
import hashlib
import json
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ── Caminhos do projeto ─────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data'
RAW = OUT / 'raw'
GEOSAMPA = RAW / 'geosampa'
CLIMA = RAW / 'clima'
INTER = OUT / 'interim'
PROC = OUT / 'processed'
REPORT = ROOT / 'reports'

CRS = 'EPSG:31983'


# ── Funções de I/O ──────────────────────────────────────────────────

def sha256(path):
    """Calcula hash SHA-256 sem carregar o arquivo inteiro na memória."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    """Salva dicionário como JSON formatado em UTF-8."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding='utf-8',
    )


def to_csv(df, path):
    """Exporta DataFrame para CSV com encoding UTF-8 BOM."""
    df.to_csv(path, index=False, encoding='utf-8-sig')


# ── Normalização de texto ───────────────────────────────────────────

def norm(value):
    """Remove acentos, faz strip e converte para maiúsculas."""
    return ''.join(
        c for c in unicodedata.normalize('NFKD', str(value))
        if not unicodedata.combining(c)
    ).strip().upper()


# ── Métricas de avaliação de modelos ────────────────────────────────

def metricas(y, score, threshold):
    """
    Calcula métricas completas de classificação binária.

    Retorna precisão, recall, F1, AP, ROC-AUC, Gini e matriz de confusão
    para o limiar informado.
    """
    pred = score >= threshold
    auc = float(roc_auc_score(y, score)) if y.nunique() == 2 else None

    return {
        'amostras': len(y),
        'positivos': int(y.sum()),
        'prevalencia': float(y.mean()),
        'precisao': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'average_precision': (
            float(average_precision_score(y, score)) if y.sum() else None
        ),
        'roc_auc': auc,
        'gini_discriminacao': 2 * auc - 1 if auc is not None else None,
        'matriz_confusao_tn_fp_fn_tp': (
            confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
        ),
    }


def escolher_limiar(y, score):
    """
    Escolhe o limiar que maximiza F1 na curva precisão-recall.

    Deve ser usado apenas no conjunto de validação — o teste nunca
    escolhe parâmetros ou limiar.
    """
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    return float(thresholds[np.argmax(f1)])
