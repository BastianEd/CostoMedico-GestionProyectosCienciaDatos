"""Pruebas automáticas: métricas del notebook (RF02, RNF01, RNF05) y arranque del dashboard."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parents[1]


def test_metricas_cumplen_metas():
    m = json.loads((RAIZ / "metricas_modelo.json").read_text(encoding="utf-8"))
    assert m["r2_test"] >= 0.85
    assert m["mae_test_usd"] < 2100
    assert m["tiempo_lote_seg"] <= 5
    assert m["brecha_mae_sexo_pct"] < 10
    assert 0.8 <= m["dir_sexo"] <= 1.25
    assert 0.8 <= m["dir_region"] <= 1.25


def test_dashboard_arranca_sin_errores():
    app = AppTest.from_file(str(RAIZ / "app_dashboard_salud-v2.py"), default_timeout=600).run()
    assert not app.exception
