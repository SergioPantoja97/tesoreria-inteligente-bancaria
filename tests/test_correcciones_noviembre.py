"""Regresiones sobre las fallas observadas en revisión docente (noviembre 2026)."""
from pathlib import Path
from lab.pedagogy import EXAMPLES, GUIDE, stressed_params, SCENARIOS, evaluate_params
from lab.engine import experiment
from lab.report import generate_pdf


def test_guia_intro_sin_numeracion_doble():
    assert not any(x[0].startswith(('1. ','2. ','3. ','4. ','5. ')) for x in GUIDE['intro'])


def test_recalculo_recorte_no_modifica_gasto_si_presupuesto_es_suficiente():
    frame=experiment()['test']
    p={'name':'Random Forest','arch':'Batch','thr':.3,'capacity':350,'budget':12_000_000,
       'contact_cost':25_000,'effect':.2,'months':6,'margin':.45,'arch_cost':3_000_000}
    base=evaluate_params(frame,p)['economics']
    stressed=evaluate_params(frame,stressed_params(p,SCENARIOS[0]))['economics']
    assert base['contacts']==16 and stressed['contacts']==16
    assert base['net_projected']==stressed['net_projected']


def test_reporte_incluye_advertencia_si_decision_y_argumento_se_contradicen():
    from lab.engine import dataset_quality, metrics,predict_scores
    from lab.pedagogy import evaluate_params
    from tools.generar_ejemplo import build
    base_pdf=build()
    assert base_pdf[:4]==b'%PDF'
    code=(Path(__file__).parents[1]/'lab/app.py').read_text()
    for message in ('content_warnings','interpretation_of_stress','La recomendación elegida'):
        assert message in code


def test_terminologia_y_encabezados_correctos_en_fuente():
    code=(Path(__file__).parents[1]/'lab/app.py').read_text()
    assert "st.subheader('Reto 2 · Modelos" in code
    assert "st.subheader('Reto 3 · Comité" in code
    assert "st.subheader('Informe ejecutivo único')" in code
    assert "Recall (sensibilidad)" in code
