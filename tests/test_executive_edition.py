from pathlib import Path
from lab.pedagogy import CASE, EXAMPLES,DECISION_PROMPTS,SCENARIOS,stressed_params
from lab.engine import experiment
from lab.pedagogy import evaluate_params
from lab.report import generate_pdf

def test_mission_executive_and_roles():
    assert 'ficticia' in CASE['company']
    assert 'Comité Ejecutivo' in CASE['mandate']
    assert 'Kafka' in CASE['conflict']
    assert len(DECISION_PROMPTS)>=5

def test_model_answers_are_detailed_and_conditioned():
    assert len(EXAMPLES)==6
    for k,v in EXAMPLES.items():
        assert len(v)>380,k
    assert '90 días' in EXAMPLES['pilot']
    assert 'REEMPLAZAR' in EXAMPLES['blueprint']
    assert 'leakage' in EXAMPLES['diagnosis']

def test_stress_calculation_is_reproducible_with_sample():
    frame=experiment()['test']
    base={'name':'Regresión logística','arch':'Batch','thr':.15,'capacity':350,'budget':12_000_000,
       'contact_cost':25_000,'effect':.2,'months':6,'margin':.45,'arch_cost':3_000_000}
    first=evaluate_params(frame,base)['economics']
    repeat=evaluate_params(frame,base)['economics']
    assert first['net_projected']==repeat['net_projected']
    rec=evaluate_params(frame,stressed_params(base,SCENARIOS[0]))['economics']
    assert rec['contacts']<=first['contacts']

def test_executive_report_contains_mandate_and_decision():
    from tools.generar_ejemplo import build
    import fitz
    data=build()
    assert data.startswith(b'%PDF')
    with fitz.open(stream=data,filetype='pdf') as pdf:
        txt=' '.join(p.get_text() for p in pdf)
        for label in ('EXECUTIVE EDITION','NexoTel Colombia','Comité de Inversión',
           'Comparación de estrategias','Recorte del presupuesto','Solicitar más evidencia'):
            assert label in txt,label
        assert 3<=len(pdf)<=6

def test_application_still_preserves_kafka_receipt_and_source():
    text=(Path(__file__).parents[1]/'lab/app.py').read_text()
    for token in ('exchange_event(cid,event_type,st.session_state.id)',
                  "receipt['mode']", "ev.get('partition'", 'st.session_state.experiments',
                  "st.session_state.stress_selection", 'generate_pdf(info)',
                  'Sensibilidad: ¿qué efectividad', 'Auditoría técnica del último evento'):
        assert token in text,token
