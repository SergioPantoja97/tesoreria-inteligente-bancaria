from pathlib import Path
import pytest
from lab.engine import experiment,dataset_quality,metrics,predict_scores,select_interventions,business_case
from lab.pedagogy import EXAMPLES,GUIDE,SCENARIOS,stressed_params,evaluate_params
from lab.report import generate_pdf


def test_independent_scenarios_are_reproducible():
    frame=experiment()['test']
    p={'name':'Regresión logística','arch':'Batch','thr':.15,'capacity':350,'budget':12_000_000,
       'contact_cost':25_000,'effect':.2,'months':6,'margin':.45,'arch_cost':3_000_000}
    baseline=evaluate_params(frame,p)
    reduced=evaluate_params(frame,stressed_params(p,SCENARIOS[0]))
    assert reduced['economics']['contacts']<=baseline['economics']['contacts']
    assert reduced['economics']['campaign_cost']<=baseline['economics']['campaign_cost']
    effectiveness=evaluate_params(frame,stressed_params(p,SCENARIOS[1]))
    assert effectiveness['economics']['projected_contribution']==pytest.approx(baseline['economics']['projected_contribution']/2)
    extra=evaluate_params(frame,stressed_params(p,SCENARIOS[2]))
    assert extra['economics']['net_projected']==pytest.approx(baseline['economics']['net_projected']-5_000_000)
    assert p['budget']==12_000_000 and p['effect']==.2 and p['arch_cost']==3_000_000


def test_pedagogical_examples_and_steps():
    assert len(EXAMPLES)==6
    assert all(len(EXAMPLES[x])>100 for x in ['diagnosis','arch_reason','decision_reason','pilot','risks','blueprint'])
    assert all(len(GUIDE[name])>=4 for name in ['intro','r1','r2','r3'])
    assert 'REEMPLAZAR' in EXAMPLES['blueprint']


def test_final_pdf_sections_experiments_stress_events(tmp_path):
    import fitz
    frame=experiment()['test']
    p={'name':'Regresión logística','arch':'Batch','thr':.15,'capacity':350,'budget':12_000_000,
       'contact_cost':25_000,'effect':.2,'months':6,'margin':.45,'arch_cost':3_000_000}
    base=evaluate_params(frame,p)
    stressed=stressed_params(p,SCENARIOS[0]);s=evaluate_params(frame,stressed)
    econ=base['economics'];met=base['metrics']
    experiments=[]
    for i in range(3):
       experiments.append(dict(modelo='Regresión logística',umbral=.15+i*.1,contactos=econ['contacts']-10*i,
        precision=met['precision'],recall=met['recall'],neto_proyectado=econ['net_projected']-i*1000,roi_escenario=econ['roi_pct']))
    inf={'team':'P00 Prueba','date':'2026-11-04','quality':dataset_quality(experiment()['df']),
         'diagnosis':EXAMPLES['diagnosis']*4,'data_risks':['Valores faltantes'],'architecture':'Batch',
         'latency':'Campaña mensual','arch_reason':EXAMPLES['arch_reason']*4,
         'events':[dict(customer_id='CLI-0001',event_type='Reclamación',mode='Kafka real',risk_before=.04,risk_after=.08,offset=7)],
         'comparison':{m:metrics(frame.churn_next_90d,predict_scores(frame,m),.15) for m in ['Reglas de negocio','Regresión logística','Random Forest']},
         'model':'Regresión logística','threshold':.15,'policy':'350 contactos',
         'selected_metrics':met,'economics':econ,'experiments':experiments,
         'assumptions':'Efectividad 20%, 6 meses, margen 45%',
         'stress':{'scenario':SCENARIOS[0],'base_budget':p['budget'],'new_budget':stressed['budget'],
                   'base_contacts':econ['contacts'],'new_contacts':s['economics']['contacts'],
                   'base_contribution':econ['projected_contribution'],'new_contribution':s['economics']['projected_contribution'],
                   'base_net':econ['net_projected'],'new_net':s['economics']['net_projected']},
         'decision':'Solicitar más evidencia','reason':EXAMPLES['decision_reason']*3,
         'pilot':EXAMPLES['pilot']*3,'risks':EXAMPLES['risks']*3,'blueprint':EXAMPLES['blueprint']*3}
    data=generate_pdf(inf)
    assert data[:4]==b'%PDF' and len(data)>8000
    out=tmp_path/'informe_prueba.pdf';out.write_bytes(data)
    with fitz.open(out) as pdf:
        assert len(pdf)>=3
        contents=' '.join(page.get_text() for page in pdf)
        for term in ['Escenario', 'Comparación de estrategias', '90 días','Reclamación', 'Regresión logística','Solicitar más evidencia','35 %']:
            assert term in contents,term
        assert len(contents)>5000
