"""Generate a realistic teacher-only reference PDF with real reproducible ML results.
No Kafka broker is contacted: the example event is explicitly local contingency.
"""
from pathlib import Path
from datetime import date
from lab.engine import experiment,predict_scores,metrics,dataset_quality
from lab.pedagogy import EXAMPLES,SCENARIOS,stressed_params,evaluate_params
from lab.report import generate_pdf

def build():
    data=experiment();frame=data['test']
    base=dict(name='Regresión logística',arch='Batch',thr=.15,capacity=350,budget=12_000_000,
           contact_cost=25_000,effect=.20,months=6,margin=.45,arch_cost=3_000_000)
    configs=[base,{**base,'name':'Random Forest','thr':.30},{**base,'name':'Random Forest','thr':.50}]
    results=[evaluate_params(frame,p) for p in configs]
    ex=[]
    for p,r in zip(configs,results):
        m=r['metrics'];v=r['economics']
        ex.append(dict(modelo=p['name'],arquitectura=p['arch'],umbral=p['thr'],contactos=v['contacts'],
             precision=m['precision'],recall=m['recall'],neto_proyectado=v['net_projected'],roi_escenario=v['roi_pct']))
    p=base;res=results[0];econ=res['economics']
    stp=stressed_params(p,SCENARIOS[0]);new=evaluate_params(frame,stp)['economics']
    info={'team':'P00 · Ejemplo docente (ficticio)','date':'2026-11-04','quality':dataset_quality(data['df']),
      'diagnosis':EXAMPLES['diagnosis'],'data_risks':['Valores faltantes','Posible desbalance de clases'],
      'architecture':'Batch','latency':'Campaña mensual','arch_reason':EXAMPLES['arch_reason'],
      'events':[dict(customer_id='CLI-005049',event_type='Reclamación',
           mode='CONTINGENCIA: simulación local; no utilizó Kafka',risk_before=.038,risk_after=.069,offset=None)],
      'comparison':{mdl:metrics(frame.churn_next_90d,predict_scores(frame,mdl),p['thr'])
                    for mdl in ['Reglas de negocio','Regresión logística','Random Forest']},
      'model':p['name'],'threshold':p['thr'],'policy':'Hasta 350 contactos; campaña COP $12.000.000; costo contacto COP $25.000',
      'selected_metrics':res['metrics'],'economics':econ,'experiments':ex,
      'assumptions':'Efectividad hipotética 20%; margen de contribución 45%; margen preservado 6 meses.',
      'stress':dict(scenario=SCENARIOS[0],base_budget=p['budget'],new_budget=stp['budget'],
           base_contacts=econ['contacts'],new_contacts=new['contacts'],
           base_contribution=econ['projected_contribution'],new_contribution=new['projected_contribution'],
           base_net=econ['net_projected'],new_net=new['net_projected']),
      'decision':'Solicitar más evidencia','reason':EXAMPLES['decision_reason'],
      'pilot':EXAMPLES['pilot'],'risks':EXAMPLES['risks'],
      'blueprint':'Ejemplo ficticio de pronóstico de demanda: fuentes de medidores y ERP; ingesta batch para pronósticos diarios; alertas de desviación solo si aportan valor; publicación del pronóstico al sistema de planificación; KPI de error de demanda, costo y roturas de inventario.'}
    return generate_pdf(info)

if __name__=='__main__':
    path=Path(__file__).resolve().parents[1]/'assets'/'EJEMPLO_INFORME_DOCENTE.pdf'
    path.write_bytes(build());print(f'{path} ({path.stat().st_size} bytes)')
