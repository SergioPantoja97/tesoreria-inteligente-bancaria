import numpy as np
import pandas as pd
import pytest
from lab.engine import (experiment,generate_data,split_temporal,predict_scores,metrics,
                        select_interventions,business_case,event_update,dataset_quality)
from lab.report import generate_pdf
from lab.streaming import local_replay


def test_reproducible_and_temporal():
    a=generate_data(500);b=generate_data(500)
    pd.testing.assert_frame_equal(a,b)
    train,valid,test=split_temporal(a)
    assert len(train)+len(valid)+len(test)==500
    assert train.snapshot_date.max()<=valid.snapshot_date.min()<=test.snapshot_date.min()
    assert not set(train.customer_id)&set(test.customer_id)


def test_data_quality_and_models():
    e=experiment()
    assert 0.09<dataset_quality(e['df'])['tasa_churn_90d']<0.15
    for name in ['Reglas de negocio','Regresión logística','Random Forest']:
        s=predict_scores(e['test'],name)
        assert len(s)==len(e['test'])
        assert np.isfinite(s).all() and ((s>=0)&(s<=1)).all()
        met=metrics(e['test'].churn_next_90d,s,.15)
        assert 0<=met['f1']<=1 and 0<=met['auc']<=1
        assert sum(met[k] for k in ('TP','TN','FP','FN'))==len(e['test'])


def test_budget_capacity_threshold():
    scores=[.1,.3,.6,.8,.9];fees=[100]*5
    selected=select_interventions(scores,fees,.5,capacity=2,budget=100,contact_cost=50)
    assert selected.tolist()==[False,False,False,True,True]
    assert select_interventions(scores,fees,.5,10,0,50).sum()==0
    assert select_interventions(scores,fees,.95,10,1000,50).sum()==0
    with pytest.raises(ValueError):select_interventions(scores,fees,.5,2,50,-1)


def test_economics_exact_and_no_causal_claims():
    result=business_case([.8,.2],[100,200],[True,False],contact_cost=10,
           success_assumption=.5,contribution_months=6,margin_fraction=.5,architecture_cost=5)
    assert result['contacts']==1
    assert result['expected_prevented_churn']==pytest.approx(.4)
    assert result['projected_contribution']==pytest.approx(120)
    assert result['total_cost']==pytest.approx(15)
    assert result['net_projected']==pytest.approx(105)
    assert result['roi_pct']==pytest.approx(700)
    assert business_case([.5],[100],[False],architecture_cost=0)['roi_pct'] is None
    with pytest.raises(ValueError):business_case([.3],[100],[True],success_assumption=1.5)


def test_events_actually_change_model_features_and_predictions():
    e=experiment();row=e['test'].iloc[10];updated=event_update(row,'Reclamación')
    assert updated['complaints_90d']==row['complaints_90d']+2
    assert updated['churn_next_90d']==row['churn_next_90d']
    before=predict_scores(pd.DataFrame([row]),'Regresión logística')[0]
    after=predict_scores(pd.DataFrame([updated]),'Regresión logística')[0]
    assert after>before
    receipt=local_replay('CLI-000001','Reclamación','test')
    assert 'CONTINGENCIA' in receipt['mode'] and receipt['offset'] is None
    with pytest.raises(ValueError):event_update(row,'evento inventado')


def test_pdf_bytes_unicode_and_long_text():
    e=experiment();scores=predict_scores(e['test'])
    sel=select_interventions(scores,e['test'].monthly_fee,.15,300,10_000_000,25_000)
    economic=business_case(scores,e['test'].monthly_fee,sel)
    m=metrics(e['test'].churn_next_90d,scores,.15)
    info={'team':'P08: González / Muñoz','date':'2026-11-06','quality':dataset_quality(e['df']),
        'diagnosis':'Diagnóstico de calidad, negocio e integración. '*80,
        'architecture':'Híbrida','arch_reason':'Conviene comparar tiempos y costos. '*60,
        'event_summary':'1 evento confirmado por Kafka real','comparison':{'Regresión logística':m,'Random Forest':m,'Reglas de negocio':m},
        'model':'Regresión logística','threshold':.15,'policy':'Hasta 300 contactos',
        'selected_metrics':m,'economics':economic,'assumptions':'Escenarios ilustrativos, no causalidad.',
        'decision':'Aprobar piloto controlado','reason':'Evidencia preliminar. '*85,
        'pilot':'Asignación aleatoria, medición 90 días, margen incremental. '*55,
        'risks':'Privacidad, sesgo, drift. '*65,'blueprint':'Integración CRM/ERP. '*80,'experiment_count':3}
    blob=generate_pdf(info)
    assert blob[:4]==b'%PDF' and len(blob)>3000
