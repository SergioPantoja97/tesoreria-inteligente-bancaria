"""Interactive graduate lab UI: three challenges + one consolidated report."""
import os,sys,uuid
from difflib import SequenceMatcher
import unicodedata
from datetime import date
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lab.engine import (experiment,predict_scores,metrics,select_interventions,
                        business_case,event_update,dataset_quality,THRESHOLD_DEFAULT)
from lab.report import generate_pdf,fmt_money
from lab.streaming import exchange_event,local_replay
from lab.pedagogy import EXAMPLES,GUIDE,SCENARIOS,CASE,DECISION_PROMPTS,stressed_params,evaluate_params

st.set_page_config(page_title='Business ML Decision Lab — Executive Edition | UAO',page_icon='📊',layout='wide',initial_sidebar_state='expanded')
st.markdown("""<style>
:root{--navy:#0c2946;--blue:#175b82;--soft:#eaf2f8;--red:#d61f38;--ink:#183348}
html,body,[data-testid="stAppViewContainer"]{font-family:Inter,'Segoe UI',sans-serif}
[data-testid="stAppViewContainer"]{background:#f8fafc}
.block-container{max-width:1440px;padding-top:1.4rem;padding-bottom:4rem}
[data-testid="stSidebar"]{background:#f0f4f8;border-right:1px solid #d8e3ea}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{font-weight:650}
h1,h2,h3{color:#0c2946;letter-spacing:-.02em}h3{padding-top:.55rem}
[data-testid="stMetric"]{border:1px solid #dbe5ed;background:white;padding:18px 18px 15px;border-radius:14px;box-shadow:0 2px 8px #0c294609}
[data-testid="stMetricLabel"]{font-size:.86rem;color:#607488}
[data-testid="stMetricValue"]{color:#132f4a}
[data-testid="stExpander"]{border:1px solid #dce6ee;border-radius:12px;background:#fff}
[data-testid="stButton"] button[kind="primary"], [data-testid="stDownloadButton"] button[kind="primary"]{background:#c91532;border:1px solid #c91532;border-radius:9px;font-weight:700}
[data-testid="stButton"] button{border-radius:9px}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden}
.hero2{background:linear-gradient(114deg,#0b2540 0%,#124667 58%,#146482 100%);color:white;border-radius:18px;padding:32px 36px;box-shadow:0 10px 32px #0928471a;margin:0 0 24px}
.hero2 .eyebrow{color:#b9dae9;letter-spacing:.12em;font-size:.73rem;font-weight:750;text-transform:uppercase}
.hero2 h1{color:white;font-size:2.03rem;margin:12px 0 8px;font-weight:800}
.hero2 p{color:#e2edf4;font-size:1.02rem;max-width:850px;line-height:1.65;margin:0}
.brand{font-weight:900;color:#d21f36;font-size:35px;letter-spacing:-3px}
.note{background:#edf5fa;border:1px solid #d4e6f0;border-left:4px solid #196a90;padding:16px 18px;border-radius:10px;color:#173b54;line-height:1.6;margin:12px 0}
.mission-quote{background:white;border-left:5px solid #c91532;border-radius:10px;padding:22px 25px;color:#15354e;box-shadow:0 3px 15px #052a4c0b;font-size:1.09rem;line-height:1.7}
.case-card{background:#fff;border:1px solid #dae6ef;border-radius:15px;padding:19px 20px;min-height:150px;box-shadow:0 3px 14px #092c4510}
.case-card .tiny{color:#2b7395;text-transform:uppercase;font-weight:750;letter-spacing:.07em;font-size:.75rem}
.case-card .body{color:#304c62;font-size:.94rem;line-height:1.58;margin-top:9px}
.section-eyebrow{color:#276c90;font-weight:750;text-transform:uppercase;letter-spacing:.09em;font-size:.79rem}
.status-row{padding:11px 14px;background:#edf5fa;border-radius:9px;margin:5px 0;color:#21465d}
.footerline{font-size:.8rem;color:#668094;border-top:1px solid #e0e9ef;padding-top:12px;margin-top:28px}
</style>""",unsafe_allow_html=True)

@st.cache_resource(show_spinner='Preparando datos y modelos reproducibles…')
def load():return experiment()
exp=load();test=exp['test']
if 'id' not in st.session_state:st.session_state.id=str(uuid.uuid4())
if 'experiments' not in st.session_state:st.session_state.experiments=[]
if 'events' not in st.session_state:st.session_state.events=[]
if 'experiment_labels' not in st.session_state:st.session_state.experiment_labels={}
if 'overrides' not in st.session_state:st.session_state.overrides={}
if 'reveal_crisis' not in st.session_state:st.session_state.reveal_crisis=False
if 'team' not in st.session_state:st.session_state.team=''
if 'stress_selection' not in st.session_state:st.session_state.stress_selection=None
if 'comittee_choice' not in st.session_state:st.session_state.comittee_choice=0
models=['Reglas de negocio','Regresión logística','Random Forest']
if 'answers' not in st.session_state:st.session_state.answers={}
def restore_answer(key,default):
    if key not in st.session_state:st.session_state[key]=st.session_state.answers.get(key,default)
def store_answer(key):
    st.session_state.answers[key]=st.session_state[key]


def latest_test():
    out=test.copy()
    for cid,values in st.session_state.overrides.items():
        mask=out.customer_id==cid
        for col,val in values.items():
            if col in out.columns:out.loc[mask,col]=val
    return out

def model_eval(name,thr,frame=None):
    frame=test if frame is None else frame
    score=predict_scores(frame,name)
    return metrics(frame.churn_next_90d.to_numpy(),score,thr),score

def fpc(x):return f'{x:.1%}'

def instructions(section):
    with st.expander('📘 Guía paso a paso: qué hacer, por qué y qué se espera',expanded=True):
        for i,(title,body) in enumerate(GUIDE[section],1):
            st.markdown(f'**{i}. {title}** — {body}')
        st.caption('Las instrucciones son orientadoras. La decisión y sus argumentos deben ser del equipo.')

def example(key,label='Ver ejemplo prediligenciado (solo orientación)'):
    with st.expander(label,expanded=False):
        st.info('**EJEMPLO DOCENTE — NO ES UNA RESPUESTA AUTOMÁTICA.** Adáptelo a la evidencia y a su proyecto.')
        st.write(EXAMPLES[key])

def card(title, body, eyebrow='ENFOQUE DE DECISIÓN'):
    st.markdown(f'<div class="case-card"><div class="tiny">{eyebrow}</div><strong>{title}</strong><div class="body">{body}</div></div>',unsafe_allow_html=True)

def insight(name,m,econ,thr):
    if econ['contacts']==0:
        return ('No hay clientes priorizados. El umbral de '+f'{thr:.2f}'+ ' y las restricciones excluyen todas las intervenciones; el costo fijo permanece. Pruebe una alternativa y justifique el nivel de cobertura.')
    parts=[f"Se priorizan {econ['contacts']} contactos. Precision {m['precision']:.1%} y recall {m['recall']:.1%} se calculan sobre TODO el test, no sobre la campaña efectiva."]
    if econ['net_projected']<0:parts.append('El balance proyectado es negativo: no justifique la inversión solo por la capacidad predictiva.')
    else:parts.append('El balance proyectado es positivo BAJO SUPUESTOS: falta validar el efecto causal y la viabilidad operativa.')
    if m['precision']<.3:parts.append('Precision baja: evalúe costos de contactar clientes sin abandono observable.')
    return ' '.join(parts)

def normalize_text(value):
    return ''.join(ch for ch in unicodedata.normalize('NFKD',str(value or '').lower()) if not unicodedata.combining(ch))

def content_warnings(answers):
    """Advertencias formativas: no califican automáticamente argumentaciones humanas."""
    warnings=[]
    for key in ('diagnosis','arch_reason','decision_reason','pilot','risks','blueprint'):
        value=str(answers.get(key,'') or '').strip()
        if not value:continue
        if key in EXAMPLES and SequenceMatcher(None,normalize_text(value),normalize_text(EXAMPLES[key])).ratio()>.83:
            warnings.append(f'El campo «{key}» se parece mucho al ejemplo docente: debe adaptarse a la evidencia y al proyecto.')
    if answers.get('diagnosis') and answers.get('arch_reason') and SequenceMatcher(None,normalize_text(answers['diagnosis']),normalize_text(answers['arch_reason'])).ratio()>.80:
        warnings.append('Diagnóstico y justificación arquitectónica son prácticamente el mismo texto. Fundamente por separado las dos decisiones.')
    dec=normalize_text(answers.get('decision',''))
    reason=normalize_text(answers.get('decision_reason',''))
    markers={'aprobar piloto controlado':('solicitar mas evidencia','no continuar'),
             'solicitar mas evidencia':('recomendamos aprobar piloto','aprobar despliegue'),
             'no continuar por ahora':('recomendamos aprobar','solicitar mas evidencia')}
    if dec and reason and any(marker in reason for marker in markers.get(dec,())):
        warnings.append('La recomendación elegida no coincide claramente con los argumentos. Explique la diferencia o ajuste la selección.')
    blueprint=normalize_text(answers.get('blueprint',''))
    if 'ejemplo para adaptar' in blueprint or 'debe reemplazar estas fuentes' in blueprint:
        warnings.append('La transferencia al blueprint contiene instrucciones del ejemplo docente y debe personalizarse.')
    return warnings

def interpretation_of_stress(before,after):
    delta=after['net_projected']-before['net_projected']
    dc=after['contacts']-before['contacts']
    if abs(delta)<.5:
        return ('El balance neto NO cambia con esta perturbación: la capacidad de contacto o el gasto no estaban limitados por el presupuesto. '
                'No se puede afirmar que el recorte haya reducido la pérdida.')
    direction='mejora' if delta>0 else 'empeora'
    return (f'El balance proyectado {direction} en {fmt_money(abs(delta))} y los contactos cambian en {dc:+d}. '
            'Una mejora de saldo no demuestra mayor cobertura ni beneficio causal. Compare los resultados con las restricciones del caso.')

def completion():
    A=st.session_state.answers
    return {'Equipo identificado':bool(st.session_state.team.strip()),
      'Diagnóstico argumentado':bool(A.get('diagnosis','').strip()),
      'Arquitectura justificada':bool(A.get('arch_reason','').strip()),
      'Tres experimentos distintos guardados':len({(e['modelo'],e['umbral'],e['contactos'],e['neto_proyectado']) for e in st.session_state.experiments})>=3,
      'Al menos un evento registrado':len(st.session_state.events)>0,
      'Escenario de estrés calculado':st.session_state.stress_selection is not None,
      'Decisión explícita':bool(A.get('decision','').strip()),
      'Argumentos del comité':bool(A.get('decision_reason','').strip()),
      'Diseño de piloto':bool(A.get('pilot','').strip()),
      'Riesgos identificados':bool(A.get('risks','').strip()),
      'Blueprint contextualizado':bool(A.get('blueprint','').strip())}


def save_current(name,arch,thr,capacity,budget,contact_cost,effect,months,margin,arch_cost,crisis):
    frame=latest_test();m,s=model_eval(name,thr,frame)
    chosen=select_interventions(s,frame.monthly_fee,thr,capacity,budget,contact_cost)
    econ=business_case(s,frame.monthly_fee,chosen,contact_cost,effect,months,margin,arch_cost)
    out={'modelo':name,'arquitectura':arch,'umbral':round(thr,3),'contactos':econ['contacts'],
         'precision':round(m['precision'],3),'recall':round(m['recall'],3),
         'beneficio_proyectado':round(econ['projected_contribution']),
         'neto_proyectado':round(econ['net_projected']),
         'roi_escenario':round(econ['roi_pct'],1) if econ['roi_pct'] is not None else None,
         'escenario':crisis,'selected_metrics':m.copy(),'economics':econ.copy(),
         'comparison':{mdl:model_eval(mdl,thr)[0] for mdl in models},'events_count':len(st.session_state.events),
         'params':dict(name=name,arch=arch,thr=thr,capacity=capacity,budget=budget,
               contact_cost=contact_cost,effect=effect,months=months,margin=margin,arch_cost=arch_cost)}
    st.session_state.experiments.append(out)
    return m,s,chosen,econ

st.sidebar.markdown('<span class="brand">uao</span>',unsafe_allow_html=True)
st.sidebar.markdown('### Laboratorio de decisiones de aprendizaje automático empresarial')
st.sidebar.caption('EXECUTIVE EDITION · Simulación de comité')
st.sidebar.caption('Big Data y Transformación Digital del Negocio · Módulo 4')
st.session_state.team=st.sidebar.text_input('Equipo / integrantes',value=st.session_state.team,
    placeholder='Ej.: P08 · Equipo de analítica')
page=st.sidebar.radio('Navegación',['Inicio y misión','Reto 1 · Arquitectura','Reto 2 · Experimentación','Reto 3 · Comité','Informe ejecutivo'],index=0)
st.sidebar.divider()
st.sidebar.info('**Caso educativo:** abonados de telecomunicaciones. Datos sintéticos; ninguna predicción ni cifra de ROI representa resultados reales.')
st.sidebar.caption('105 minutos: 25 diagnóstico · 45 experimentación · 25 comité · 10 informe. Sustentación al cierre.')
st.sidebar.caption('Si Chrome ofrece traducir esta página, seleccione «Mostrar original» y desactive la traducción automática de localhost. La traducción dinámica puede alterar los controles de Streamlit.')
steps=completion()
st.sidebar.progress(sum(steps.values())/len(steps),text=f'Avance: {sum(steps.values())}/{len(steps)} evidencias')

st.markdown('<div class="hero2"><div class="eyebrow">UAO · Maestría en IA y Ciencia de Datos · Desafío ejecutivo</div><h1>Laboratorio de decisiones de aprendizaje automático empresarial</h1><p>De los datos y los eventos a una inversión empresarial defendible. Ustedes son el comité asesor: cada decisión modifica el riesgo, el costo y la viabilidad del negocio.</p></div>',unsafe_allow_html=True)

if page=='Inicio y misión':
    st.markdown('<span class="section-eyebrow">Briefing confidencial · Caso empresarial ficticio</span>',unsafe_allow_html=True)
    st.header('NexoTel: el desafío que llegó al Comité Ejecutivo')
    st.markdown('<div class="mission-quote"><b>“La empresa no necesita otro algoritmo brillante. Necesita saber a quién intervenir, cuándo hacerlo y cómo probar que cada peso invertido genera valor.”</b><br/><small>Mandato del comité directivo · Caso simulado</small></div>',unsafe_allow_html=True)
    st.write('')
    st.markdown('### El contexto: ¿por qué estamos aquí?')
    st.write(CASE['situation'])
    st.write('**Organización:** '+CASE['company']+'  ·  **Su papel:** '+CASE['role']+'.')
    st.write('**Mandato formal:** '+CASE['mandate'])
    q=dataset_quality(exp['df'])
    c=st.columns(4)
    for col,(label,v) in zip(c,[('Observaciones históricas',f"{q['registros']:,}".replace(',','.')),('Abandono a 90 días',fpc(q['tasa_churn_90d'])),('Valores faltantes',q['nulos']),('Presupuesto inicial','COP $12.000.000')]):col.metric(label,v)
    st.caption('Todos los registros, tasas y presupuestos son sintéticos o hipotéticos; el horizonte de la etiqueta es 90 días, NO anual.')
    st.markdown('### La tensión de negocio que deberán resolver')
    a,b,c=st.columns(3)
    with a:card('Finanzas exige evidencia','¿Por qué pagar por una campaña y una plataforma si el margen esperado no supera los costos?','DIRECTOR FINANCIERO')
    with b:card('Tecnología propone eventos','¿Kafka acelera decisiones valiosas o introduce complejidad sin retorno comprobado?','DIRECTOR DE TECNOLOGÍA')
    with c:card('Experiencia exige oportunidad','¿A qué clientes debemos priorizar y quién responde cuando cambia su riesgo?','DIRECTORA DE CLIENTES')
    st.markdown('### Su mandato: tres decisiones, una recomendación')
    st.markdown('<div class="note"><b>El desafío no consiste en obtener el accuracy más alto.</b> Deben proponer una arquitectura viable, escoger una política de intervención bajo capacidad y presupuesto, justificar su impacto con supuestos auditables y diseñar un piloto capaz de estimar su efecto real.</div>',unsafe_allow_html=True)
    for n,title,body in [('01','Diagnosticar','¿Están los datos, procesos y responsabilidades preparados? ¿Batch, eventos o ambos?'),('02','Experimentar','Compare modelos, cambie umbrales, publique eventos en Kafka y observe consecuencias operativas y económicas.'),('03','Defender ante el comité','Enfrente una perturbación del negocio y emita una recomendación go / revisar / no continuar.')]:
        st.markdown(f'<div class="status-row"><b>{n} · {title}</b> — {body}</div>',unsafe_allow_html=True)
    st.markdown('### Condiciones para que el comité considere su propuesta')
    st.write('**Evidencia mínima:** diagnóstico de fuentes y riesgos; tres experimentos distintos; al menos un evento con trazabilidad; decisión económica bajo estrés; protocolo de piloto con grupo de control; transferencia al blueprint propio; un PDF ejecutivo.')
    st.markdown('<div class="note"><b>Advertencia metodológica:</b> predecir abandono no demuestra que una oferta lo evite. Un resultado económico simulado NO es un beneficio obtenido. La campaña debe validarse con diseño experimental adecuado.</div>',unsafe_allow_html=True)
    st.markdown('#### Trayecto de arquitectura')
    st.code('CRM · Facturación · Servicio → Batch / Kafka → Calidad y variables → Scoring ML → Priorización → CRM → KPI / piloto',language=None)
    instructions('intro')
    with st.expander('Rúbrica, reglas del comité y qué se considera evidencia sólida'):
        st.write('Arquitectura y datos 25 % · experimentación ML 25 % · decisión económica 25 % · gobernanza y piloto 20 % · trazabilidad 5 %. Ningún algoritmo ni arquitectura obtiene puntos por sofisticación: la evidencia y la claridad de los supuestos determinan la calidad de la decisión.')

elif page=='Reto 1 · Arquitectura':
    st.subheader('Reto 1 · Diagnóstico de datos y arquitectura')
    st.caption('Tiempo sugerido: 25 minutos · Decidir qué necesita la organización, no qué tecnología luce mejor.')
    instructions('r1')
    st.markdown('<div class="note"><b>Encargo del director de datos:</b> antes de solicitar recursos para IA, demuestren que las fuentes son utilizables y que la latencia propuesta responde a una necesidad real. Entregable: diagnóstico de riesgos y arquitectura defendible.</div>',unsafe_allow_html=True)
    quality=dataset_quality(exp['df'])
    a,b,c=st.columns(3)
    a.metric('Observaciones',f"{quality['registros']:,}")
    b.metric('Campos numéricos/categóricos',f"7 / 3")
    c.metric('Ausencias en variables',quality['nulos'])
    with st.expander('Inspeccionar el diccionario y una muestra de datos',expanded=True):
        st.dataframe(exp['df'].head(15),width='stretch',hide_index=True)
        st.caption('Etiqueta: churn_next_90d = abandono en próximos 90 días. Cada fila es una observación sintética; fechas de snapshots, no una serie de sucesos reales. Se utiliza separación temporal 70/15/15.')
        st.write('**Atención:** hay valores faltantes introducidos deliberadamente; el pipeline los imputa usando solo el entrenamiento.')
    for key,default in [('arch_select','Batch'),('latency','Campaña mensual'),('data_risks',['Valores faltantes','Posible desbalance de clases']),('diagnosis',''),('arch_reason','')]:
        restore_answer(key,default)
        st.session_state.answers.setdefault(key,st.session_state[key])
    x,y=st.columns(2)
    with x:
        st.markdown('#### Decisión arquitectónica')
        arch=st.radio('Seleccionen la arquitectura',['Batch','Streaming','Híbrida'],key='arch_select',horizontal=True,on_change=store_answer,args=('arch_select',))
        descriptions={'Batch':'Menor complejidad; actualizaciones programadas, con latencia definida por la frecuencia de procesamiento.',
         'Streaming':'Eventos en Kafka; requiere operación, monitoreo y controles de consistencia del estado.',
         'Híbrida':'Históricos batch y cambios de estado por eventos; mayor flexibilidad con costo y complejidad adicionales.'}
        st.info(descriptions[arch])
        with st.expander('Comparación para justificar el diseño (no es una respuesta automática)'):
            st.table(pd.DataFrame([{'Opción':'Batch','Respuesta':'Programada','Costo/operación':'Menor complejidad inicial','Requiere demostrar':'Que la actualización periódica basta'}, {'Opción':'Streaming','Respuesta':'Por evento','Costo/operación':'Mayor exigencia de monitoreo','Requiere demostrar':'Valor por reducción de latencia'}, {'Opción':'Híbrida','Respuesta':'Periódica + eventos','Costo/operación':'Mayor coordinación entre rutas','Requiere demostrar':'Necesidad diferenciada de ambas rutas'}]))
        st.selectbox('Horizonte de respuesta requerido',['Campaña mensual','Diario','Minutos ante incidencias'],key='latency',on_change=store_answer,args=('latency',))
    with y:
        st.markdown('#### Datos y viabilidad')
        st.multiselect('Riesgos de datos identificados',['Valores faltantes','Posible desbalance de clases','Datos históricos desactualizados','Privacidad / consentimiento','Fuga de información','Diferencias entre fuentes'],default=['Valores faltantes','Posible desbalance de clases'],key='data_risks',on_change=store_answer,args=('data_risks',))
        st.text_area('Diagnóstico: ¿qué habría que comprobar en una empresa real?',key='diagnosis',height=150,on_change=store_answer,args=('diagnosis',),
          placeholder='Calidad, disponibilidad temporal, permisos, responsables, costos...')
    example('diagnosis')
    st.text_area('Justificación de arquitectura: latencia, costo y complejidad',key='arch_reason',height=125,on_change=store_answer,args=('arch_reason',))
    example('arch_reason')
    if st.session_state.answers.get('diagnosis','').strip() and st.session_state.answers.get('arch_reason','').strip():
        st.success('Reto 1 diligenciado: existen respuestas en ambos campos. La calidad académica requiere revisión.')
        for issue in content_warnings(st.session_state.answers):
            if 'diagnóstico' in issue.lower() or 'arquitect' in issue.lower():st.warning(issue)
    else:
        st.warning('Reto 1 incompleto: escriba el diagnóstico y la justificación de arquitectura antes de avanzar.')

elif page=='Reto 2 · Experimentación':
    st.subheader('Reto 2 · Modelos, eventos y políticas de intervención')
    st.caption('Tiempo sugerido: 45 minutos · Todos los resultados técnicos se calculan con modelos entrenados y un conjunto de prueba reservado.')
    instructions('r2')
    st.markdown('<div class="note"><b>Encargo de Finanzas:</b> el presupuesto es limitado. No basta con predecir abandono: comparen la selección real de clientes, los costos y el margen hipotético. Registren experimentos independientes antes de defender uno.</div>',unsafe_allow_html=True)
    p,q=st.columns([1,1])
    with p:
        name=st.selectbox('Modelo predictivo',models,key='model_selected',index=1)
        threshold=st.slider('Umbral mínimo de riesgo (probabilidad)',.02,.50,THRESHOLD_DEFAULT,.01,key='threshold')
        capacity=st.slider('Capacidad máxima de contactos',25,1500,350,25,key='capacity')
        budget=st.number_input('Presupuesto de campaña (COP)',min_value=0,max_value=500_000_000,value=12_000_000,step=1_000_000,key='budget')
        contact_cost=st.number_input('Costo por contacto (COP)',min_value=1_000,max_value=200_000,value=25_000,step=1000,key='contact_cost')
    with q:
        st.markdown('##### Hipótesis económicas (no validadas)')
        effect=st.slider('Fracción de abandonos potenciales que la intervención evitaría',.0,.60,.20,.05,key='effect')
        months=st.slider('Meses de margen preservado',1,12,6,key='months')
        margin=st.slider('Margen de contribución estimado',.10,.90,.45,.05,key='margin')
        architecture_cost=st.number_input('Costo incremental de arquitectura/piloto (COP)',min_value=0,max_value=150_000_000,value=3_000_000,step=500_000,key='architecture_cost')
        st.caption('El modelo estima riesgo, NO el efecto de las campañas. Estos supuestos permiten sensibilidad económica, no inferencia causal.')
    frame=latest_test();m,score=model_eval(name,threshold,frame)
    selected=select_interventions(score,frame.monthly_fee,threshold,capacity,budget,contact_cost)
    econ=business_case(score,frame.monthly_fee,selected,contact_cost,effect,months,margin,architecture_cost)
    k1,k2,k3,k4=st.columns(4)
    k1.metric('Precision',fpc(m['precision']))
    k2.metric('Recall (sensibilidad)',fpc(m['recall']))
    k3.metric('Contactos',econ['contacts'])
    k4.metric('Balance neto proyectado',fmt_money(econ['net_projected']))
    roi_label = 'N/A' if econ['roi_pct'] is None else f"{econ['roi_pct']:.1f}%"
    st.caption(f"F1={m['f1']:.3f} · AUC={m['auc']:.3f} · FP={m['FP']} · FN={m['FN']} · ROI de escenario={roi_label}")
    st.markdown('<div class="note"><b>Lectura para el comité:</b> '+insight(name,m,econ,threshold)+'</div>',unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1:
        fig=px.imshow(np.array([[m['TN'],m['FP']],[m['FN'],m['TP']]]),text_auto=True,
          x=['Predice no abandono','Predice abandono'],y=['No abandono real','Abandono real'],
          labels=dict(color='Casos'),color_continuous_scale='Blues',title='Matriz de confusión | muestra de prueba')
        fig.update_layout(margin=dict(l=5,r=5,t=45,b=5),height=345)
        st.plotly_chart(fig,width='stretch')
    with c2:
        curves=[]
        for mdl in models:
            met,ss=model_eval(mdl,threshold)
            curves.append({'Modelo':mdl,'Precision':met['precision'],'Recall':met['recall'],'F1':met['f1'],'AUC':met['auc']})
        dfcur=pd.DataFrame(curves).melt('Modelo',var_name='Métrica',value_name='Valor')
        fig=px.bar(dfcur,x='Métrica',y='Valor',color='Modelo',barmode='group',range_y=[0,1],title='Comparación de modelos | mismo umbral')
        fig.update_layout(margin=dict(l=5,r=5,t=45,b=5),height=345)
        st.plotly_chart(fig,width='stretch')
    with st.expander('Ver detalle económico y sensibilidad',expanded=False):
        st.dataframe(pd.DataFrame([{'Indicador':'Abandonos evitados esperados (NO observados)','Valor':str(round(econ['expected_prevented_churn'],1))},
          {'Indicador':'Contribución proyectada','Valor':fmt_money(econ['projected_contribution'])},
          {'Indicador':'Costo de campaña','Valor':fmt_money(econ['campaign_cost'])},
          {'Indicador':'Costo arquitectura','Valor':fmt_money(econ['architecture_cost'])},
          {'Indicador':'Costo total','Valor':fmt_money(econ['total_cost'])},
          {'Indicador':'Balance neto proyectado','Valor':fmt_money(econ['net_projected'])}]).astype({'Valor':'string'}),hide_index=True,width='stretch')
        if econ['break_even_effectiveness'] is not None:
            st.write('Efectividad mínima para punto de equilibrio (manteniendo las demás hipótesis):',f"{econ['break_even_effectiveness']:.1%}")
        st.warning('El ROI mostrado es un ESCENARIO hipotético. Sin piloto controlado no puede afirmarse que sea retorno observado.')
        st.markdown('##### Sensibilidad: ¿qué efectividad tendría que demostrar la campaña?')
        sensitivity=[]
        for ef in np.linspace(0,.6,13):
            candidate=business_case(score,frame.monthly_fee,selected,contact_cost,float(ef),months,margin,architecture_cost)
            sensitivity.append({'Efectividad supuesta (%)':round(100*ef,1),'Balance neto (COP)':candidate['net_projected']})
        fig=px.line(pd.DataFrame(sensitivity),x='Efectividad supuesta (%)',y='Balance neto (COP)',markers=True,
            title='Balance del escenario vs. efectividad hipotética')
        fig.add_hline(y=0,line_dash='dash',line_color='#C91532',annotation_text='Punto de equilibrio')
        fig.update_layout(margin=dict(l=8,r=8,t=50,b=5),height=315)
        st.plotly_chart(fig,width='stretch')
        st.caption('Cada punto conserva los demás supuestos y recalcula el mismo motor económico. Es sensibilidad, no pronóstico de efectividad real.')
    st.caption('**Lectura correcta:** la matriz y las métricas de arriba cubren todos los clientes del test; «Contactos» refleja únicamente la política y el presupuesto. Un score predice abandono; NO demuestra que la oferta lo evite.')
    st.markdown('#### Streaming: un evento, un cambio de variables, una nueva predicción')
    a,b,c=st.columns([2,2,2])
    with a:
        cid=st.selectbox('Cliente de prueba',test.customer_id.head(80).tolist(),key='client_id')
    with b:
        event_type=st.selectbox('Evento',['Reclamación','Caída del servicio','Pago tardío','Recuperación del consumo'],key='event_type')
    with c:
        mode=st.radio('Ruta de eventos',['Kafka real','Contingencia local'],horizontal=True,key='event_mode')
    original_row=test[test.customer_id==cid].iloc[0]
    current_row=frame[frame.customer_id==cid].iloc[0]
    old=float(predict_scores(pd.DataFrame([current_row]),name)[0])
    preview_row=event_update(current_row,event_type)
    new=float(predict_scores(pd.DataFrame([preview_row]),name)[0])
    p1,p2,p3=st.columns(3)
    p1.metric('Riesgo actual',fpc(old))
    p2.metric('Riesgo con evento',fpc(new),delta=f'{(new-old)*100:+.2f} pp')
    p3.metric('Cambia priorización', 'Sí' if (old>=threshold)!=(new>=threshold) else 'No')
    st.caption('El riesgo con evento es una PREVISUALIZACIÓN. Solo se aplica al pulsar el botón y confirmar la ruta seleccionada. Repetir el evento sobre el mismo cliente vuelve a modificar sus variables.')
    if st.button('Publicar evento y confirmar actualización',type='primary'):
        try:
            if mode=='Kafka real':
                receipt=exchange_event(cid,event_type,st.session_state.id)
            else:
                receipt=local_replay(cid,event_type,st.session_state.id)
            st.session_state.overrides[cid]={f:preview_row[f] for f in preview_row.index if f in test.columns}
            receipt.update({'risk_before':old,'risk_after':new,'model':name,'threshold':threshold,'before_features':{'complaints_90d':current_row.get('complaints_90d'),'outage_hours_30d':current_row.get('outage_hours_30d'),'late_payments_90d':current_row.get('late_payments_90d')},'after_features':{'complaints_90d':preview_row.get('complaints_90d'),'outage_hours_30d':preview_row.get('outage_hours_30d'),'late_payments_90d':preview_row.get('late_payments_90d')}})
            st.session_state.events.append(receipt)
            st.success(f"Evento aplicado · Modo: {receipt['mode']} · Riesgo {old:.1%} → {new:.1%}")
        except Exception as e:
            st.error(f'Kafka no confirmó la operación: {e}. Verifique que el broker esté disponible o seleccione explícitamente Contingencia local.')
    if st.session_state.events:
        st.dataframe(pd.DataFrame(st.session_state.events)[['customer_id','event_type','mode','model','risk_before','risk_after','partition','offset']].tail(8),hide_index=True,width='stretch')
        with st.expander('Auditoría técnica del último evento: ¿qué pasó realmente?'):
            ev=st.session_state.events[-1]
            st.write('**Identificador único:**',ev.get('id','—'),' · **Ruta:**',ev.get('mode','—'))
            st.write('**Tópico:** bdtdn-ml-events · **Partición:**',ev.get('partition','—'),' · **Offset:**',ev.get('offset','—'))
            st.write('**Modelo en ese instante:**',ev.get('model','—'),' · **Umbral:**',ev.get('threshold','—'))
            st.write('**Variables antes:**',ev.get('before_features',{}))
            st.write('**Variables después:**',ev.get('after_features',{}))
            st.caption('Los riesgos de eventos consecutivos no son necesariamente continuos si se cambió el modelo, se aplicaron otros eventos o se recalcularon variables. Cada registro conserva el modelo y variables del instante.')
    if st.button('Guardar este experimento para el comité'):
        save_current(name,st.session_state.answers.get('arch_select',st.session_state.get('arch_select','No definida')),threshold,capacity,budget,
             contact_cost,effect,months,margin,architecture_cost,'Escenario base')
        st.success(f"Experimento guardado. Total: {len(st.session_state.experiments)}")
    if st.session_state.experiments:
        st.markdown('#### Comparación de estrategias guardadas')
        visible=[{k:v for k,v in rec.items() if k not in ('params','selected_metrics','economics','comparison')} for rec in st.session_state.experiments[-3:]]
        st.dataframe(pd.DataFrame(visible),width='stretch',hide_index=True, column_config={'contactos':st.column_config.NumberColumn('Contactos',format='%d'),'neto_proyectado':st.column_config.NumberColumn('Balance (COP)',format='%d'),'events_count':st.column_config.NumberColumn('Eventos',format='%d')})
        st.caption('Se muestran hasta tres estrategias recientes; el historial completo permanece disponible debajo y en el PDF.')
        with st.expander('Historial completo, comparación de alternativas y duplicados',expanded=True):
            cols=['modelo','arquitectura','umbral','contactos','precision','recall','neto_proyectado','roi_escenario','events_count']
            allrows=[]
            for j,rec in enumerate(st.session_state.experiments):
                row={'ID':f'E{j+1}','Descripción':st.session_state.experiment_labels.get(j,f'Experimento {j+1}')}
                row.update({key:rec.get(key) for key in cols});allrows.append(row)
            st.dataframe(pd.DataFrame(allrows),hide_index=True,width='stretch',column_config={'contactos':st.column_config.NumberColumn('Contactos',format='%d'),'neto_proyectado':st.column_config.NumberColumn('Balance (COP)',format='%d'),'events_count':st.column_config.NumberColumn('Eventos',format='%d')})
            if len(allrows)>1:
                choices=list(range(len(allrows)))
                left,right=st.columns(2)
                i=left.selectbox('Comparar estrategia A',choices,index=0,format_func=lambda x:f'E{x+1} · {st.session_state.experiment_labels.get(x,st.session_state.experiments[x]["modelo"])}',key='cmp_a')
                j=right.selectbox('Comparar estrategia B',choices,index=len(choices)-1,format_func=lambda x:f'E{x+1} · {st.session_state.experiment_labels.get(x,st.session_state.experiments[x]["modelo"])}',key='cmp_b')
                a,b=st.session_state.experiments[i],st.session_state.experiments[j]
                for label,key in [('Contactos','contactos'),('Precision','precision'),('Recall','recall'),('Balance neto (COP)','neto_proyectado')]:
                    va,vb=a.get(key,0),b.get(key,0)
                    if key=='contactos': st.write(f'**{label}:** E{i+1} = {int(va)} · E{j+1} = {int(vb)} · Diferencia B–A = {int(vb-va):+d} contactos')
                    elif key=='neto_proyectado': st.write(f'**{label}:** E{i+1} = {fmt_money(va)} · E{j+1} = {fmt_money(vb)} · Variación B–A = {fmt_money(vb-va)}')
                    else: st.write(f'**{label}:** E{i+1} = {va:.3f} · E{j+1} = {vb:.3f} · Diferencia B–A = {vb-va:+.3f}')
                signatures=[(x['modelo'],x['umbral'],x['contactos'],x.get('events_count',0),x['neto_proyectado']) for x in st.session_state.experiments]
                if len(signatures)!=len(set(signatures)):st.info('Se detectan estrategias con resultados repetidos: asigne una intención distinta a cada ensayo o conserve una única estrategia comparable.')
            last=len(st.session_state.experiments)-1
            st.text_input('Nombre ejecutivo del último experimento',value=st.session_state.experiment_labels.get(last,f'E{last+1} · Propuesta alternativa'),key=f'lab_{last}',on_change=lambda j=last:st.session_state.experiment_labels.update({j:st.session_state[f'lab_{j}']}))

elif page=='Reto 3 · Comité':
    st.subheader('Reto 3 · Comité de inversión y adopción')
    st.caption('Tiempo sugerido: 25 minutos · La recomendación debe resistir cambios de condiciones.')
    instructions('r3')
    st.markdown('<div class="note"><b>Convocatoria del Comité:</b> la dirección modificó una condición del negocio. Defenderán por qué la estrategia todavía conviene, debe revisarse o debe detenerse. La decisión debe contener evidencia numérica, incertidumbre y un piloto válido.</div>',unsafe_allow_html=True)
    if not st.session_state.experiments:
        st.warning('Guarde al menos un experimento en el Reto 2 para habilitar la evaluación del comité.')
    else:
        options=[f"E{i+1} · {e['modelo']} / {e['arquitectura']} / {e['escenario']}" for i,e in enumerate(st.session_state.experiments)]
        idx=st.selectbox('Estrategia que presentarán',list(range(len(options))),format_func=lambda x:options[x],index=len(options)-1,key='committee_experiment')
        base=st.session_state.experiments[idx]
        st.write('**Balance neto proyectado original:**',fmt_money(base['neto_proyectado']))
        if st.button('Revelar cambio de condiciones de negocio'):
            st.session_state.reveal_crisis=True
        if st.session_state.reveal_crisis:
            scenario=st.selectbox('Escenario de estrés',SCENARIOS,key='crisis_selector')
            p=stressed_params(base['params'],scenario)
            computed=evaluate_params(latest_test(),p)
            be=base['economics'];se=computed['economics']
            table_rows=[
              {'Indicador':'Presupuesto de campaña','Antes':fmt_money(base['params']['budget']),'Después':fmt_money(p['budget'])},
              {'Indicador':'Contactos priorizados','Antes':str(be['contacts']),'Después':str(se['contacts'])},
              {'Indicador':'Beneficio estimado','Antes':fmt_money(be['projected_contribution']),'Después':fmt_money(se['projected_contribution'])},
              {'Indicador':'Costo total','Antes':fmt_money(be['total_cost']),'Después':fmt_money(se['total_cost'])},
              {'Indicador':'Balance neto','Antes':fmt_money(be['net_projected']),'Después':fmt_money(se['net_projected'])},
            ]
            st.markdown('#### Impacto del escenario (recalculado con el modelo y la política)')
            st.dataframe(pd.DataFrame(table_rows).astype(str),hide_index=True,width='stretch')
            st.caption('Los cambios económicos son simulaciones bajo hipótesis. Un recorte puede no afectar una política con cero contactos.')
            st.info('Lectura del cambio: '+interpretation_of_stress(be,se))
            if st.button('Registrar este escenario para el informe',type='primary'):
                st.session_state.stress_selection={'scenario':scenario,'base_id':idx,
                  'base_budget':base['params']['budget'],'new_budget':p['budget'],
                  'base_contacts':be['contacts'],'new_contacts':se['contacts'],
                  'base_contribution':be['projected_contribution'],'new_contribution':se['projected_contribution'],
                  'base_net':be['net_projected'],'new_net':se['net_projected'],
                  'params':p,'economics':se,'metrics':computed['metrics']}
                st.success('Escenario registrado para el informe. Las cifras se conservan hasta que registre otro.')
        else:
            st.info('El comité comunicará una perturbación del negocio. Anticipen cómo defenderían o modificarían su estrategia.')
    for key,default in [('decision',''),('decision_reason',''),('pilot',''),('risks',''),('blueprint','')]:
        restore_answer(key,default)
        st.session_state.answers.setdefault(key,st.session_state[key])
    st.markdown('#### Decisión y argumentos')
    st.selectbox('Recomendación del equipo',['','Aprobar piloto controlado','Solicitar más evidencia','No continuar por ahora'],key='decision',format_func=lambda v:v or 'Seleccione una decisión (sin respuesta predeterminada)',on_change=store_answer,args=('decision',))
    st.caption('Estructura persuasiva sugerida: hallazgo medible → impacto de negocio → alternativa → recomendación condicionada → evidencia adicional.')
    st.text_area('Argumentos de la decisión (evidencia y compensaciones)',key='decision_reason',on_change=store_answer,args=('decision_reason',),height=115)
    example('decision_reason')
    st.text_area('Diseño del piloto: asignación aleatoria, grupo de control, KPI primario, horizonte y criterio de éxito',key='pilot',on_change=store_answer,args=('pilot',),height=120)
    example('pilot')
    st.text_area('Riesgos y controles: sesgo, privacidad, explicabilidad, drift, responsable de la intervención',key='risks',on_change=store_answer,args=('risks',),height=115)
    example('risks')
    st.text_area('Transferencia al blueprint del proyecto del equipo',key='blueprint',on_change=store_answer,args=('blueprint',),height=100)
    example('blueprint','Ver ejemplo prediligenciado: cómo adaptar al blueprint')
    for issue in content_warnings(st.session_state.answers):st.warning(issue)
    st.markdown('<div class="hint"><b>Rigor de maestría:</b> un piloto con control puede estimar el efecto incremental de la campaña; medir solo precisión predictiva o comparar churn antes/después no identifica causalidad.</div>',unsafe_allow_html=True)

else:
    st.subheader('Informe ejecutivo único')
    st.caption('Diez minutos sugeridos · Un único PDF con los tres retos, experimentos y evidencias.')
    st.markdown('<div class="note"><b>Antes de entregar al Comité Ejecutivo:</b> verifique que la estrategia elegida corresponde al estrés registrado, que los ejemplos se adaptaron al proyecto real del equipo, y que ninguna cifra económica se presenta como beneficio observado.</div>',unsafe_allow_html=True)
    states=completion()
    st.markdown('#### Comprobación de completitud')
    x,y=st.columns(2)
    for i,(field,ok) in enumerate(states.items()):
        (x if i%2==0 else y).write(('✅ ' if ok else '⚠️ ')+field)
    st.progress(sum(states.values())/len(states),text=f"{sum(states.values())} de {len(states)} criterios completados")
    st.caption('11/11 significa campos y pasos diligenciados; NO equivale a aprobación académica de su contenido. Se permite descargar un borrador.')
    issues=content_warnings(st.session_state.answers)
    for issue in issues:st.warning('Revisión antes de entregar: '+issue)
    if issues:st.error('Los criterios de completitud no significan aprobación. Revise las contradicciones o ejemplos identificados antes de presentar el PDF.')
    if not st.session_state.experiments:
        st.warning('Guarde al menos un experimento en Reto 2 para generar un informe con resultados de ML.')
    else:
        opts=list(range(len(st.session_state.experiments)))
        default_id=st.session_state.stress_selection['base_id'] if st.session_state.stress_selection else len(opts)-1
        idx=st.selectbox('Experimento FINAL que sustenta la recomendación',opts,index=min(default_id,len(opts)-1),
          format_func=lambda i:f"Experimento {i+1}: {st.session_state.experiments[i]['modelo']} / {st.session_state.experiments[i]['escenario']}")
        selected_record=st.session_state.experiments[idx]
        p=selected_record['params']; ma=selected_record['selected_metrics'];econ=selected_record['economics'];comps=selected_record['comparison']
        stress=st.session_state.stress_selection
        if stress and stress['base_id']!=idx:
            st.warning('El escenario de estrés registrado corresponde a otro experimento. Recalcule el estrés con esta estrategia para mantener consistencia.')
            stress=None
        quality=dataset_quality(exp['df'])
        A=st.session_state.answers
        info={'team':st.session_state.team or 'Equipo sin registrar','date':str(date.today()),'quality':quality,
          'diagnosis':A.get('diagnosis',''),'data_risks':A.get('data_risks',[]),'architecture':A.get('arch_select','No definida'),
          'latency':A.get('latency','No definido'),'arch_reason':A.get('arch_reason',''),
          'events':st.session_state.events.copy(),
          'comparison':{mdl:model_eval(mdl,p['thr'],latest_test())[0] for mdl in models},
          'model':p['name'],'threshold':p['thr'],
          'policy':f"Hasta {p['capacity']} contactos; presupuesto {fmt_money(p['budget'])}; costo contacto {fmt_money(p['contact_cost'])}",
          'selected_metrics':ma,'economics':econ,'experiments':[{**r,'label':st.session_state.experiment_labels.get(j,f'Experimento {j+1}')} for j,r in enumerate(st.session_state.experiments)],
          'assumptions':f"Efectividad supuesta={p['effect']:.0%}; margen preservado durante {p['months']} meses; margen de contribución={p['margin']:.0%}; horizonte de churn=90 días.",
          'stress':stress,
          'decision':A.get('decision',''),'reason':A.get('decision_reason',''),'pilot':A.get('pilot',''),
          'risks':A.get('risks',''),'blueprint':A.get('blueprint',''),'quality_warnings':issues,'stress_reading':interpretation_of_stress({'net_projected':stress['base_net'],'contacts':stress['base_contacts']},{'net_projected':stress['new_net'],'contacts':stress['new_contacts']}) if stress else ''}
        st.write('**Equipo:**',info['team'])
        st.write('**Experimento seleccionado:**',f"E{idx+1} · {p['name']} · {p['arch']}")
        st.write('**Recomendación:**',info['decision'] or 'Sin seleccionar')
        st.write('**Balance proyectado:**',fmt_money(econ['net_projected']))
        st.warning('TODOS los resultados económicos son hipótesis de simulación. El informe NO permite afirmar un retorno realizado ni un efecto causal de la campaña.')
        try:
            document=generate_pdf(info)
            st.download_button('Descargar informe ejecutivo PDF',document,file_name='Business_ML_Decision_Challenge_Informe.pdf',mime='application/pdf',type='primary')
        except Exception as exc:
            st.error(f'No se pudo generar el PDF: {exc}')
        with st.expander('¿Qué debe revisarse antes de enviar el informe?'):
            st.write('Compruebe que el escenario de estrés corresponde al experimento final, que la elección está justificada, que el diseño de piloto distingue la duración de operación de los 90 días para medir churn y que la sección del blueprint es específica de su proyecto.')
