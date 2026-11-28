"""Single consolidated, multi-page executive PDF with consistent tables and traceability."""
from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, LongTable, Table, TableStyle, KeepTogether, HRFlowable

NAVY=colors.HexColor('#102D4E'); BLUE=colors.HexColor('#12658C'); LIGHT=colors.HexColor('#EAF2F7'); RED=colors.HexColor('#C91532'); INK=colors.HexColor('#153A50')
def fmt_money(x):
    n=float(x)
    return ('-COP $' if n<0 else 'COP $')+f'{abs(n):,.0f}'.replace(',','.')
def txt(value):
    if value is None:return 'No consignado'
    s=str(value).strip()
    return s or 'No consignado'

def generate_pdf(info):
    b=BytesIO()
    doc=SimpleDocTemplate(b,pagesize=(21*cm,29.7*cm),leftMargin=1.5*cm,rightMargin=1.5*cm,
         topMargin=1.6*cm,bottomMargin=1.5*cm,title='UAO | Business ML Decision Challenge | Informe ejecutivo')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='TitleX',parent=styles['Title'],fontName='Helvetica-Bold',fontSize=16,leading=20,textColor=NAVY,spaceAfter=10))
    styles.add(ParagraphStyle(name='SectionX',parent=styles['Heading2'],fontName='Helvetica-Bold',fontSize=11.1,leading=15,textColor=BLUE,spaceBefore=13,spaceAfter=5,keepWithNext=True))
    styles.add(ParagraphStyle(name='BodyX',parent=styles['BodyText'],fontSize=8.8,leading=12.7,spaceAfter=6))
    styles.add(ParagraphStyle(name='TinyX',parent=styles['BodyText'],fontSize=7.1,leading=9.6,spaceAfter=2))
    styles.add(ParagraphStyle(name='EyebrowX',parent=styles['BodyText'],fontName='Helvetica-Bold',fontSize=7.8,leading=10.5,textColor=BLUE,spaceAfter=5))
    styles.add(ParagraphStyle(name='SummaryX',parent=styles['BodyText'],fontSize=9.1,leading=13.2,textColor=NAVY,spaceAfter=7))
    styles.add(ParagraphStyle(name='ThX',parent=styles['TinyX'],fontName='Helvetica-Bold',textColor=colors.white))
    story=[]
    def P(s,sty='BodyX'):
        return Paragraph(escape(txt(s)).replace('\n','<br/>'),styles[sty])
    def add(s,sty='BodyX'):story.append(P(s,sty))
    def sect(s):story.append(P(s,'SectionX'))
    def table(headers, rows, widths, keep=False):
        cells=[[P(t,'ThX') for t in headers]]+[[P(t,'TinyX') for t in row] for row in rows]
        t=LongTable(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),
          ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.5,BLUE),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#D5E3EB')),
          ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.append(KeepTogether(t) if keep else t)
    add('UAO  /  MAESTRÍA EN IA Y CIENCIA DE DATOS  /  DECISIÓN EJECUTIVA','EyebrowX')
    add('Business ML Decision Lab','TitleX')
    add('EXECUTIVE EDITION · Informe de recomendación para el Comité de Inversión')
    add('Equipo: '+txt(info.get('team'))+'  |  Fecha: '+txt(info.get('date')))
    story.append(HRFlowable(width='100%',thickness=1.5,color=RED,spaceBefore=5,spaceAfter=10))
    add('MANDATO | NexoTel Colombia (caso ficticio): decidir si invertir en una capacidad de retención basada en datos, escoger la arquitectura viable y justificar una política de intervención bajo restricciones de capacidad y presupuesto.','SummaryX')
    econ_main=info.get('economics',{})
    decision_text=txt(info.get('decision'))
    table(['Punto de decisión','Dictamen del equipo'],[
        ['Recomendación ejecutiva',decision_text],
        ['Política analizada',f"{txt(info.get('model'))} · Umbral {info.get('threshold',0.5):.2f}"],
        ['Balance neto proyectado',fmt_money(econ_main.get('net_projected',0))],
        ['Alcance de la evidencia','Simulación educativa; no se ha demostrado eficacia causal ni ROI realizado']
    ],[6.1*cm,11.7*cm],True)
    sect('1. Diagnóstico y datos')
    q=info.get('quality',{})
    table(['Indicador','Resultado'],[
      ['Observaciones simuladas',f"{q.get('registros',0):,}".replace(',','.')],
      ['Valores faltantes en variables',str(q.get('nulos','—'))],
      ['Identificadores duplicados',str(q.get('duplicados_id','—'))],
      ['Abandono en próximos 90 días',f"{q.get('tasa_churn_90d',0):.2%}"],
      ['Período de snapshots',f"{q.get('fecha_min','—')} a {q.get('fecha_max','—')}"],
      ['Riesgos identificados',', '.join(info.get('data_risks',[])) or 'No consignados'],
    ],[8.2*cm,9.6*cm],True)
    add('Diagnóstico: '+txt(info.get('diagnosis')))
    if info.get('quality_warnings'):
        add('ADVERTENCIAS DE REVISIÓN DOCENTE: '+' | '.join(info['quality_warnings']),'TinyX')
    sect('2. Arquitectura Big Data y decisión tecnológica')
    add('Alternativa seleccionada: '+txt(info.get('architecture'))+' | Necesidad de respuesta: '+txt(info.get('latency')))
    add('Justificación: '+txt(info.get('arch_reason')))
    add('Ruta conceptual: CRM / facturación / consumo / reclamaciones → ingesta batch o eventos Kafka → validación e integración → variables → scoring ML → política → CRM → KPI.')
    events=info.get('events',[])
    add(f'Eventos aplicados y registrados al cierre: {len(events)}. El modo Kafka real exige confirmación de lectura del mensaje; la contingencia local no usa Kafka.')
    if events:
        table(['Cliente','Evento','Modelo / modo','Riesgo antes → después','Offset'],[
            [e.get('customer_id','—'),e.get('event_type','—'),str(e.get('model','No registrado'))+' / '+e.get('mode','—'),
              f"{100*float(e.get('risk_before',0)):.1f}% → {100*float(e.get('risk_after',0)):.1f}%",str(e.get('offset','—'))]
             for e in events[-8:]], [2.6*cm,3.1*cm,4.6*cm,5.0*cm,2.5*cm])
        add('Trazabilidad: cada evento registra la ruta confirmada y, cuando está disponible, el modelo utilizado al procesarlo. Las predicciones entre eventos no deben asumirse continuas si cambió el modelo o las variables.', 'TinyX')
    if events:
        add('Nota de consistencia: el modelo que procesó cada evento corresponde al instante del evento y puede diferir del modelo seleccionado para la política final.','TinyX')
    sect('3. Machine Learning: comparación técnica')
    add(f"Evaluación sobre conjunto de prueba reservado; las métricas de clasificación se calculan al umbral {info.get('threshold',.5):.2f} de la política seleccionada. AUC evalúa discriminación entre clases sin fijar ese umbral. Estas métricas NO son porcentajes de clientes contactados.")
    comparison=info.get('comparison',{})
    table(['Modelo','Accuracy','Precision','Recall','F1','ROC-AUC'],[
        [name]+[f'{m[k]:.3f}' for k in ['accuracy','precision','recall','f1','auc']] for name,m in comparison.items()],
        [4.2*cm]+[2.72*cm]*5,True)
    add(f"Política final: {txt(info.get('model'))}; umbral {info.get('threshold',.5):.2f}. {txt(info.get('policy'))}")
    m=info.get('selected_metrics',{})
    add('Matriz de confusión: TP={TP} · TN={TN} · FP={FP} · FN={FN}. Estas cifras son sobre TODOS los registros del test, no los contactos realizados.'.format(**{k:m.get(k,0) for k in ['TP','TN','FP','FN']}))
    sect('4. Comparación de estrategias guardadas')
    saved=info.get('experiments',[])
    if saved:
        table(['ID / modelo','Umbral','Contactos','Precision','Recall','Balance neto','ROI'],[
            [f"E{i+1}: {x.get('label',x.get('modelo',''))}",f"{x.get('umbral',0):.2f}",str(x.get('contactos',0)),
             f"{x.get('precision',0):.1%}",f"{x.get('recall',0):.1%}",fmt_money(x.get('neto_proyectado',0)),
             'N/A' if x.get('roi_escenario') is None else f"{x['roi_escenario']:.1f}%"] for i,x in enumerate(saved)],
             [4.6*cm,1.5*cm,1.7*cm,2.0*cm,2.0*cm,3.7*cm,2.3*cm])
        add('Las estrategias con cero contactos pueden registrar pérdidas por costos fijos. Los resultados económicos son expectativas bajo supuestos, no efectividad probada.','TinyX')
    else:add('No hay experimentos guardados.')
    sect('5. Evaluación económica del escenario seleccionado')
    econ=info['economics']
    economics=[('Contactos priorizados',str(econ['contacts'])),
        ('Abandonos potenciales evitados esperados (no observados)',f"{econ['expected_prevented_churn']:.2f}"),
        ('Contribución proyectada',fmt_money(econ['projected_contribution'])),
        ('Costo de campañas',fmt_money(econ['campaign_cost'])),
        ('Costo incremental de arquitectura',fmt_money(econ['architecture_cost'])),
        ('Costo total',fmt_money(econ['total_cost'])),
        ('Balance neto proyectado',fmt_money(econ['net_projected'])),
        ('ROI ilustrativo','N/A' if econ['roi_pct'] is None else f"{econ['roi_pct']:.1f}%")]
    table(['Concepto','Resultado'],economics,[12.0*cm,5.8*cm],True)
    add('Supuestos económicos: '+txt(info.get('assumptions')))
    add('ADVERTENCIA ACADÉMICA: el modelo estima riesgo, NO el efecto causal de la campaña; este beneficio es una proyección, no un resultado de piloto controlado. La etiqueta evaluada es abandono durante los próximos 90 días.','TinyX')
    sect('6. Comité de inversión: escenario de estrés y decisión')
    stress=info.get('stress')
    if stress:
        add('Escenario: '+str(stress['scenario']))
        table(['Comparación económica','Valor original','Bajo estrés'],[
            ['Presupuesto de campañas',fmt_money(stress['base_budget']),fmt_money(stress['new_budget'])],
            ['Contactos priorizados',str(stress['base_contacts']),str(stress['new_contacts'])],
            ['Beneficio proyectado',fmt_money(stress['base_contribution']),fmt_money(stress['new_contribution'])],
            ['Balance neto',fmt_money(stress['base_net']),fmt_money(stress['new_net'])]
        ],[7.0*cm,5.4*cm,5.4*cm],True)
    else:add('No se calculó y registró un escenario de estrés.')
    if info.get('stress_reading'):add('Interpretación del estrés: '+txt(info['stress_reading']))
    add('Recomendación: '+txt(info.get('decision')))
    add('Argumentos: '+txt(info.get('reason')))
    add('Diseño del piloto: '+txt(info.get('pilot')))
    add('Gobernanza y controles: '+txt(info.get('risks')))
    sect('7. Transferencia al blueprint del equipo')
    add(txt(info.get('blueprint')))
    sect('8. Trazabilidad y limitaciones')
    add(f"Experimentos guardados: {len(saved)} | Eventos en sesión: {len(events)} | Semilla: 20261104 | Split temporal: 70/15/15 | Etiqueta: abandono próximos 90 días.")
    add('La ventana operativa de un piloto de ocho semanas no equivale al horizonte de observación de 90 días del resultado. Datos sintéticos; no usar el estudio para decisiones sobre clientes reales.','TinyX')
    def footer(canvas,document):
        canvas.saveState()
        w,h=21*cm,29.7*cm
        canvas.setFillColor(NAVY);canvas.rect(0,h-0.20*cm,w,.20*cm,stroke=0,fill=1)
        canvas.setFont('Helvetica-Bold',9);canvas.setFillColor(RED)
        canvas.drawRightString(19.5*cm,h-.92*cm,'uao')
        canvas.setStrokeColor(colors.HexColor('#CEDDE7'))
        canvas.line(1.5*cm,1.32*cm,19.5*cm,1.32*cm)
        canvas.setFont('Helvetica',7.4);canvas.setFillColor(colors.HexColor('#667D8E'))
        canvas.drawString(1.5*cm,1.0*cm,'UAO  |  Big Data y Transformación Digital del Negocio  |  Simulación didáctica')
        canvas.drawRightString(19.5*cm,1.0*cm,f'Página {document.page}')
        canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return b.getvalue()
