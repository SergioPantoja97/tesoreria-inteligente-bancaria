# EfectIA: alcance y arquitectura

## Propuesta

EfectIA —Inteligencia para anticipar y optimizar el efectivo— es un prototipo para estimar el monto de efectivo a despachar por agencia y día. La recomendación combina patrones históricos de despacho con calendario y atributos operativos de la agencia. Está pensado como apoyo para el equipo de Tesorería, no como una orden automática de movimiento de dinero.

## CRISP-DM

1. **Entendimiento del negocio:** acordar qué constituye faltante y exceso, el horizonte de planeación, restricciones de transporte y costos con el banco.
2. **Entendimiento de los datos:** perfilar despachos y operaciones por agencia-día, cobertura, valores atípicos, calidad y permisos de uso.
3. **Preparación de los datos:** normalizar fechas, agencias y montos; deduplicar fecha-agencia; generar variables de calendario. Las filas rechazadas quedan contabilizadas.
4. **Modelado:** Random Forest Regressor predice `dispatched_cop`; se comparan las predicciones con una mediana histórica por agencia y día de semana.
5. **Evaluación:** separar cronológicamente las fechas más recientes y reportar MAE, RMSE y WAPE. No mezclar filas del futuro en el entrenamiento.
6. **Despliegue:** comenzar en modo sombra, revisión humana y piloto limitado; volver a entrenar y monitorear según evidencia y acuerdos del banco.

## Medallion

- **Bronze:** copia de la carga con fuente y fecha de ingestión de la sesión.
- **Silver:** tipos normalizados y registros válidos; cuenta fechas/agencias inválidas, montos inválidos y duplicados. Conserva montos en COP.
- **Gold:** una fila por agencia-día con variables de fecha, quincena, temporada de primas, ventana del Día de la Madre y día de mercado local. Es la tabla de entrenamiento y pronóstico.

El prototipo mantiene las capas en memoria de la sesión. No implementa almacenamiento persistente, gobierno de datos, catálogo, control de acceso empresarial ni cifrado en reposo.

## Calendario y datos

La muestra incorpora cinco agencias ficticias asociadas a municipios de referencia y datos diarios sintéticos de 2023–2025. No son observaciones ni cifras de entidades reales. En la muestra, cada plaza tiene sábado como día de mercado **por supuesto de demostración**, no como una afirmación oficial sobre todos los municipios. Al migrar a operación real, Tesorería debe confirmar el día y los calendarios locales con cada oficina.

El calendario identifica la ventana del Día de la Madre (segundo domingo de mayo), temporada de primas (15–30 de junio y 1–20 de diciembre), quincena/fin de mes y algunos festivos de fecha fija. No contiene el calendario completo de festivos trasladables, festividades locales, eventos deportivos ni cierres particulares. Estas variables requieren una fuente aprobada y versionada.

El CSV admite nombres canónicos en inglés o encabezados como `fecha`, `agencia`, `municipio`, `departamento`, `dinero_despachado_cop`, `operaciones` y `dia_mercado`. Los campos mínimos son fecha, agencia, municipio, departamento y monto despachado. El día de mercado se expresa como número de lunes a domingo (`0`–`6`); si falta, se usa sábado (`5`) únicamente como valor de demostración.

## Métricas e interpretación

- **MAE / RMSE:** error histórico de los montos pronosticados, en COP.
- **WAPE:** suma del error absoluto dividida por la suma de los despachos observados.
- **Línea base:** mediana del monto por agencia y día de semana en entrenamiento.
- **Banda orientativa:** percentil 90 de errores absolutos en la validación. No es una garantía ni una estimación probabilística calibrada.

La simulación de “plan manual” en la interfaz es un ajuste porcentual ilustrativo. No representa una política o dato bancario real. La calidad histórica no demuestra que la aplicación reduzca costos ni prevenga faltantes; esa mejora debe medirse en un piloto controlado.

## Antes de un piloto financiero

- Obtener autorización, finalidad, retención y controles de acceso para datos de despacho.
- No cargar datos personales, números de cuenta, credenciales ni datos bancarios confidenciales en esta demo pública.
- Acordar umbrales de servicio, costo logístico, disponibilidad, manejo de festivos, gobernanza del modelo y aprobación humana.
- Incluir series temporales reales suficientes, cierres de agencia, valores extremos y calendarios locales verificados.
- Evaluar temporalmente por agencia y en distintos periodos; vigilar deriva y error de forma periódica.
- No integrar órdenes automáticas de despacho hasta completar validación operacional, seguridad, auditoría y aprobación del banco.
