# EfectIA

**Pronóstico inteligente de efectivo para agencias financieras en Colombia**
*Inteligencia para anticipar y optimizar el efectivo*
Demo ejecutiva en Streamlit · CRISP-DM · Arquitectura Medallion

EfectIA estima cuánto dinero despachar a cada agencia y en qué fecha. Combina el historial operativo con calendario colombiano y contexto de mercado local para ayudar a Tesorería a anticipar posibles excesos o faltantes. La aplicación es una demostración comercial, no una plataforma financiera productiva.

## Integrantes

- Luis Gerardo Restrepo
- Sergio Luis Pantoja Lasso
- Andres David Bolañoz
- Eliana Cansimanse

## Iniciar localmente

Requiere Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run lab/treasury_app.py
```

También se puede ejecutar con Docker:

```powershell
docker compose up --build
```

Luego abre [http://localhost:8501](http://localhost:8501).

## Recorrido de la demo

- **Pronóstico de tesorería:** selecciona agencias, fecha y horizonte; compara el pronóstico con un plan manual simulado y revisa señales por agencia-día.
- **Calendario:** considera quincena/fin de mes, temporada de primas de junio y diciembre, ventana del Día de la Madre, festivos fijos y días de mercado configurables.
- **CRISP-DM:** explica el proceso de negocio, exploración, preparación, modelo, evaluación temporal y despliegue supervisado.
- **Medallion:** inspecciona capas Bronze (carga), Silver (calidad) y Gold (variables del modelo).
- **Pitch de 5 minutos:** guion comercial listo para presentar, con cifras por validar identificadas entre corchetes.
- **CSV:** carga un histórico propio y revisa filas inválidas y duplicadas. Columnas mínimas: `fecha`, `agencia`, `municipio`, `departamento`, `dinero_despachado_cop`. Son opcionales `nombre_agencia`, `operaciones` y `dia_mercado`.
- **Archivo de demostración:** usa [`data/efectia_demo_tesoreria.csv`](data/efectia_demo_tesoreria.csv), con 5.480 filas sintéticas de cinco agencias para 2023–2025. También puedes descargarlo desde el panel lateral de la aplicación y volver a cargarlo para mostrar el flujo de preparación.

Los encabezados canónicos también se admiten: `date`, `agency_id`, `agency_name`, `municipality`, `department`, `dispatched_cop`, `operations`, `market_weekday`. `market_weekday` usa lunes=`0` a domingo=`6`; si no se entrega, se asume sábado solo para la demo. Se requieren al menos 120 días de historia para entrenar y validar.

## Datos, método y limitaciones

La demo precarga despachos **sintéticos**, reproducibles, de cinco agencias ficticias para 2023–2025. Los municipios son referencias para la narrativa, no sucursales ni datos reales. El supuesto de que los mercados locales operan sábado debe verificarse y configurarse por agencia.

El modelo es un Random Forest Regressor y se evalúa con un corte temporal; reporta MAE, RMSE, WAPE y una línea base de mediana por agencia/día de semana. Estas métricas son resultados de demostración, no promesas de ahorro. Los festivos trasladables, eventos locales completos, restricciones de transporte y costos operativos requieren integración y validación con cada banco.

La aplicación procesa CSV en memoria. No almacena los datos en una base persistente. **No cargues información personal, credenciales, números de cuenta ni datos bancarios confidenciales en el despliegue público.** Para el uso financiero real se necesitan controles de acceso, seguridad, auditoría, autorización de datos, validación independiente y aprobación humana.

La descripción técnica ampliada está en [`docs/arquitectura_tesoreria.md`](docs/arquitectura_tesoreria.md).

## Publicar en Streamlit Community Cloud

1. Crea un repositorio GitHub con este código; no subas datos reales ni secretos.
2. En [share.streamlit.io](https://share.streamlit.io/), inicia sesión y autoriza el repositorio.
3. Selecciona la rama y `lab/treasury_app.py` como archivo principal.
4. Despliega y revisa la app; el acceso público depende de la configuración de Streamlit Community Cloud.

Este entorno no tiene una sesión de GitHub autenticada ni acceso a tu cuenta de Streamlit. Por eso, el código queda preparado para publicar, pero la creación remota del repositorio y el despliegue necesitan tu autenticación.

## Pruebas

```powershell
python -m pytest -q tests/test_treasury.py
```

La aplicación educativa de telecomunicaciones anterior se conserva en `lab/app.py`; el contenedor y las instrucciones principales usan ahora el caso de tesorería.
