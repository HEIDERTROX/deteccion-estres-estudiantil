\# EduCare IA: Sistema de Deteccion de Estres y Riesgo Academico



Version: 1.0.0  

Python: 3.8+



\## Tabla de Contenidos

\- \[Descripcion del Proyecto](#descripcion-del-proyecto)

\- \[Problema que Resuelve](#problema-que-resuelve)

\- \[Tecnologias y Librerias](#tecnologias-y-librerias)

\- \[Dataset](#dataset)

\- \[Modelo de Machine Learning](#modelo-de-machine-learning)

\- \[Metricas y Efectividad](#metricas-y-efectividad)

\- \[Arquitectura de la Solucion](#arquitectura-de-la-solucion)

\- \[Guia de Instalacion y Ejecucion](#guia-de-instalacion-y-ejecucion)

\- \[Estructura del Proyecto](#estructura-del-proyecto)

\- \[Demo](#demo)

\- \[Integrantes](#integrantes)



\## Descripcion del Proyecto

EduCare IA es un asistente inteligente disenado para el area de bienestar universitario y los docentes. Utiliza inteligencia artificial para analizar el comportamiento academico de los estudiantes y predecir de forma temprana quienes podrian estar en riesgo de reprobacion o desercion.



\## Problema que Resuelve

Que queremos predecir? Queremos predecir si un estudiante se encuentra en una situacion de "Riesgo" o "Seguro" basandonos en su comportamiento academico y emocional.



Por que un modelo de IA? Un modelo de IA puede analizar multiples variables al mismo tiempo y encontrar patrones complejos que un humano podria pasar por alto, permitiendo generar alertas tempranas para que los docentes y el area de bienestar puedan intervenir antes de que el estudiante repruebe o abandone.



\## Tecnologias y Librerias

Las principales herramientas que componen este proyecto son las siguientes:



\- Python 3.8+: Lenguaje de programacion principal.

\- FastAPI: Framework para la creacion de la API REST del backend.

\- Uvicorn: Servidor ASGI para ejecutar la API.

\- Pandas / NumPy: Manipulacion y analisis de datos.

\- Scikit-learn: Implementacion del modelo de Regresion Logistica y el pipeline de preprocesamiento.

\- Joblib: Para guardar y cargar el modelo entrenado.

\- Matplotlib: Generacion de graficos para los reportes PDF.

\- FPDF: Creacion de archivos PDF descargables.

\- HTML/CSS/JavaScript y Chart.js: Construccion del frontend y visualizacion de graficos interactivos.



\## Dataset

El dataset fue generado de manera sintetica, simulando el contexto academico de una universidad.



Features:



| Feature | Descripcion |

|---------|-------------|

| Semestre | Semestre que cursa el estudiante (1-10). |

| Minutos\_Trayecto | Minutos que tarda en llegar a la universidad. |

| Asistencia | Porcentaje de asistencia a clases. |

| Actividades | Porcentaje de entrega de actividades. |

| Estres | Nivel de estres auto-reportado (1-100). |

| Trabaja | Indica si el estudiante trabaja (Si/No). |

| Jornada | Jornada de estudio (Diurna/Nocturna). |

| Riesgo | Variable Objetivo: 1 (Riesgo) o 0 (Seguro). |



Regla de Etiquetado (Logica Academica): El dataset se etiqueto automaticamente considerando que un estudiante esta en "Riesgo" si cumple al menos una de las siguientes condiciones:

1\. Asistencia < 65%

2\. Actividades entregadas < 60%

3\. Nivel de Estres > 85



Cantidad de Datos: El modelo fue entrenado con un dataset de 200 estudiantes. La division fue 70% para entrenamiento (140 estudiantes) y 30% para prueba (60 estudiantes).



\## Modelo de Machine Learning

El modelo seleccionado es una Regresion Logistica.



Por que este modelo? La eleccion se justifica por varios motivos:

1\. Es un modelo de clasificacion binaria ideal para nuestra tarea (Riesgo/Seguro).

2\. Su principal fortaleza es que es altamente interpretable. Podemos analizar los coeficientes para entender que variables impactan mas en el riesgo.

3\. Es un modelo ligero que no requiere grandes recursos computacionales, perfecto para una API, y funciona bien con datasets de tamano moderado.



\## Metricas y Efectividad

El modelo fue evaluado en el conjunto de prueba (30% de los datos), obteniendo un rendimiento solido.



| Metrica | Valor |

|---------|-------|

| Precision (Accuracy) | 0.93 (93%) |

| Interpretacion | El modelo clasifica correctamente 9 de cada 10 estudiantes. Este alto nivel de precision demuestra que el modelo es confiable para su implementacion. |



\## Arquitectura de la Solucion y Predicciones

Nuestra solucion no es solo un modelo, sino un producto completo.



1\. Prediccion: El modelo recibe las 7 caracteristicas de un estudiante.

2\. Salida del Modelo: Predice Riesgo o Seguro y calcula la probabilidad de riesgo (ej. 0.85).

3\. Generacion de Reglas: Las predicciones se utilizan para generar nuevas reglas de comportamiento en el sistema. Por ejemplo:

&#x20;  - Si el modelo detecta Riesgo y el estudiante trabaja y tiene un nivel de estres alto, el sistema recomienda un "PLAN POMODORO".

&#x20;  - Si la Asistencia es muy baja, se sugiere un "PLAN REFUERZO".

&#x20;  - Esto permite que la herramienta no solo prediga, sino que sugiera acciones concretas para la intervencion.



\### Backend: API con FastAPI

\- Funcion: Actua como el cerebro de la aplicacion. Expone los endpoints necesarios para que el frontend solicite predicciones.

\- Endpoints Clave:

&#x20; - POST /predecir: Recibe los datos y devuelve la prediccion y la probabilidad.

&#x20; - GET /estadisticas: Proporciona datos agregados del dataset para analisis general.

&#x20; - POST /reporte\_pdf: Genera un reporte profesional en PDF con graficos de barras y pastel.

&#x20; - GET /ranking: Calcula y devuelve el Top 5 de estudiantes con mayor riesgo.

\- Como se usan las predicciones: Las predicciones crudas del modelo se transforman en acciones. Se combinan con la logica de negocio para generar mensajes y recomendaciones personalizadas, enriqueciendo la respuesta de la API mas alla de un simple "1" o "0".



\### Frontend: Pagina Web Interactiva

El proyecto cuenta con dos vistas principales que aprovechan las predicciones de la API.



1\. Landing Page (landing.html): La puerta de entrada.

&#x20;  - Explica el proyecto, su objetivo y beneficios.

&#x20;  - Ofrece un selector de universidades (actualmente, Fundacion Universitaria Compensar como piloto).

&#x20;  - Desde aqui se accede a todas las funcionalidades.



2\. Herramienta de Evaluacion Individual (index.html): El analizador detallado.

&#x20;  - Objetivo: Realizar un analisis exhaustivo de un estudiante especifico.

&#x20;  - Como aprovecha las predicciones:

&#x20;    - El profesor llena el formulario y al hacer clic en "Evaluar", se llama al endpoint POST /predecir.

&#x20;    - La respuesta de la API (Riesgo y probabilidad) se muestra de forma clara y visual en la interfaz.

&#x20;    - Los datos del estudiante se comparan graficamente (con Chart.js) con las estadisticas globales de la universidad, ofreciendo un contexto valioso.

&#x20;    - Permite descargar un reporte PDF que resume el analisis y las recomendaciones, listo para ser entregado al estudiante o a la coordinacion.



\## Guia de Instalacion y Ejecucion

Para ejecutar este proyecto en tu computadora local, sigue estos pasos:



Prerrequisitos:

\- Tener Python 3.8 o superior instalado.

\- Tener Git instalado (opcional, para clonar el repositorio).



Instalacion y Ejecucion:



1\. Clona el repositorio (o descarga los archivos):

&#x20;  git clone https://github.com/TU\_USUARIO/deteccion-estres-estudiantil-ia.git

&#x20;  cd deteccion-estres-estudiantil-ia



2\. Crea y activa un entorno virtual:

&#x20;  python -m venv venv

&#x20;  En Windows:

&#x20;  .\\venv\\Scripts\\activate

&#x20;  En Mac/Linux:

&#x20;  source venv/bin/activate



3\. Instala las dependencias necesarias:

&#x20;  pip install fastapi uvicorn pandas scikit-learn joblib matplotlib fpdf



4\. Ejecuta la API (backend):

&#x20;  uvicorn api:app --reload

&#x20;  La API estara disponible en http://127.0.0.1:8000



5\. Ejecuta el servidor web para el frontend (en una nueva terminal, en la misma carpeta):

&#x20;  python -m http.server 8080



6\. Abre tu navegador y ve a:

&#x20;  http://localhost:8080/landing.html



Nota: Asegurate de mantener ambas terminales abiertas (una para la API, otra para el servidor web). El archivo modelo\_estres.pkl debe estar en la misma carpeta; si no existe, la API lo generara automaticamente con datos sinteticos.



\## Estructura del Proyecto

La organizacion de los archivos dentro del repositorio es la siguiente:



./

├── api.py                     # Archivo principal con la API y los endpoints de FastAPI.

├── index.html                 # Herramienta de evaluacion individual.

├── landing.html               # Landing Page explicativa del proyecto.

├── modelo\_estres.pkl          # Modelo de regresion logistica guardado.

├── estudiantes\_bogota.csv     # Dataset sintetico generado (opcional, se crea solo).

├── requirements.txt           # Lista de dependencias de Python (opcional).

└── README.md                  # Este archivo.



\## Demo

(Enlace a un video de demostracion del proyecto funcionando)



\## Integrantes

\- Tu Nombre

\- (Nombre del companero, si aplica)



\## Licencia

Este proyecto esta bajo la licencia MIT.

