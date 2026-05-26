from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from fpdf import FPDF
from datetime import datetime
import os
import uuid

# ------------------------------
# 1. Cargar modelo y datos globales
# ------------------------------
model = joblib.load('modelo_estres.pkl')

# Cargar el dataset general (si no existe, lo generamos)
if not os.path.exists('estudiantes_bogota.csv'):
    np.random.seed(42)
    n = 200
    data = {
        'Semestre': np.random.randint(1, 11, n),
        'Minutos_Trayecto': np.random.randint(20, 180, n),
        'Asistencia': np.random.randint(40, 100, n),
        'Actividades': np.random.randint(30, 100, n),
        'Estres': np.random.randint(10, 100, n),
        'Trabaja': np.random.choice(['Si', 'No'], n),
        'Jornada': np.random.choice(['Diurna', 'Nocturna'], n)
    }
    df_global = pd.DataFrame(data)
    df_global['Riesgo'] = np.where(
        (df_global['Asistencia'] < 65) | (df_global['Actividades'] < 60) | (df_global['Estres'] > 85),
        1, 0
    )
    df_global.to_csv('estudiantes_bogota.csv', index=False)
else:
    df_global = pd.read_csv('estudiantes_bogota.csv')

# Calcular estadísticas globales
global_stats = {
    'prom_asistencia': df_global['Asistencia'].mean(),
    'prom_actividades': df_global['Actividades'].mean(),
    'prom_estres': df_global['Estres'].mean(),
    'porc_riesgo': df_global['Riesgo'].mean() * 100,
    'porc_trabaja': (df_global['Trabaja'] == 'Si').mean() * 100,
    'total_estudiantes': len(df_global)
}

# ------------------------------
# 2. Configuración FastAPI
# ------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------
# 3. Modelo de datos
# ------------------------------
class Estudiante(BaseModel):
    Semestre: int
    Minutos_Trayecto: int
    Asistencia: int
    Actividades: int
    Estres: int
    Trabaja: str
    Jornada: str

# ------------------------------
# 4. Endpoint de predicción
# ------------------------------
@app.post("/predecir")
async def predecir_estudiante(estudiante: Estudiante):
    try:
        datos_usuario = pd.DataFrame([estudiante.dict()])
        prediccion = model.predict(datos_usuario)[0]
        probabilidad = model.predict_proba(datos_usuario)[0][1]
        estado = "Riesgo" if prediccion == 1 else "Seguro"
        return {
            "estado": estado,
            "probabilidad_riesgo": round(probabilidad, 4)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ------------------------------
# 5. Endpoint de estadísticas globales
# ------------------------------
@app.get("/estadisticas")
async def obtener_estadisticas():
    return global_stats

# ------------------------------
# 6. Endpoint para generar PDF
# ------------------------------
@app.post("/reporte_pdf")
async def generar_reporte_pdf(estudiante: Estudiante):
    try:
        datos_alumno = pd.DataFrame([estudiante.dict()])
        riesgo = model.predict(datos_alumno)[0]
        proba = model.predict_proba(datos_alumno)[0][1]
        
        # Gráfica de barras comparativa
        metrics = ['Asistencia', 'Actividades', 'Estres']
        alumno_vals = [estudiante.Asistencia, estudiante.Actividades, estudiante.Estres]
        global_vals = [global_stats['prom_asistencia'], global_stats['prom_actividades'], global_stats['prom_estres']]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.figure(figsize=(8, 5))
        plt.bar(x - width/2, alumno_vals, width, label='Estudiante', color='#003366')
        plt.bar(x + width/2, global_vals, width, label='Promedio Universidad', color='#99ccff')
        plt.ylabel('Valor')
        plt.title('Comparativa: Estudiante vs Grupo General')
        plt.xticks(x, metrics)
        plt.legend()
        plt.tight_layout()
        bar_chart_path = f"bar_{uuid.uuid4().hex}.png"
        plt.savefig(bar_chart_path)
        plt.close()
        
        # Gráfica de pastel: distribución de riesgo global
        riesgo_counts = df_global['Riesgo'].value_counts()
        plt.figure(figsize=(5,5))
        plt.pie(riesgo_counts, labels=['Seguro', 'Riesgo'], autopct='%1.1f%%', colors=['#4CAF50', '#FF5252'])
        plt.title('Distribución General de Riesgo')
        pie_chart_path = f"pie_{uuid.uuid4().hex}.png"
        plt.savefig(pie_chart_path)
        plt.close()
        
        # Crear PDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", 'B', 16)
        pdf.set_text_color(0, 51, 102)
        pdf.cell(200, 10, txt="REPORTE INDIVIDUAL DE RIESGO ACADÉMICO", ln=True, align='C')
        pdf.set_font("Arial", size=10)
        pdf.cell(200, 10, txt=f"Generado: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}", ln=True, align='C')
        pdf.ln(10)
        
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, txt="Datos del Estudiante", ln=True)
        pdf.set_font("Arial", size=11)
        for key, value in estudiante.dict().items():
            pdf.cell(0, 7, txt=f"{key}: {value}", ln=True)
        
        pdf.ln(5)
        pdf.set_font("Arial", 'B', 12)
        if riesgo == 1:
            pdf.set_text_color(255, 0, 0)
            pdf.cell(0, 10, txt=f"ESTADO: RIESGO (Probabilidad: {proba*100:.1f}%)", ln=True)
        else:
            pdf.set_text_color(0, 128, 0)
            pdf.cell(0, 10, txt=f"ESTADO: SEGURO (Probabilidad: {proba*100:.1f}%)", ln=True)
        
        pdf.ln(10)
        pdf.set_text_color(0)
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, txt="Comparativa con el Grupo General", ln=True)
        pdf.image(bar_chart_path, x=10, w=180)
        
        pdf.ln(5)
        pdf.cell(0, 10, txt="Distribución de Riesgo en la Universidad", ln=True)
        pdf.image(pie_chart_path, x=40, w=130)
        
        pdf_filename = f"reporte_{uuid.uuid4().hex}.pdf"
        pdf.output(pdf_filename)
        
        # Limpiar imágenes temporales
        os.remove(bar_chart_path)
        os.remove(pie_chart_path)
        
        return FileResponse(pdf_filename, media_type='application/pdf', filename="reporte_estudiante.pdf")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generando PDF: {str(e)}")

# ------------------------------
# 7. Endpoint de ranking (Top 5 estudiantes con mayor riesgo)
# ------------------------------
@app.get("/ranking")
async def obtener_ranking():
    try:
        X_ranking = df_global[['Semestre', 'Minutos_Trayecto', 'Asistencia', 'Actividades', 'Estres', 'Trabaja', 'Jornada']]
        probabilidades = model.predict_proba(X_ranking)[:, 1]
        df_temp = df_global.copy()
        df_temp['Prob_Riesgo'] = probabilidades * 100
        top5 = df_temp.sort_values('Prob_Riesgo', ascending=False).head(5)
        ranking = top5[['Semestre', 'Minutos_Trayecto', 'Asistencia', 'Actividades', 'Estres', 'Trabaja', 'Jornada', 'Prob_Riesgo']].to_dict(orient='records')
        return {"ranking": ranking}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ------------------------------
# 8. Endpoint raíz
# ------------------------------
@app.get("/")
async def raiz():
    return {"mensaje": "API de detección de estrés académico funcionando"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)