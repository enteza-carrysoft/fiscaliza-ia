"""
Generador de Datos de Demostración
Crea un archivo Excel con datos sintéticos realistas para probar la aplicación
"""

import pandas as pd
import numpy as np
from datetime import datetime
import random

# Configuración
NUM_EXPEDIENTES = 1000
EJERCICIOS = [2022, 2023, 2024]

# Catálogos realistas
TIPOS_EXPEDIENTE = [
    'Contrato menor',
    'Contrato servicios',
    'Contrato suministros',
    'Contrato obras',
    'Subvención',
    'Gastos personal',
    'Transferencia',
    'Dietas y desplazamientos'
]

ORGANOS_GESTORES = [
    'Cultura',
    'Bienestar Social',
    'Infraestructuras',
    'Deportes',
    'Medio Ambiente',
    'RRHH',
    'Servicios Generales',
    'Educación',
    'Turismo',
    'Desarrollo Local',
    'Hacienda',
    'Contratación'
]

RESULTADOS = ['favorable', 'desfavorable', 'con_observaciones']

def generar_expediente(idx):
    """Genera un expediente sintético con datos realistas"""
    ejercicio = random.choice(EJERCICIOS)
    tipo_exp = random.choice(TIPOS_EXPEDIENTE)
    organo = random.choice(ORGANOS_GESTORES)
    
    # Importe según tipo de expediente (rangos realistas)
    if tipo_exp == 'Contrato menor':
        importe = round(np.random.uniform(500, 14999), 2)
    elif tipo_exp in ['Contrato servicios', 'Contrato suministros']:
        importe = round(np.random.uniform(15000, 100000), 2)
    elif tipo_exp == 'Contrato obras':
        importe = round(np.random.uniform(50000, 500000), 2)
    elif tipo_exp == 'Subvención':
        importe = round(np.random.uniform(1000, 50000), 2)
    elif tipo_exp == 'Gastos personal':
        importe = round(np.random.uniform(500, 5000), 2)
    else:
        importe = round(np.random.uniform(1000, 30000), 2)
    
    # Resultado basado en probabilidades realistas
    prob_resultado = np.random.random()
    if prob_resultado < 0.7:  # 70% favorable
        resultado = 'favorable'
        num_obs = 0
        obs_criticas = 0
    elif prob_resultado < 0.9:  # 20% con observaciones
        resultado = 'con_observaciones'
        num_obs = np.random.randint(1, 5)
        obs_criticas = np.random.randint(0, min(2, num_obs))
    else:  # 10% desfavorable
        resultado = 'desfavorable'
        num_obs = np.random.randint(3, 8)
        obs_criticas = np.random.randint(1, min(4, num_obs))
    
    # Patrones de riesgo adicionales (para hacer datos más realistas)
    # Contratos menores cerca del límite con más observaciones
    if tipo_exp == 'Contrato menor' and importe > 12000:
        if np.random.random() < 0.3:
            resultado = 'con_observaciones'
            num_obs = np.random.randint(2, 4)
            obs_criticas = 1
    
    # Algunos órganos con más incidencias (simula patrones reales)
    if organo in ['Infraestructuras', 'Contratación'] and np.random.random() < 0.2:
        resultado = random.choice(['con_observaciones', 'desfavorable'])
        num_obs = np.random.randint(2, 6)
        obs_criticas = np.random.randint(1, 3)
    
    return {
        'Expediente': f'EXP-{ejercicio}-{str(idx).zfill(6)}',
        'Ejercicio': ejercicio,
        'TipoExpediente': tipo_exp,
        'OrganoGestor': organo,
        'Importe': importe,
        'Resultado': resultado,
        'NumObservaciones': num_obs,
        'ObsCriticas': obs_criticas
    }

# Generar datos
print("🔄 Generando datos de demostración...")
print(f"   Creando {NUM_EXPEDIENTES} expedientes sintéticos...")

datos = [generar_expediente(i) for i in range(1, NUM_EXPEDIENTES + 1)]
df = pd.DataFrame(datos)

# Estadísticas
print(f"\n📊 Resumen de datos generados:")
print(f"   ✅ Total expedientes: {len(df)}")
print(f"   📅 Ejercicios: {sorted(df['Ejercicio'].unique())}")
print(f"\n   📋 Distribución de resultados:")
for resultado, cantidad in df['Resultado'].value_counts().items():
    porcentaje = (cantidad/len(df))*100
    print(f"      • {resultado}: {cantidad} ({porcentaje:.1f}%)")

print(f"\n   📝 Tipos de expediente:")
for tipo, cantidad in df['TipoExpediente'].value_counts().head(5).items():
    print(f"      • {tipo}: {cantidad}")

print(f"\n   🏢 Top 5 órganos gestores:")
for organo, cantidad in df['OrganoGestor'].value_counts().head(5).items():
    print(f"      • {organo}: {cantidad}")

# Guardar a Excel
filename = f'datos_demo_fiscaliza_{datetime.now().strftime("%Y%m%d")}.xlsx'
df.to_excel(filename, index=False, sheet_name='Expedientes')

print(f"\n✅ Archivo generado exitosamente: {filename}")
print(f"   📂 Tamaño: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
print(f"\n💡 SIGUIENTE PASO:")
print(f"   1. Ejecuta la aplicación: streamlit run app.py")
print(f"   2. Ve a la pestaña '📤 Cargar Datos'")
print(f"   3. Sube este archivo: {filename}")
print(f"   4. Haz clic en '🤖 Entrenar Modelo de IA'")
print(f"   5. ¡Explora el dashboard!\n")

# Crear también versión pequeña para pruebas rápidas
df_small = df.sample(n=min(200, len(df)), random_state=42)
filename_small = f'datos_demo_SMALL_{datetime.now().strftime("%Y%m%d")}.xlsx'
df_small.to_excel(filename_small, index=False, sheet_name='Expedientes')
print(f"✅ Archivo pequeño generado: {filename_small} (200 expedientes)")
print(f"   💨 Ideal para pruebas rápidas y demos\n")