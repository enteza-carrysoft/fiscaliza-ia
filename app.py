"""
SISTEMA DE FISCALIZACIÓN INTELIGENTE - DIPUTACIÓN DE SEVILLA
Aplicación Streamlit con IA para Control Financiero
Versión: 1.0.0
Autor: Departamento de Control Financiero
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from io import BytesIO

# Configuración de la página
st.set_page_config(
    page_title="Fiscalización IA - Diputación Sevilla",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado con los colores corporativos
st.markdown("""
<style>
    /* Colores corporativos Diputación de Sevilla */
    :root {
        --primary-color: #008C82;
        --secondary-color: #005A54;
        --accent-color: #00BFA5;
    }
    
    /* Header personalizado */
    .main-header {
        background: linear-gradient(135deg, #008C82 0%, #005A54 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,140,130,0.3);
    }
    
    .header-title {
        color: white;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .header-subtitle {
        color: #E0F2F1;
        font-size: 1.1rem;
        font-weight: 500;
    }
    
    /* Métricas personalizadas */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #008C82;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,140,130,0.2);
    }
    
    /* Botones personalizados */
    .stButton>button {
        background: linear-gradient(135deg, #008C82 0%, #00BFA5 100%);
        color: white;
        font-weight: 600;
        border-radius: 8px;
        border: none;
        padding: 0.75rem 2rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 10px rgba(0,140,130,0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,140,130,0.4);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #f0fdfa 0%, #ffffff 100%);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# FUNCIONES DE UTILIDAD
# ============================================================================

def calcular_riesgo_historico(row):
    """Calcula el nivel de riesgo basado en los datos históricos"""
    score = 0
    
    # Resultado desfavorable: +3 puntos
    if pd.notna(row.get('Resultado', '')):
        if str(row['Resultado']).lower() == 'desfavorable':
            score += 3
        elif str(row['Resultado']).lower() == 'con_observaciones':
            score += 1
    
    # Observaciones críticas
    if pd.notna(row.get('ObsCriticas', 0)):
        score += int(row['ObsCriticas']) * 2
    
    # Observaciones medias
    if pd.notna(row.get('NumObservaciones', 0)):
        score += int(row['NumObservaciones']) * 0.5
    
    # Clasificación
    if score >= 5:
        return 'ALTO'
    elif score >= 2:
        return 'MEDIO'
    else:
        return 'BAJO'

def crear_logo_diputacion():
    """Crea el logo SVG de la Diputación de Sevilla"""
    logo_svg = """
    <svg viewBox="0 0 200 100" xmlns="http://www.w3.org/2000/svg" style="width: 120px; height: 60px;">
        <defs>
            <linearGradient id="grad1" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" style="stop-color:#008C82;stop-opacity:1" />
                <stop offset="100%" style="stop-color:#005A54;stop-opacity:1" />
            </linearGradient>
        </defs>
        <path d="M30,20 Q45,10 60,20 T90,25" fill="none" stroke="url(#grad1)" stroke-width="8"/>
        <path d="M45,35 Q52,28 60,35 Q68,42 75,35 Q82,28 90,35" fill="none" stroke="url(#grad1)" stroke-width="6"/>
        <text x="100" y="65" font-size="48" font-weight="bold" fill="url(#grad1)" font-family="Arial, sans-serif">Se</text>
    </svg>
    """
    return logo_svg

def preparar_datos_ml(df):
    """Prepara los datos para machine learning"""
    df_ml = df.copy()
    
    # Encoding de variables categóricas
    categorical_columns = ['TipoExpediente', 'OrganoGestor']
    
    for col in categorical_columns:
        if col in df_ml.columns:
            df_ml[f'{col}_encoded'] = pd.Categorical(df_ml[col]).codes
    
    return df_ml

def entrenar_modelo(df):
    """Entrena un modelo de clasificación Random Forest"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    
    # Preparar datos
    df_ml = preparar_datos_ml(df)
    
    # Calcular riesgo histórico
    df_ml['Riesgo'] = df_ml.apply(calcular_riesgo_historico, axis=1)
    
    # Features
    feature_cols = ['TipoExpediente_encoded', 'OrganoGestor_encoded', 'Importe']
    
    # Verificar que las columnas existen
    available_features = [col for col in feature_cols if col in df_ml.columns]
    
    if len(available_features) == 0:
        return None, None, "No hay suficientes features para entrenar"
    
    X = df_ml[available_features].fillna(0)
    y = df_ml['Riesgo']
    
    # División train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Entrenar modelo
    modelo = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )
    
    modelo.fit(X_train, y_train)
    
    # Evaluar
    y_pred = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return modelo, accuracy, available_features

def predecir_riesgo(modelo, datos, features):
    """Predice el riesgo de nuevos expedientes"""
    try:
        X = datos[features].fillna(0)
        predicciones = modelo.predict(X)
        probabilidades = modelo.predict_proba(X)
        
        return predicciones, probabilidades
    except Exception as e:
        st.error(f"Error en predicción: {e}")
        return None, None

# ============================================================================
# VISUALIZACIONES
# ============================================================================

def crear_grafico_distribucion_riesgos(df):
    """Crea un gráfico de distribución de riesgos"""
    if 'Riesgo' not in df.columns:
        df['Riesgo'] = df.apply(calcular_riesgo_historico, axis=1)
    
    conteo = df['Riesgo'].value_counts()
    
    colores = {
        'ALTO': '#ef4444',
        'MEDIO': '#f59e0b',
        'BAJO': '#10b981'
    }
    
    fig = go.Figure(data=[go.Pie(
        labels=conteo.index,
        values=conteo.values,
        hole=.5,
        marker=dict(colors=[colores.get(x, '#6b7280') for x in conteo.index]),
        textinfo='label+percent',
        textfont=dict(size=14, color='white', family='Arial Black'),
        hovertemplate='<b>%{label}</b><br>Cantidad: %{value}<br>Porcentaje: %{percent}<extra></extra>'
    )])
    
    fig.update_layout(
        title={
            'text': '🎯 Distribución de Riesgos',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#008C82', 'family': 'Arial Black'}
        },
        showlegend=True,
        height=450,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12)
    )
    
    return fig

def crear_grafico_tendencia_temporal(df):
    """Crea un gráfico de tendencia temporal"""
    if 'Ejercicio' not in df.columns:
        return None
    
    if 'Riesgo' not in df.columns:
        df['Riesgo'] = df.apply(calcular_riesgo_historico, axis=1)
    
    tendencia = df.groupby(['Ejercicio', 'Riesgo']).size().reset_index(name='Cantidad')
    
    fig = px.line(
        tendencia,
        x='Ejercicio',
        y='Cantidad',
        color='Riesgo',
        markers=True,
        color_discrete_map={
            'ALTO': '#ef4444',
            'MEDIO': '#f59e0b',
            'BAJO': '#10b981'
        }
    )
    
    fig.update_layout(
        title={
            'text': '📈 Evolución Temporal de Riesgos',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#008C82', 'family': 'Arial Black'}
        },
        xaxis_title='Ejercicio',
        yaxis_title='Número de Expedientes',
        height=450,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(255,255,255,0.9)',
        font=dict(size=12),
        hovermode='x unified'
    )
    
    return fig

def crear_grafico_organos_gestores(df):
    """Crea un gráfico de expedientes por órgano gestor"""
    if 'OrganoGestor' not in df.columns:
        return None
    
    if 'Riesgo' not in df.columns:
        df['Riesgo'] = df.apply(calcular_riesgo_historico, axis=1)
    
    # Top 10 órganos gestores
    top_organos = df['OrganoGestor'].value_counts().head(10).index
    df_filtrado = df[df['OrganoGestor'].isin(top_organos)]
    
    pivot = df_filtrado.groupby(['OrganoGestor', 'Riesgo']).size().reset_index(name='Cantidad')
    
    fig = px.bar(
        pivot,
        x='OrganoGestor',
        y='Cantidad',
        color='Riesgo',
        barmode='stack',
        color_discrete_map={
            'ALTO': '#ef4444',
            'MEDIO': '#f59e0b',
            'BAJO': '#10b981'
        }
    )
    
    fig.update_layout(
        title={
            'text': '🏢 Top 10 Órganos Gestores por Riesgo',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#008C82', 'family': 'Arial Black'}
        },
        xaxis_title='Órgano Gestor',
        yaxis_title='Cantidad de Expedientes',
        height=450,
        xaxis_tickangle=-45,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(255,255,255,0.9)',
        font=dict(size=11)
    )
    
    return fig

def crear_grafico_importes(df):
    """Crea un gráfico de distribución de importes por riesgo"""
    if 'Importe' not in df.columns:
        return None
    
    if 'Riesgo' not in df.columns:
        df['Riesgo'] = df.apply(calcular_riesgo_historico, axis=1)
    
    fig = px.box(
        df,
        x='Riesgo',
        y='Importe',
        color='Riesgo',
        color_discrete_map={
            'ALTO': '#ef4444',
            'MEDIO': '#f59e0b',
            'BAJO': '#10b981'
        }
    )
    
    fig.update_layout(
        title={
            'text': '💰 Distribución de Importes por Nivel de Riesgo',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#008C82', 'family': 'Arial Black'}
        },
        xaxis_title='Nivel de Riesgo',
        yaxis_title='Importe (€)',
        height=450,
        showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(255,255,255,0.9)'
    )
    
    return fig

# ============================================================================
# APLICACIÓN PRINCIPAL
# ============================================================================

def main():
    # Header personalizado
    st.markdown(f"""
    <div class="main-header">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <div class="header-title">🏛️ Sistema de Fiscalización Inteligente</div>
                <div class="header-subtitle">Diputación de Sevilla - Control Interno con IA</div>
            </div>
            <div>
                {crear_logo_diputacion()}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎛️ Panel de Control")
        st.markdown("---")
        
        pagina = st.radio(
            "Navegación",
            ["📊 Dashboard", "📤 Cargar Datos", "🤖 Modelo IA", "📈 Análisis Avanzado", "📋 Informes"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.markdown("### ℹ️ Información")
        st.info("**Versión:** 1.0.0\n\n**Normativa:** RD 424/2017\n\n**Última actualización:** " + datetime.now().strftime("%d/%m/%Y"))
        
        st.markdown("---")
        st.markdown("### 🆘 Ayuda")
        with st.expander("📖 Guía rápida"):
            st.markdown("""
            1. **Cargar Datos**: Sube tu Excel con datos históricos
            2. **Entrenar Modelo**: La IA aprende de tus datos
            3. **Dashboard**: Visualiza métricas y predicciones
            4. **Análisis**: Explora patrones y tendencias
            """)
    
    # ========================================================================
    # PÁGINA: CARGAR DATOS
    # ========================================================================
    if pagina == "📤 Cargar Datos":
        st.markdown("## 📤 Carga de Datos desde Fiscaliza")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #e0f2f1 0%, #b2dfdb 100%); 
                        padding: 1.5rem; border-radius: 12px; border-left: 5px solid #008C82;">
                <h4 style="color: #004d40; margin-top: 0;">📋 Formato del Archivo Excel</h4>
                <p style="color: #00695c;">El archivo debe contener las siguientes columnas:</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            | Columna | Descripción | Ejemplo |
            |---------|-------------|---------|
            | **Expediente** | Identificador único | EXP-2024-001234 |
            | **Ejercicio** | Año fiscal | 2024 |
            | **TipoExpediente** | Tipo de trámite | Contrato menor |
            | **OrganoGestor** | Departamento | Cultura |
            | **Importe** | Cuantía económica | 15420.50 |
            | **Resultado** | Evaluación | favorable/desfavorable/con_observaciones |
            | **NumObservaciones** | Total observaciones | 3 |
            | **ObsCriticas** | Observaciones críticas | 1 |
            """)
        
        with col2:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%); 
                        padding: 1.5rem; border-radius: 12px; border-left: 5px solid #f57c00;">
                <h4 style="color: #e65100; margin-top: 0;">⚠️ Importante</h4>
                <ul style="color: #ef6c00;">
                    <li>Formato: .xlsx o .xls</li>
                    <li>Sin filas vacías</li>
                    <li>Fechas correctas</li>
                    <li>Importes numéricos</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Subida de archivo
        uploaded_file = st.file_uploader(
            "Arrastra tu archivo Excel aquí o haz clic para seleccionar",
            type=['xlsx', 'xls'],
            help="Sube el archivo exportado desde la aplicación Fiscaliza"
        )
        
        if uploaded_file is not None:
            try:
                with st.spinner('🔄 Procesando archivo...'):
                    # Leer Excel
                    df = pd.read_excel(uploaded_file)
                    
                    # Guardar en session_state
                    st.session_state['df_original'] = df
                    
                    # Calcular riesgo
                    df['Riesgo'] = df.apply(calcular_riesgo_historico, axis=1)
                    st.session_state['df_procesado'] = df
                    
                    st.success(f"✅ ¡Archivo cargado correctamente! {len(df)} expedientes procesados")
                    
                    # Mostrar preview
                    st.markdown("### 👀 Vista Previa de los Datos")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("📁 Total Expedientes", len(df))
                    with col2:
                        st.metric("🔴 Riesgo Alto", len(df[df['Riesgo'] == 'ALTO']))
                    with col3:
                        st.metric("🟡 Riesgo Medio", len(df[df['Riesgo'] == 'MEDIO']))
                    with col4:
                        st.metric("🟢 Riesgo Bajo", len(df[df['Riesgo'] == 'BAJO']))
                    
                    st.dataframe(df.head(20), use_container_width=True, height=400)
                    
                    # Botón para entrenar modelo
                    if st.button("🤖 Entrenar Modelo de IA", type="primary"):
                        with st.spinner('🧠 Entrenando modelo de Machine Learning...'):
                            modelo, accuracy, features = entrenar_modelo(df)
                            
                            if modelo is not None:
                                st.session_state['modelo'] = modelo
                                st.session_state['features'] = features
                                st.session_state['accuracy'] = accuracy
                                
                                st.balloons()
                                st.success(f"🎉 ¡Modelo entrenado con éxito! Precisión: {accuracy*100:.1f}%")
                            else:
                                st.error("❌ No se pudo entrenar el modelo. Verifica los datos.")
            
            except Exception as e:
                st.error(f"❌ Error al procesar el archivo: {e}")
                st.info("💡 Verifica que el formato del Excel sea correcto.")
    
    # ========================================================================
    # PÁGINA: DASHBOARD
    # ========================================================================
    elif pagina == "📊 Dashboard":
        if 'df_procesado' not in st.session_state:
            st.warning("⚠️ No hay datos cargados. Por favor, carga un archivo Excel primero.")
            st.info("👉 Ve a la pestaña **Cargar Datos** para empezar.")
        else:
            df = st.session_state['df_procesado']
            
            # KPIs principales
            st.markdown("### 📊 Métricas Principales")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            
            total = len(df)
            alto = len(df[df['Riesgo'] == 'ALTO'])
            medio = len(df[df['Riesgo'] == 'MEDIO'])
            bajo = len(df[df['Riesgo'] == 'BAJO'])
            
            with col1:
                st.metric("📁 Total Expedientes", f"{total:,}")
            
            with col2:
                st.metric("🔴 Riesgo Alto", f"{alto}", delta=f"{(alto/total*100):.1f}%")
            
            with col3:
                st.metric("🟡 Riesgo Medio", f"{medio}", delta=f"{(medio/total*100):.1f}%")
            
            with col4:
                st.metric("🟢 Riesgo Bajo", f"{bajo}", delta=f"{(bajo/total*100):.1f}%")
            
            with col5:
                if 'accuracy' in st.session_state:
                    st.metric("🎯 Precisión IA", f"{st.session_state['accuracy']*100:.1f}%")
                else:
                    st.metric("🤖 Modelo IA", "No entrenado")
            
            st.markdown("---")
            
            # Gráficos principales
            col1, col2 = st.columns(2)
            
            with col1:
                fig1 = crear_grafico_distribucion_riesgos(df)
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                if 'Ejercicio' in df.columns:
                    fig2 = crear_grafico_tendencia_temporal(df)
                    if fig2:
                        st.plotly_chart(fig2, use_container_width=True)
            
            # Segunda fila de gráficos
            col1, col2 = st.columns(2)
            
            with col1:
                fig3 = crear_grafico_organos_gestores(df)
                if fig3:
                    st.plotly_chart(fig3, use_container_width=True)
            
            with col2:
                fig4 = crear_grafico_importes(df)
                if fig4:
                    st.plotly_chart(fig4, use_container_width=True)
            
            st.markdown("---")
            
            # Tabla de expedientes de alto riesgo
            st.markdown("### 🚨 Expedientes de Alto Riesgo - Atención Prioritaria")
            
            df_alto_riesgo = df[df['Riesgo'] == 'ALTO'].sort_values('Importe', ascending=False) if 'Importe' in df.columns else df[df['Riesgo'] == 'ALTO']
            
            if len(df_alto_riesgo) > 0:
                st.dataframe(df_alto_riesgo.head(20), use_container_width=True, height=400)
                
                # Botón de descarga
                csv = df_alto_riesgo.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Descargar Expedientes Alto Riesgo (CSV)",
                    data=csv,
                    file_name=f"alto_riesgo_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
            else:
                st.success("✅ ¡Excelente! No hay expedientes de alto riesgo.")
    
    # ========================================================================
    # PÁGINA: MODELO IA
    # ========================================================================
    elif pagina == "🤖 Modelo IA":
        st.markdown("## 🤖 Modelo de Inteligencia Artificial")
        
        if 'modelo' in st.session_state:
            modelo = st.session_state['modelo']
            accuracy = st.session_state['accuracy']
            features = st.session_state['features']
            
            st.success(f"✅ Modelo activo - Precisión: {accuracy*100:.1f}%")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("🎯 Precisión del Modelo", f"{accuracy*100:.1f}%")
            with col2:
                st.metric("📊 Features Utilizadas", len(features))
            with col3:
                st.metric("🌳 Algoritmo", "Random Forest")
            
            st.markdown("---")
            
            # Importancia de features
            st.markdown("### 📊 Importancia de Variables")
            
            if hasattr(modelo, 'feature_importances_'):
                importancia = pd.DataFrame({
                    'Variable': features,
                    'Importancia': modelo.feature_importances_
                }).sort_values('Importancia', ascending=False)
                
                fig = px.bar(
                    importancia,
                    x='Importancia',
                    y='Variable',
                    orientation='h',
                    color='Importancia',
                    color_continuous_scale='Teal'
                )
                
                fig.update_layout(
                    title={
                        'text': '🎯 Variables más Relevantes para la Predicción',
                        'x': 0.5,
                        'xanchor': 'center',
                        'font': {'size': 20, 'color': '#008C82'}
                    },
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Predicción manual
            st.markdown("### 🔮 Predicción Individual")
            st.info("Introduce los datos de un expediente para predecir su nivel de riesgo")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                tipo_exp = st.selectbox(
                    "Tipo de Expediente",
                    options=st.session_state['df_original']['TipoExpediente'].unique() if 'TipoExpediente' in st.session_state['df_original'].columns else []
                )
            
            with col2:
                organo = st.selectbox(
                    "Órgano Gestor",
                    options=st.session_state['df_original']['OrganoGestor'].unique() if 'OrganoGestor' in st.session_state['df_original'].columns else []
                )
            
            with col3:
                importe = st.number_input("Importe (€)", min_value=0.0, value=10000.0, step=100.0)
            
            if st.button("🔮 Predecir Riesgo", type="primary"):
                try:
                    df_pred = pd.DataFrame({
                        'TipoExpediente': [tipo_exp],
                        'OrganoGestor': [organo],
                        'Importe': [importe]
                    })
                    
                    df_pred_ml = preparar_datos_ml(df_pred)
                    prediccion, probabilidades = predecir_riesgo(modelo, df_pred_ml, features)
                    
                    if prediccion is not None:
                        riesgo_pred = prediccion[0]
                        prob_max = probabilidades[0].max()
                        
                        st.markdown("---")
                        st.markdown("### 🎯 Resultado de la Predicción")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            color_map = {'ALTO': '#ef4444', 'MEDIO': '#f59e0b', 'BAJO': '#10b981'}
                            
                            st.markdown(f"""
                            <div style="background: linear-gradient(135deg, {color_map[riesgo_pred]} 0%, {color_map[riesgo_pred]}dd 100%);
                                        padding: 2rem; border-radius: 15px; text-align: center; color: white; box-shadow: 0 10px 30px rgba(0,0,0,0.3);">
                                <h2 style="margin: 0; font-size: 3rem;">⚠️</h2>
                                <h3 style="margin: 0.5rem 0;">Riesgo {riesgo_pred}</h3>
                                <p style="margin: 0; font-size: 2rem; font-weight: bold;">{prob_max*100:.1f}%</p>
                                <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">Probabilidad</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col2:
                            clases = modelo.classes_
                            probs = probabilidades[0]
                            
                            fig_prob = go.Figure(data=[go.Bar(
                                x=probs,
                                y=clases,
                                orientation='h',
                                marker=dict(color=[color_map.get(c, '#6b7280') for c in clases]),
                                text=[f"{p*100:.1f}%" for p in probs],
                                textposition='auto'
                            )])
                            
                            fig_prob.update_layout(
                                title="Probabilidades por Nivel",
                                xaxis_title="Probabilidad",
                                yaxis_title="Nivel de Riesgo",
                                height=300
                            )
                            
                            st.plotly_chart(fig_prob, use_container_width=True)
                        
                        st.markdown("---")
                        st.markdown("### 💡 Recomendaciones")
                        
                        if riesgo_pred == 'ALTO':
                            st.error("""
                            **🚨 Atención Prioritaria Requerida:**
                            - Revisión exhaustiva de documentación
                            - Verificación de cumplimiento normativo
                            - Análisis detallado de justificación
                            - Seguimiento continuo del expediente
                            """)
                        elif riesgo_pred == 'MEDIO':
                            st.warning("""
                            **⚠️ Revisión Recomendada:**
                            - Verificar aspectos básicos de cumplimiento
                            - Comprobar documentación esencial
                            - Seguimiento periódico
                            """)
                        else:
                            st.success("""
                            **✅ Riesgo Bajo - Revisión Estándar:**
                            - Fiscalización limitada aplicable
                            - Verificación de requisitos básicos
                            - Proceso normalizado
                            """)
                
                except Exception as e:
                    st.error(f"Error en la predicción: {e}")
        
        else:
            st.warning("⚠️ No hay modelo entrenado. Por favor, carga datos y entrena el modelo primero.")
            st.info("👉 Ve a **Cargar Datos** para empezar.")
    
    # ========================================================================
    # PÁGINA: ANÁLISIS AVANZADO
    # ========================================================================
    elif pagina == "📈 Análisis Avanzado":
        if 'df_procesado' not in st.session_state:
            st.warning("⚠️ No hay datos cargados.")
        else:
            df = st.session_state['df_procesado']
            
            st.markdown("## 📈 Análisis Avanzado de Datos")
            
            tipo_analisis = st.selectbox(
                "Selecciona el tipo de análisis",
                ["Análisis por Tipo de Expediente", "Análisis por Órgano Gestor", 
                 "Análisis de Importes", "Análisis Temporal", "Matriz de Riesgo"]
            )
            
            st.markdown("---")
            
            if tipo_analisis == "Análisis por Tipo de Expediente":
                st.markdown("### 📑 Análisis por Tipo de Expediente")
                
                if 'TipoExpediente' in df.columns:
                    resumen = df.groupby(['TipoExpediente', 'Riesgo']).size().reset_index(name='Cantidad')
                    pivot = resumen.pivot(index='TipoExpediente', columns='Riesgo', values='Cantidad').fillna(0)
                    pivot['Total'] = pivot.sum(axis=1)
                    pivot = pivot.sort_values('Total', ascending=False)
                    
                    st.dataframe(pivot, use_container_width=True)
                    
                    fig = px.sunburst(
                        df,
                        path=['TipoExpediente', 'Riesgo'],
                        color='Riesgo',
                        color_discrete_map={'ALTO': '#ef4444', 'MEDIO': '#f59e0b', 'BAJO': '#10b981'}
                    )
                    
                    fig.update_layout(title="🌞 Distribución Jerárquica: Tipo de Expediente → Riesgo", height=600)
                    st.plotly_chart(fig, use_container_width=True)
            
            elif tipo_analisis == "Análisis por Órgano Gestor":
                st.markdown("### 🏢 Análisis por Órgano Gestor")
                
                if 'OrganoGestor' in df.columns:
                    resumen = df.groupby(['OrganoGestor', 'Riesgo']).agg({
                        'Expediente': 'count',
                        'Importe': 'sum'
                    }).reset_index() if 'Importe' in df.columns else df.groupby(['OrganoGestor', 'Riesgo']).size().reset_index(name='Cantidad')
                    
                    if 'Importe' in df.columns:
                        resumen.columns = ['OrganoGestor', 'Riesgo', 'NumExpedientes', 'ImporteTotal']
                        
                        fig = px.scatter(
                            resumen,
                            x='NumExpedientes',
                            y='ImporteTotal',
                            size='NumExpedientes',
                            color='Riesgo',
                            hover_data=['OrganoGestor'],
                            color_discrete_map={'ALTO': '#ef4444', 'MEDIO': '#f59e0b', 'BAJO': '#10b981'}
                        )
                        
                        fig.update_layout(
                            title="🎯 Relación: Número de Expedientes vs Importe Total",
                            xaxis_title="Número de Expedientes",
                            yaxis_title="Importe Total (€)",
                            height=600
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("#### 🏆 Ranking de Órganos Gestores por Riesgo Alto")
                    
                    ranking = df[df['Riesgo'] == 'ALTO'].groupby('OrganoGestor').size().reset_index(name='ExpedientesAltoRiesgo')
                    ranking = ranking.sort_values('ExpedientesAltoRiesgo', ascending=False).head(10)
                    
                    fig_ranking = px.bar(
                        ranking,
                        x='ExpedientesAltoRiesgo',
                        y='OrganoGestor',
                        orientation='h',
                        color='ExpedientesAltoRiesgo',
                        color_continuous_scale='Reds'
                    )
                    
                    fig_ranking.update_layout(title="Top 10 Órganos con Mayor Número de Expedientes de Alto Riesgo", height=400)
                    st.plotly_chart(fig_ranking, use_container_width=True)
            
            elif tipo_analisis == "Análisis de Importes":
                st.markdown("### 💰 Análisis de Importes")
                
                if 'Importe' in df.columns:
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("💵 Importe Total", f"{df['Importe'].sum():,.2f} €")
                    with col2:
                        st.metric("📊 Importe Medio", f"{df['Importe'].mean():,.2f} €")
                    with col3:
                        st.metric("📈 Importe Mediano", f"{df['Importe'].median():,.2f} €")
                    
                    fig_hist = px.histogram(
                        df,
                        x='Importe',
                        nbins=50,
                        color='Riesgo',
                        marginal='box',
                        color_discrete_map={'ALTO': '#ef4444', 'MEDIO': '#f59e0b', 'BAJO': '#10b981'}
                    )
                    
                    fig_hist.update_layout(
                        title="📊 Distribución de Importes por Nivel de Riesgo",
                        xaxis_title="Importe (€)",
                        yaxis_title="Frecuencia",
                        height=500
                    )
                    
                    st.plotly_chart(fig_hist, use_container_width=True)
                    
                    st.markdown("#### 💰 Importe Acumulado por Nivel de Riesgo")
                    
                    importe_riesgo = df.groupby('Riesgo')['Importe'].sum().reset_index()
                    
                    fig_pie = go.Figure(data=[go.Pie(
                        labels=importe_riesgo['Riesgo'],
                        values=importe_riesgo['Importe'],
                        hole=.4,
                        marker=dict(colors=['#10b981', '#f59e0b', '#ef4444'])
                    )])
                    
                    fig_pie.update_layout(title="Distribución del Importe Total por Riesgo", height=400)
                    st.plotly_chart(fig_pie, use_container_width=True)
            
            elif tipo_analisis == "Análisis Temporal":
                st.markdown("### 📅 Análisis Temporal")
                
                if 'Ejercicio' in df.columns:
                    evolucion = df.groupby(['Ejercicio', 'Riesgo']).size().reset_index(name='Cantidad')
                    
                    fig_area = px.area(
                        evolucion,
                        x='Ejercicio',
                        y='Cantidad',
                        color='Riesgo',
                        color_discrete_map={'ALTO': '#ef4444', 'MEDIO': '#f59e0b', 'BAJO': '#10b981'}
                    )
                    
                    fig_area.update_layout(
                        title="📈 Evolución Temporal de Expedientes por Riesgo",
                        xaxis_title="Ejercicio",
                        yaxis_title="Número de Expedientes",
                        height=500
                    )
                    
                    st.plotly_chart(fig_area, use_container_width=True)
                    
                    st.markdown("#### 📊 Comparativa Interanual")
                    
                    comparativa = df.groupby(['Ejercicio', 'Riesgo']).size().unstack(fill_value=0)
                    comparativa['Total'] = comparativa.sum(axis=1)
                    comparativa['Var %'] = comparativa['Total'].pct_change() * 100
                    
                    st.dataframe(comparativa, use_container_width=True)
                else:
                    st.info("📅 No hay información temporal disponible en los datos.")
            
            elif tipo_analisis == "Matriz de Riesgo":
                st.markdown("### 🎯 Matriz de Riesgo Avanzada")
                
                if 'TipoExpediente' in df.columns and 'Importe' in df.columns:
                    matriz = df.groupby('TipoExpediente').agg({
                        'Expediente': 'count',
                        'Importe': 'mean',
                        'Riesgo': lambda x: (x == 'ALTO').sum()
                    }).reset_index()
                    
                    matriz.columns = ['TipoExpediente', 'Frecuencia', 'ImporteMedio', 'CantidadAltoRiesgo']
                    matriz['ProbabilidadRiesgo'] = matriz['CantidadAltoRiesgo'] / matriz['Frecuencia'] * 100
                    
                    fig_matriz = px.scatter(
                        matriz,
                        x='Frecuencia',
                        y='ImporteMedio',
                        size='CantidadAltoRiesgo',
                        color='ProbabilidadRiesgo',
                        hover_data=['TipoExpediente'],
                        color_continuous_scale='Reds',
                        labels={
                            'Frecuencia': 'Frecuencia de Expedientes',
                            'ImporteMedio': 'Importe Medio (€)',
                            'ProbabilidadRiesgo': '% Riesgo Alto'
                        }
                    )
                    
                    fig_matriz.update_layout(title="🎯 Matriz de Riesgo: Frecuencia vs Impacto Económico", height=600)
                    fig_matriz.add_hline(y=matriz['ImporteMedio'].median(), line_dash="dash", line_color="gray", opacity=0.5)
                    fig_matriz.add_vline(x=matriz['Frecuencia'].median(), line_dash="dash", line_color="gray", opacity=0.5)
                    
                    st.plotly_chart(fig_matriz, use_container_width=True)
    
    # ========================================================================
    # PÁGINA: INFORMES
    # ========================================================================
    elif pagina == "📋 Informes":
        st.markdown("## 📋 Generación de Informes")
        
        if 'df_procesado' not in st.session_state:
            st.warning("⚠️ No hay datos cargados.")
        else:
            df = st.session_state['df_procesado']
            
            st.markdown("### 📄 Selecciona el tipo de informe")
            
            tipo_informe = st.selectbox(
                "Tipo de Informe",
                ["Informe Ejecutivo", "Informe Detallado por Riesgo", 
                 "Informe por Órgano Gestor", "Informe de Tendencias"]
            )
            
            # Filtros
            st.markdown("#### 🔍 Filtros")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if 'Ejercicio' in df.columns:
                    ejercicio_filter = st.multiselect(
                        "Ejercicio",
                        options=sorted(df['Ejercicio'].unique()),
                        default=sorted(df['Ejercicio'].unique())
                    )
                else:
                    ejercicio_filter = None
            
            with col2:
                riesgo_filter = st.multiselect(
                    "Nivel de Riesgo",
                    options=['ALTO', 'MEDIO', 'BAJO'],
                    default=['ALTO', 'MEDIO', 'BAJO']
                )
            
            with col3:
                if 'OrganoGestor' in df.columns:
                    organo_filter = st.multiselect(
                        "Órgano Gestor",
                        options=sorted(df['OrganoGestor'].unique()),
                        default=sorted(df['OrganoGestor'].unique())
                    )
                else:
                    organo_filter = None
            
            # Aplicar filtros
            df_filtrado = df.copy()
            if ejercicio_filter and 'Ejercicio' in df.columns:
                df_filtrado = df_filtrado[df_filtrado['Ejercicio'].isin(ejercicio_filter)]
            df_filtrado = df_filtrado[df_filtrado['Riesgo'].isin(riesgo_filter)]
            if organo_filter and 'OrganoGestor' in df.columns:
                df_filtrado = df_filtrado[df_filtrado['OrganoGestor'].isin(organo_filter)]
            
            st.markdown("---")
            
            # Generar informe
            if tipo_informe == "Informe Ejecutivo":
                st.markdown("### 📊 Informe Ejecutivo de Control Financiero")
                st.markdown(f"**Fecha de generación:** {datetime.now().strftime('%d/%m/%Y %H:%M')}")
                st.markdown(f"**Periodo analizado:** {ejercicio_filter if ejercicio_filter else 'Todos'}")
                
                st.markdown("---")
                
                st.markdown("#### 📋 Resumen Ejecutivo")
                
                total_exp = len(df_filtrado)
                alto_riesgo = len(df_filtrado[df_filtrado['Riesgo'] == 'ALTO'])
                importe_total = df_filtrado['Importe'].sum() if 'Importe' in df_filtrado.columns else 0
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Expedientes", f"{total_exp:,}")
                with col2:
                    st.metric("Alto Riesgo", f"{alto_riesgo}", 
                             delta=f"{alto_riesgo/total_exp*100:.1f}%" if total_exp > 0 else "0%")
                with col3:
                    st.metric("Importe Total", f"{importe_total:,.0f} €")
                with col4:
                    tasa = ((alto_riesgo + len(df_filtrado[df_filtrado['Riesgo'] == 'MEDIO']))/total_exp*100) if total_exp > 0 else 0
                    st.metric("Tasa de Incidencia", f"{tasa:.1f}%")
                
                st.markdown("---")
                
                st.markdown("#### 🔍 Principales Hallazgos")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("##### 🔴 Áreas de Mayor Riesgo")
                    if 'OrganoGestor' in df_filtrado.columns:
                        top_riesgo = df_filtrado[df_filtrado['Riesgo'] == 'ALTO']['OrganoGestor'].value_counts().head(5)
                        for i, (organo, cantidad) in enumerate(top_riesgo.items(), 1):
                            st.markdown(f"{i}. **{organo}**: {cantidad} expedientes")
                
                with col2:
                    st.markdown("##### 💰 Expedientes de Mayor Cuantía en Riesgo")
                    if 'Importe' in df_filtrado.columns:
                        top_importe = df_filtrado[df_filtrado['Riesgo'] == 'ALTO'].nlargest(5, 'Importe')
                        for i, row in enumerate(top_importe.itertuples(), 1):
                            exp_id = row.Expediente if hasattr(row, 'Expediente') else f"Exp-{i}"
                            importe = row.Importe
                            st.markdown(f"{i}. **{exp_id}**: {importe:,.2f} €")
                
                st.markdown("---")
                
                fig1 = crear_grafico_distribucion_riesgos(df_filtrado)
                st.plotly_chart(fig1, use_container_width=True)
                
                st.markdown("---")
                if st.button("📥 Descargar Informe Ejecutivo (Excel)", type="primary"):
                    output = BytesIO()
                    with pd.ExcelWriter(output, engine='openpyxl') as writer:
                        resumen_data = {
                            'Métrica': ['Total Expedientes', 'Alto Riesgo', 'Medio Riesgo', 'Bajo Riesgo', 'Importe Total'],
                            'Valor': [
                                total_exp,
                                alto_riesgo,
                                len(df_filtrado[df_filtrado['Riesgo'] == 'MEDIO']),
                                len(df_filtrado[df_filtrado['Riesgo'] == 'BAJO']),
                                importe_total
                            ]
                        }
                        pd.DataFrame(resumen_data).to_excel(writer, sheet_name='Resumen', index=False)
                        df_filtrado.to_excel(writer, sheet_name='Detalle', index=False)
                    
                    st.download_button(
                        label="💾 Descargar",
                        data=output.getvalue(),
                        file_name=f"informe_ejecutivo_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            
            elif tipo_informe == "Informe Detallado por Riesgo":
                st.markdown("### 🔍 Informe Detallado por Nivel de Riesgo")
                
                for nivel_riesgo in ['ALTO', 'MEDIO', 'BAJO']:
                    if nivel_riesgo in riesgo_filter:
                        df_nivel = df_filtrado[df_filtrado['Riesgo'] == nivel_riesgo]
                        
                        emoji_map = {'ALTO': '🔴', 'MEDIO': '🟡', 'BAJO': '🟢'}
                        color_map = {'ALTO': '#ef4444', 'MEDIO': '#f59e0b', 'BAJO': '#10b981'}
                        
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, {color_map[nivel_riesgo]}20 0%, {color_map[nivel_riesgo]}40 100%); 
                                    padding: 1.5rem; border-radius: 12px; border-left: 5px solid {color_map[nivel_riesgo]}; margin: 1rem 0;">
                            <h3 style="margin: 0; color: {color_map[nivel_riesgo]};">{emoji_map[nivel_riesgo]} Riesgo {nivel_riesgo}</h3>
                            <p style="margin: 0.5rem 0 0 0; font-size: 1.5rem; font-weight: bold;">{len(df_nivel)} expedientes</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if len(df_nivel) > 0:
                            st.dataframe(df_nivel, use_container_width=True, height=300)

if __name__ == "__main__":
    main()