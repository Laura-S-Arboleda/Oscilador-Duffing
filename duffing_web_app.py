import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import traceback

# Importación de los módulos del proyecto
from duffing_model import DuffingOscillator
from simulations import SimulationManager
from visualization import DuffingVisualizer
from stroboscopic import StroboscopicMap
from chaos_analysis import ChaosAnalyzer

# ========================================================
# CLASE ANIMADOR WEB (BASADA EN PLOTLY)
# ========================================================
class WebDuffingAnimator:

    def __init__(self, result, model):
        self.result = result
        self.model = model
        self.t = result["time"]
        self.x = result["position"]
        self.v = result["velocity"]
        
        # Precompute potential curve (static, never changes)
        self.x_min = np.min(self.x) - 0.5
        self.x_max = np.max(self.x) + 0.5
        self.x_pot = np.linspace(self.x_min, self.x_max, 100)
        self.u_pot = model.potential(self.x_pot)
        
        # Precompute stroboscopic points
        self.period = model.period
        self.dt = result["parameters"]["dt"]
        self.steps_per_period = int(np.round(self.period / self.dt))
        self.strobe_idx = np.arange(0, len(self.t), self.steps_per_period)
        self.strobe_x = self.x[self.strobe_idx]
        self.strobe_v = self.v[self.strobe_idx]
        
        # 150 frames → 15 s a 100 ms/frame. Menos frames = JSON más pequeño = arranque más rápido.
        self.n_frames = 150
        self.frame_duration = 100  # 15000 ms / 150 frames = 100 ms
        self.frame_indices = np.linspace(0, len(self.t) - 1, num=self.n_frames, dtype=int)

        # Precomputar potential del marcador para todos los frame_indices de una sola vez
        self.frame_pot = model.potential(self.x[self.frame_indices])

    def build_figure(self) -> go.Figure:
        """Construye la figura de Plotly con 4 subplots y frames animados."""
        fig = make_subplots(
            rows=2, cols=2, 
            subplot_titles=("Potencial U(x)", "Serie Temporal x(t)", "Espacio de Fases (x,v)", "Mapa Estroboscópico")
        )
        
        # Traza 0: curva U(x) — ESTÁTICA, no se incluye en los frames
        fig.add_trace(go.Scatter(x=self.x_pot, y=self.u_pot, mode='lines', line=dict(color='#314B22', width=3), name='U(x)'), row=1, col=1)
        # Trazas 1-6: dinámicas (actualizadas en cada frame)
        fig.add_trace(go.Scatter(x=[self.x[0]], y=[self.frame_pot[0]], mode='markers', marker=dict(color='#E45756', size=14), name='Partícula'), row=1, col=1)
        fig.add_trace(go.Scatter(x=[self.t[0]], y=[self.x[0]], mode='lines', line=dict(color='#4C78A8', width=2), name='x(t)'), row=1, col=2)
        fig.add_trace(go.Scatter(x=[self.t[0]], y=[self.x[0]], mode='markers', marker=dict(color='#E45756', size=8), name='Instante'), row=1, col=2)
        fig.add_trace(go.Scatter(x=[self.x[0]], y=[self.v[0]], mode='lines', line=dict(color='#54A24B', width=2), name='Trayectoria'), row=2, col=1)
        fig.add_trace(go.Scatter(x=[self.x[0]], y=[self.v[0]], mode='markers', marker=dict(color='#E45756', size=12), name='Estado'), row=2, col=1)
        fig.add_trace(go.Scatter(x=[], y=[], mode='markers', marker=dict(color='#314B22', size=10, opacity=0.7), name='Poincaré'), row=2, col=2)
        
        # Generación de Frames
        # Nota: frame_data solo contiene las 6 trazas DINÁMICAS (índices 1-6).
        # La traza 0 (U(x)) es estática y Plotly la conserva automáticamente entre frames.
        frames = []
        for i, idx in enumerate(self.frame_indices):
            n_strobe = np.searchsorted(self.strobe_idx, idx, side='right')
            current_t = self.t[idx]
            
            frame_data = [
                go.Scatter(x=[self.x[idx]], y=[self.frame_pot[i]], mode='markers', marker=dict(color='#E45756', size=14)),
                go.Scatter(x=self.t[:idx+1], y=self.x[:idx+1], mode='lines', line=dict(color='#4C78A8', width=2)),
                go.Scatter(x=[current_t], y=[self.x[idx]], mode='markers', marker=dict(color='#E45756', size=8)),
                go.Scatter(x=self.x[:idx+1], y=self.v[:idx+1], mode='lines', line=dict(color='#54A24B', width=2)),
                go.Scatter(x=[self.x[idx]], y=[self.v[idx]], mode='markers', marker=dict(color='#E45756', size=12)),
                go.Scatter(x=self.strobe_x[:n_strobe], y=self.strobe_v[:n_strobe], mode='markers', marker=dict(color='#314B22', size=10, opacity=0.7))
            ]
            
            frames.append(go.Frame(
                data=frame_data,
                # traces=[1,2,3,4,5,6] indica a Plotly qué trazas actualizar; la traza 0 queda intacta
                traces=[1, 2, 3, 4, 5, 6],
                name=f'frame_{i}',
                layout=go.Layout(annotations=[dict(
                    text=f"Tiempo físico: {current_t:.2f} s",
                    xref="paper", yref="paper", x=0.5, y=1.05, showarrow=False,
                    font=dict(size=16, color="#314B22")
                )])
            ))
            
        fig.frames = frames
        
        # Configuración de controles interactivos
        fig.update_layout(
            height=800,
            # Márgenes ajustados: más espacio inferior para controles, funciona bien en fullscreen
            margin=dict(l=30, r=30, t=90, b=130),
            showlegend=False,
            annotations=[dict(
                text=f"Tiempo físico: {self.t[0]:.2f} s",
                xref="paper", yref="paper", x=0.5, y=1.05, showarrow=False,
                font=dict(size=16, color="#314B22")
            )],
            updatemenus=[dict(
                type="buttons",
                direction="left",
                x=0.15,
                xanchor="right",
                y=-0.13,
                yanchor="top",
                pad=dict(r=10, t=10),
                buttons=[
                    # redraw=False en Play: los ejes son fijos, no hace falta redibujar el layout completo
                    dict(label="▶ Reproducir", method="animate", args=[None, dict(frame=dict(duration=self.frame_duration, redraw=False), fromcurrent=True, transition=dict(duration=0))]),
                    dict(label="⏸ Pausar", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                    dict(label="⏹ Reiniciar", method="animate", args=[['frame_0'], dict(frame=dict(duration=0, redraw=False), mode="immediate")])
                ]
            )],
            sliders=[dict(
                active=0,
                xanchor="left",
                yanchor="top",
                x=0.15,
                y=-0.05,
                len=0.85,
                pad=dict(b=10, t=10),
                currentvalue=dict(prefix="Paso: ", font=dict(size=12)),
                # redraw=False en el slider: igual que en Play, los ejes fijos no lo necesitan
                steps=[dict(label=str(i), method="animate", args=[[f'frame_{i}'], dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))]) for i in range(self.n_frames)]
            )]
        )
        
        # Configuración de ejes (Fijos para evitar saltos visuales)
        fig.update_xaxes(title_text="x [m]", range=[self.x_min, self.x_max], row=1, col=1)
        fig.update_yaxes(title_text="U [J]", range=[np.min(self.u_pot)-0.2, np.max(self.u_pot)+0.5], row=1, col=1)
        fig.update_xaxes(title_text="t [s]", range=[self.t[0], self.t[-1]], row=1, col=2)
        fig.update_yaxes(title_text="x [m]", range=[np.min(self.x)-0.2, np.max(self.x)+0.2], row=1, col=2)
        fig.update_xaxes(title_text="x [m]", range=[np.min(self.x)-0.2, np.max(self.x)+0.2], row=2, col=1)
        fig.update_yaxes(title_text="v [m/s]", range=[np.min(self.v)-0.2, np.max(self.v)+0.2], row=2, col=1)
        fig.update_xaxes(title_text="x_n [m]", range=[np.min(self.x)-0.2, np.max(self.x)+0.2], row=2, col=2)
        fig.update_yaxes(title_text="v_n [m/s]", range=[np.min(self.v)-0.2, np.max(self.v)+0.2], row=2, col=2)
        
        return fig

# ========================================================
# 1. CONFIGURACIÓN DE LA PÁGINA Y ESTILOS VISUALES
# ========================================================

st.set_page_config(
    page_title="Simulador del Oscilador de Duffing",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded"
)

def local_css(file_name=None):
    st.markdown("""
    <style>
        :root {
            --primary-color: #314B22;
            --background-color: #ffffff;
            --secondary-background-color: #f4f6f4;
            --text-color: #1f2a1b;
            --font: 'Segoe UI', 'Inter', sans-serif;
        }
        body { font-family: var(--font); color: var(--text-color); background-color: var(--background-color); }
        section[data-testid="stSidebar"] { background-color: #314B22; color: #ffffff; }
        section[data-testid="stSidebar"] .stMarkdown, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] .stSelectbox > div > div { color: #e8efe6 !important; }
        h1, h2, h3 { color: var(--primary-color) !important; font-weight: 700 !important; }
        .stAlert, .stInfo, .stSuccess { border-radius: 8px; }
        .stTabs [data-baseweb="tab-list"] { gap: 20px; }
        .stTabs [data-baseweb="tab"] { padding: 10px 20px; border-radius: 8px 8px 0 0; border-bottom: 3px solid transparent; }
        .stTabs [aria-selected="true"] { border-bottom: 3px solid #314B22; color: #314B22; font-weight: bold; }
        div[data-testid="stMetric"] { background-color: #f8faf6; border: 1px solid #e0e5dd; border-radius: 10px; padding: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

# ========================================================
# 2. INICIALIZACIÓN DEL ESTADO (SESSION STATE)
# ========================================================
if 'simulation_run' not in st.session_state:
    st.session_state.simulation_run = False
    st.session_state.current_result = None
    st.session_state.current_model = None
    st.session_state.analysis_done = False
    st.session_state.analysis_report = ""
    st.session_state.analysis_stats = None

# ========================================================
# 3. ENCABEZADO DE LA APLICACIÓN
# ========================================================
st.markdown("<h1 style='text-align: center;'>Simulador Numérico del Oscilador de Duffing</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: #666;'>Sami Gruezo, Valeria Sabogal, Laura Arboleda– Métodos Numéricos</h3>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; margin-bottom: 30px; color: #444;'>
    Análisis de dinámica no lineal, transición al caos y mapas estroboscópicos 
    en un sistema Hamiltoniano forzado, basado en Vieira et al. (2024).
</div>
""", unsafe_allow_html=True)

# ========================================================
# 4. BARRA LATERAL (SIDEBAR) - CONFIGURACIÓN
# ========================================================
st.sidebar.header("⚙️ Configuración del Sistema")

st.sidebar.subheader("Selección Rápida de Escenario")
scenario = st.sidebar.selectbox(
    "Escoja un caso predefinido:",
    ["Caso A: Autónomo (F0=0)", "Caso B: Forzamiento Débil (F0=0.003)", "Caso C: Forzamiento Fuerte (F0=1.0)"]
)

if "Caso A" in scenario:
    default_F0, default_tf, desc = 0.0, 50.0, "Sistema conservativo puro. Movimiento periódico cerrado."
elif "Caso B" in scenario:
    default_F0, default_tf, desc = 0.003, 200.0, "Perturbación leve. Aparición de toros KAM (cuasiperiodicidad)."
else:
    default_F0, default_tf, desc = 1.0, 500.0, "Perturbación fuerte. Ruptura de toros y posible transición al caos."

st.sidebar.info(desc)

st.sidebar.subheader("Parámetros Editables")
col1, col2 = st.sidebar.columns(2)
with col1:
    m = st.number_input("Masa (m) [kg]", min_value=0.1, value=1.0, step=0.1)
    k = st.number_input("Rigidez (k) [N/m]", value=1.0, step=0.1)
    l = st.number_input("No linealidad (l)", value=1.0, step=0.1)
    F0 = st.number_input("Amplitud F0 [N]", value=default_F0, step=0.001, format="%.3f")
with col2:
    omega = st.number_input("Frecuencia omega [rad/s]", value=1.2, step=0.1)
    dt = st.number_input("Paso dt [s]", min_value=0.001, value=0.01, step=0.001, format="%.3f")
    tf = st.number_input("Tiempo final tf [s]", value=default_tf, step=10.0)
    x0 = st.number_input("Posición inicial x0", value=0.5, step=0.1)

v0 = st.sidebar.number_input("Velocidad inicial v0", value=0.0, step=0.1)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("🚀 Ejecutar Simulación", use_container_width=True)

# ========================================================
# 5. LÓGICA DE EJECUCIÓN DE LA SIMULACIÓN
# ========================================================
if run_btn:
    try:
        with st.spinner('Integrando con RK4... Esto puede tardar unos segundos.'):
            if m <= 0: raise ValueError("La masa debe ser positiva.")
            if dt <= 0: raise ValueError("El paso dt debe ser positivo.")
            if tf <= 0: raise ValueError("El tiempo final debe ser positivo.")
            
            manager = SimulationManager()
            initial_state = np.array([x0, v0], dtype=np.float64)
            result = manager.run_simulation(
                m=m, k=k, l=l, F0=F0, omega=omega, dt=dt, t0=0.0, tf=tf,
                initial_state=initial_state
            )
            model = DuffingOscillator(m=m, k=k, l=l, F0=F0, omega=omega)
            
            st.session_state.current_result = result
            st.session_state.current_model = model
            st.session_state.simulation_run = True
            st.session_state.analysis_done = False 
            
        st.toast("✅ Simulación completada. Animación lista.", icon="✅")
        
    except Exception as e:
        st.error(f"Ocurrió un error durante la simulación: {str(e)}")
        st.session_state.simulation_run = False

# ========================================================
# 6. PANEL PRINCIPAL CON PESTAÑAS (TABS)
# ========================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Simulación", 
    "📈 Dashboard Científico", 
    "⏱️ Mapa Estroboscópico", 
    "🌪️ Análisis Dinámico", 
    "🎬 Animación Interactiva", 
    "📚 Fundamento Teórico"
])

# ---------------- TAB 1: Simulación ----------------
with tab1:
    if not st.session_state.simulation_run:
        st.info("👈 Configure los parámetros en la barra lateral y presione 'Ejecutar Simulación' para comenzar.")
    else:
        res = st.session_state.current_result
        mdl = st.session_state.current_model
        
        st.markdown("### Resumen de la Ejecución")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Estado del Sistema", "Forzado" if mdl.forced else "Autónomo")
        col2.metric("Período de Forzamiento (T)", f"{mdl.period:.3f} s" if mdl.period != np.inf else "∞")
        col3.metric("Pasos RK4 Calculados", f"{len(res['time']):,}")
        col4.metric("Energía Inicial", f"{res['energy'][0]:.3f} J")
        
        with st.expander("Ver parámetros detallados"):
            st.json(res["parameters"])

# ---------------- TAB 2: Dashboard Científico ----------------
with tab2:
    if not st.session_state.simulation_run:
        st.warning("No hay datos de simulación disponibles. Ejecute una simulación primero.")
    else:
        st.markdown("### Dashboard Científico de 4 Paneles")
        try:
            visualizer = DuffingVisualizer(st.session_state.current_result)
            fig = visualizer.create_dashboard(figsize=(12, 8))
            st.pyplot(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error al generar el dashboard: {e}")

# ---------------- TAB 3: Mapa Estroboscópico ----------------
with tab3:
    if not st.session_state.simulation_run:
        st.warning("No hay datos de simulación disponibles. Ejecute una simulación primero.")
    else:
        st.markdown("### Mapa Estroboscópico (Sección de Poincaré)")
        try:
            res = st.session_state.current_result
            strobe = StroboscopicMap(
                time=res["time"], position=res["position"], 
                velocity=res["velocity"], omega=res["parameters"]["omega"]
            )
            strobe.compute_map()
            fig_strobe = strobe.plot_map(figsize=(8, 6))
            st.pyplot(fig_strobe, use_container_width=True)
            
            st.markdown("### Estadísticas del Mapa")
            stats = strobe.statistics()
            c1, c2, c3 = st.columns(3)
            c1.metric("Puntos Extraídos", stats['n_points'])
            c2.metric("Rango de Posición (x)", f"[{stats['x_range'][0]:.3f}, {stats['x_range'][1]:.3f}]")
            c3.metric("Rango de Velocidad (v)", f"[{stats['v_range'][0]:.3f}, {stats['v_range'][1]:.3f}]")
            
        except Exception as e:
            st.error(f"Error al generar el mapa estroboscópico: {e}")

# ---------------- TAB 4: Análisis Dinámico ----------------
with tab4:
    st.markdown("### Análisis Comparativo de Regímenes Dinámicos")
    st.info("Este análisis ejecuta los 3 casos canónicos en segundo plano para comparar la transición al caos.")
    
    if st.button("🔬 Generar Análisis Comparativo Completo"):
        with st.spinner("Ejecutando 3 simulaciones (A, B y C) y analizando caos..."):
            try:
                manager = SimulationManager()
                manager.run_case_autonomous(tf=200.0, dt=0.01)
                manager.run_case_weak_forcing(tf=200.0, dt=0.01)
                manager.run_case_strong_forcing(tf=200.0, dt=0.01)
                
                analyzer = ChaosAnalyzer(manager.results)
                
                st.session_state.analysis_report = analyzer.generate_report()
                st.session_state.analysis_stats = analyzer.summary_statistics()
                st.session_state.analysis_done = True
                st.toast("Análisis completado.")
            except Exception as e:
                st.error(f"Error en el análisis: {e}")
                st.session_state.analysis_done = False

    if st.session_state.analysis_done:
        st.subheader("Reporte Automático de Interpretación")
        st.code(st.session_state.analysis_report, language='text')
        
        st.subheader("Estadísticas Comparativas")
        stats_df = {
            "Caso": [], "F0": [], "Amplitud Max": [], "Std Pos": [], "Std Vel": [], "E Max": []
        }
        
        f0_map = {
            "autonomous": 0.0,
            "weak_forcing": 0.003,
            "strong_forcing": 1.0
        }
        
        for key, data in st.session_state.analysis_stats.items():
            stats_df["Caso"].append(key)
            stats_df["F0"].append(f0_map.get(key, "N/A"))
            stats_df["Amplitud Max"].append(data['amplitud_max'])
            stats_df["Std Pos"].append(data['std_pos'])
            stats_df["Std Vel"].append(data['std_vel'])
            stats_df["E Max"].append(data['energia_max'])
        
        st.dataframe(stats_df, use_container_width=True)
    else:
        st.write("Presione el botón superior para generar el análisis.")


# ---------------- TAB 5: Animación Interactiva (Plotly) ----------------
with tab5:
    if not st.session_state.simulation_run:
        st.warning("No hay datos de simulación disponibles. Ejecute una simulación primero.")
    else:
        st.markdown("### Animación Científica Interactiva")
        st.info("🔼 **Pantalla completa:** Usa el ícono de la esquina superior derecha del gráfico. Los controles seguirán funcionando.")
        
        try:
            # Instanciar el animador web y construir la figura
            web_animator = WebDuffingAnimator(st.session_state.current_result, st.session_state.current_model)
            fig_plotly = web_animator.build_figure()
            
            st.plotly_chart(fig_plotly, use_container_width=True, config={
                'scrollZoom': True,
                'displayModeBar': True,
                'displaylogo': False,
                'modeBarButtonsToAdd': ['fullscreen']
            })

            # --- FIX FULLSCREEN ---
            # Cuando Plotly entra en fullscreen mueve el elemento <div> fuera del iframe
            # de Streamlit, rompiendo la conexión con el motor de animación.
            # Este script escucha el evento fullscreenchange y, si el gráfico está en
            # fullscreen, vuelve a conectar los botones de Plotly al objeto gd interno,
            # de modo que Play/Pausa/Reiniciar y el slider siguen funcionando.
            st.components.v1.html("""
<script>
(function() {
    function fixPlotlyFullscreen() {
        // El div de Plotly en fullscreen pierde la referencia al objeto gd.
        // Lo recuperamos desde _fullDiv, que Plotly.js usa internamente.
        document.addEventListener('fullscreenchange', function() {
            const fullEl = document.fullscreenElement;
            if (!fullEl) return;  // saliendo de fullscreen → nada que hacer

            // Buscar el div de Plotly dentro del elemento en fullscreen
            const plotDiv = fullEl.classList.contains('js-plotly-plot')
                ? fullEl
                : fullEl.querySelector('.js-plotly-plot');

            if (!plotDiv || !plotDiv._fullLayout) return;

            // Forzar que Plotly reconecte los controles al objeto gd
            if (window.Plotly) {
                Plotly.relayout(plotDiv, {});
            }
        });
    }

    // Ejecutar cuando el DOM esté listo
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', fixPlotlyFullscreen);
    } else {
        fixPlotlyFullscreen();
    }
})();
</script>
""", height=0)
            
        except Exception as e:
            st.error(f"Error al generar la animación interactiva: {e}")
            st.error(traceback.format_exc())

# ---------------- TAB 6: Fundamento Teórico ----------------
with tab6:
    st.markdown("### Fundamento Teórico y Matemático")
    st.markdown("Esta sección documenta la base matemática del proyecto.")
    
    with st.expander("1. Ecuación de Duffing"):
        st.write("El oscilador de Duffing es un modelo matemático que describe el movimiento de un oscilador no lineal.")
        st.latex(r"m \ddot{x} - k x + l x^3 = F_0 \cos(\omega t)")
        
    with st.expander("2. Potencial de Duffing"):
        st.write("La fuerza derivada de un potencial de doble pozo:")
        st.latex(r"U(x) = -\frac{1}{2} k x^2 + \frac{1}{4} l x^4")
        
    with st.expander("3. Método de Integración RK4"):
        st.write("Para resolver la EDO numéricamente, se utiliza el método de Runge-Kutta de cuarto orden (RK4).")
        
    with st.expander("4. Mapas Estroboscópicos"):
        st.write("Un mapa estroboscópico es un tipo de sección de Poincaré para sistemas no autónomos periódicos.")
        st.latex(r"(x_n, v_n) = (x(nT), v(nT))")
        
    with st.expander("5. Desarrollo de la sección 2.2 del artículo y Ecuación (19)"):
        st.info("[Marcador de posición] Aquí se debe incluir la deducción específica detallada en la sección 2.2 del artículo de Vieira et al. (2024).")