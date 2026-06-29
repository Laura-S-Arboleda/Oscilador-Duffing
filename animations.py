import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from typing import Dict, Any, Optional, List

# Asumimos que DuffingOscillator está disponible para usar sus métodos
from duffing_model import DuffingOscillator


class DuffingAnimator:


    def __init__(self, simulation_result: Dict[str, Any], model: DuffingOscillator) -> None:

        # ------------------------------------------------------------------
        # 1. Validaciones de robustez
        # ------------------------------------------------------------------
        required_keys = ["time", "position", "velocity", "parameters"]
        for key in required_keys:
            if key not in simulation_result:
                raise ValueError(f"El diccionario de resultados debe contener la clave '{key}'.")

        if not (len(simulation_result["time"]) == len(simulation_result["position"]) == len(simulation_result["velocity"])):
            raise ValueError("Los vectores de tiempo, posición y velocidad deben tener la misma longitud.")

        if model.omega <= 0:
            raise ValueError("omega debe ser estrictamente positivo para definir un período estroboscópico.")

        # ------------------------------------------------------------------
        # 2. Almacenamiento de datos
        # ------------------------------------------------------------------
        self.model = model
        self.time = np.asarray(simulation_result["time"])
        self.position = np.asarray(simulation_result["position"])
        self.velocity = np.asarray(simulation_result["velocity"])
        self.omega = simulation_result["parameters"]["omega"]
        self.period = 2.0 * np.pi / self.omega

        # ------------------------------------------------------------------
        # 3. Optimización de frames
        # ------------------------------------------------------------------
        # Para evitar que Matplotlib colapse con decenas de miles de puntos,
        # limitamos la animación a un máximo de ~2000 frames usando strides.
        self.max_frames = 2000
        total_points = len(self.time)
        self.frame_step = max(1, total_points // self.max_frames)
        self.n_frames = total_points // self.frame_step

        # ------------------------------------------------------------------
        # 4. Detección de puntos estroboscópicos
        # ------------------------------------------------------------------
        dt = np.mean(np.diff(self.time))
        steps_per_period = int(np.round(self.period / dt))
        # Máscara booleana: True cuando el índice corresponde a un múltiplo de T
        self.is_strobe = np.zeros(total_points, dtype=bool)
        self.is_strobe[::steps_per_period] = True

        # Lista para almacenar los puntos estroboscópicos acumulados
        self.strobe_points: List[List[float]] = []

        # ------------------------------------------------------------------
        # 5. Configuración de estilo científico
        # ------------------------------------------------------------------
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8
        })

        self.fig: Optional[plt.Figure] = None
        self.axes: Dict[str, plt.Axes] = {}
        self.artists: Dict[str, Any] = {}

    def setup_figure(self) -> None:

        self.fig = plt.figure(figsize=(12, 8))
        gs = GridSpec(2, 2, figure=self.fig, hspace=0.3, wspace=0.25)

        # --- Panel 1: Potencial ---
        ax1 = self.fig.add_subplot(gs[0, 0])
        x_min, x_max = np.min(self.position) - 0.5, np.max(self.position) + 0.5
        x_vals = np.linspace(x_min, x_max, 400)
        u_vals = self.model.potential(x_vals)
        ax1.plot(x_vals, u_vals, color='black', linewidth=1.5, label=r'$U(x)$')
        # Marcar equilibrios
        equilibria = self.model.equilibrium_points()
        u_eq = self.model.potential(equilibria)
        ax1.scatter(equilibria, u_eq, color='gray', marker='o', zorder=5, label='Equilibrios')
        ax1.set_title(r'Energía Potencial $U(x)$')
        ax1.set_xlabel(r'Posición $x$ [m]')
        ax1.set_ylabel(r'Energía $U$ [J]')
        ax1.legend(loc='upper center', frameon=True, edgecolor='gray')
        self.axes['potential'] = ax1

        # --- Panel 2: Posición vs Tiempo ---
        ax2 = self.fig.add_subplot(gs[0, 1])
        ax2.set_title(r'Serie Temporal $x(t)$')
        ax2.set_xlabel(r'Tiempo $t$ [s]')
        ax2.set_ylabel(r'Posición $x$ [m]')
        ax2.set_xlim(self.time[0], self.time[-1])
        ax2.set_ylim(np.min(self.position) - 0.2, np.max(self.position) + 0.2)
        self.axes['time'] = ax2

        # --- Panel 3: Espacio de Fases ---
        ax3 = self.fig.add_subplot(gs[1, 0])
        ax3.set_title(r'Espacio de Fases $(x, v)$')
        ax3.set_xlabel(r'Posición $x$ [m]')
        ax3.set_ylabel(r'Velocidad $v$ [m/s]')
        ax3.set_xlim(np.min(self.position) - 0.2, np.max(self.position) + 0.2)
        ax3.set_ylim(np.min(self.velocity) - 0.2, np.max(self.velocity) + 0.2)
        self.axes['phase'] = ax3

        # --- Panel 4: Mapa Estroboscópico ---
        ax4 = self.fig.add_subplot(gs[1, 1])
        ax4.set_title(r'Mapa Estroboscópico (Sección de Poincaré)')
        ax4.set_xlabel(r'Posición $x_n$ [m]')
        ax4.set_ylabel(r'Velocidad $v_n$ [m/s]')
        # Usamos los mismos límites que el espacio de fases para comparación directa
        ax4.set_xlim(ax3.get_xlim())
        ax4.set_ylim(ax3.get_ylim())
        ax4.set_aspect('equal', adjustable='datalim')
        self.axes['strobe'] = ax4

    def initialize_animation(self) -> List[Any]:
        # Partícula en el potencial
        self.artists['particle'], = self.axes['potential'].plot([], [], 'ro', markersize=8, zorder=10)
        
        # Línea temporal y marcador
        self.artists['time_line'], = self.axes['time'].plot([], [], color='#1f77b4', linewidth=1.2)
        self.artists['time_marker'], = self.axes['time'].plot([], [], 'ro', markersize=6)
        
        # Trayectoria en espacio de fases y marcador
        self.artists['phase_line'], = self.axes['phase'].plot([], [], color='#2ca02c', linewidth=0.8, alpha=0.8)
        self.artists['phase_marker'], = self.axes['phase'].plot([], [], 'ro', markersize=6)
        
        # Mapa estroboscópico (scatter)
        self.artists['strobe_scatter'] = self.axes['strobe'].scatter([], [], s=25, c='#1f3a93', alpha=0.7, edgecolors='none')

        # Limpiar puntos estroboscópicos almacenados al iniciar
        self.strobe_points = []

        return list(self.artists.values())

    def update(self, frame: int) -> List[Any]:


        # Índice real en el arreglo de datos
        idx = frame * self.frame_step
        if idx >= len(self.time):
            idx = len(self.time) - 1

        t = self.time[idx]
        x = self.position[idx]
        v = self.velocity[idx]
        u = self.model.potential(x)

        # 1. Actualizar partícula sobre el potencial
        self.artists['particle'].set_data([x], [u])

        # 2. Actualizar serie temporal
        self.artists['time_line'].set_data(self.time[:idx], self.position[:idx])
        self.artists['time_marker'].set_data([t], [x])

        # 3. Actualizar espacio de fases
        self.artists['phase_line'].set_data(self.position[:idx], self.velocity[:idx])
        self.artists['phase_marker'].set_data([x], [v])

        # 4. Actualizar mapa estroboscópico
        if self.is_strobe[idx]:
            self.strobe_points.append([x, v])
        
        if len(self.strobe_points) > 0:
            pts = np.array(self.strobe_points)
            self.artists['strobe_scatter'].set_offsets(pts)

        return list(self.artists.values())

    def animate(self, interval: int = 30) -> animation.FuncAnimation:

        if self.fig is None:
            self.setup_figure()

        self.anim = animation.FuncAnimation(
            fig=self.fig,
            func=self.update,
            frames=self.n_frames,
            init_func=self.initialize_animation,
            interval=interval,
            blit=True,
            repeat=False
        )
        return self.anim

    def save_animation(self, filename: str, format: str = 'mp4', fps: int = 30) -> None:

        if not hasattr(self, 'anim'):
            self.animate()

        print(f"[Animación] Guardando como {filename}.{format}... (esto puede tardar)")
        try:
            if format == 'mp4':
                # Requiere ffmpeg instalado en el sistema
                writer = animation.FFMpegWriter(fps=fps, bitrate=5000)
                self.anim.save(f"{filename}.mp4", writer=writer)
            elif format == 'gif':
                # Requiere pillow o imagemagick
                writer = animation.PillowWriter(fps=fps)
                self.anim.save(f"{filename}.gif", writer=writer)
            else:
                print(f"Formato '{format}' no soportado. Use 'mp4' o 'gif'.")
                return
            print(f"[Animación] Guardado completado.")
        except Exception as e:
            print(f"\n[ERROR] No se pudo guardar la animación: {e}")
            if format == 'mp4':
                print("Consejo: Para guardar en MP4 necesitas tener 'ffmpeg' instalado en tu sistema.")
                print("Si no lo tienes, intenta guardar en formato 'gif'.")

