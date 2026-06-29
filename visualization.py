import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from typing import Dict, Any, List, Optional


class DuffingVisualizer:

    def __init__(self, result: Dict[str, Any]) -> None:
 
        self.time = result["time"]
        self.position = result["position"]
        self.velocity = result["velocity"]
        self.energy = result["energy"]
        self.params = result["parameters"]
        self.fig: Optional[plt.Figure] = None

        # ------------------------------------------------------------------
        # Configuración de estilo tipográfico global (estilo científico)
        # ------------------------------------------------------------------
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.4,
            "grid.linestyle": "--",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8
        })

    def plot_position(self, ax: plt.Axes) -> None:

        ax.plot(self.time, self.position, color='#1f77b4', linewidth=1.2, label=r'$x(t)$')
        
        # Marcar los pozos de potencial si el sistema es de doble pozo (k,l > 0)
        if self.params["k"] > 0 and self.params["l"] > 0:
            x_pozo = np.sqrt(self.params["k"] / self.params["l"])
            ax.axhline(x_pozo, color='gray', linestyle=':', alpha=0.6, linewidth=0.8)
            ax.axhline(-x_pozo, color='gray', linestyle=':', alpha=0.6, linewidth=0.8)
            
        ax.set_xlabel(r'Tiempo $t$ [s]')
        ax.set_ylabel(r'Posición $x$ [m]')
        ax.set_title(r'Evolución de la posición')
        ax.legend(loc='upper right', frameon=True, edgecolor='gray')

    def plot_velocity(self, ax: plt.Axes) -> None:

        ax.plot(self.time, self.velocity, color='#d62728', linewidth=1.2, label=r'$v(t)$')
        ax.axhline(0, color='black', linewidth=0.8, alpha=0.5)
        ax.set_xlabel(r'Tiempo $t$ [s]')
        ax.set_ylabel(r'Velocidad $v$ [m/s]')
        ax.set_title(r'Evolución de la velocidad')
        ax.legend(loc='upper right', frameon=True, edgecolor='gray')

    def plot_phase_space(self, ax: plt.Axes) -> None:

        # Usamos un colormap para indicar el avance del tiempo (útil para animaciones)
        sc = ax.scatter(self.position, self.velocity, c=self.time, cmap='viridis', s=2, alpha=0.6)
        
        # Línea continua superpuesta para claridad
        ax.plot(self.position, self.velocity, color='#2ca02c', linewidth=0.5, alpha=0.3)
        
        ax.set_xlabel(r'Posición $x$ [m]')
        ax.set_ylabel(r'Velocidad $v$ [m/s]')
        ax.set_title(r'Espacio de fases $(x, v)$')
        
        # Barra de color para indicar el tiempo
        cbar = plt.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label(r'Tiempo $t$ [s]', rotation=270, labelpad=15)

    def plot_energy(self, ax: plt.Axes) -> None:
 
        ax.plot(self.time, self.energy, color='#ff7f0e', linewidth=1.0, label=r'$E(t)$')
        ax.set_xlabel(r'Tiempo $t$ [s]')
        ax.set_ylabel(r'Energía $E$ [J]')
        ax.set_title(r'Energía mecánica total')
        ax.legend(loc='upper right', frameon=True, edgecolor='gray')

    def create_dashboard(self, figsize: tuple = (12, 8)) -> plt.Figure:
        
        # Configuración de la cuadrícula 2x2
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        gs = GridSpec(2, 2, figure=fig, hspace=0.15, wspace=0.15)

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 0])
        ax4 = fig.add_subplot(gs[1, 1])

        # Llamada a los métodos individuales
        self.plot_position(ax1)
        self.plot_velocity(ax2)
        self.plot_phase_space(ax3)
        self.plot_energy(ax4)

        # Título global de la figura
        f0 = self.params["F0"]
        omega = self.params["omega"]
        title = r'Dashboard del Oscilador de Duffing $\left(F_0 = ' + f'{f0}, ' + r'\omega = ' + f'{omega}' + r'\right)$'
        fig.suptitle(title, fontsize=14, fontweight='bold')

        self.fig = fig
        return fig

    def save_figure(self, filename: str, formats: List[str] = ['png', 'pdf']) -> None:

        if self.fig is None:
            raise RuntimeError("Debe ejecutar create_dashboard() antes de guardar la figura.")
        
        for fmt in formats:
            fname = f"{filename}.{fmt}"
            self.fig.savefig(fname, format=fmt, bbox_inches='tight')
            print(f"[Visualización] Figura guardada como: {fname}")