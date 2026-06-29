import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Any, Optional


class StroboscopicMap:

    def __init__(
        self,
        time: np.ndarray,
        position: np.ndarray,
        velocity: np.ndarray,
        omega: float
    ) -> None:

        # ------------------------------------------------------------------
        # Validaciones de robustez
        # ------------------------------------------------------------------
        if omega <= 0:
            raise ValueError(f"omega debe ser estrictamente positivo. Se recibió {omega}.")
        
        if not (len(time) == len(position) == len(velocity)):
            raise ValueError(
                f"Los vectores deben tener la misma longitud. "
                f"Recibido: time={len(time)}, pos={len(position)}, vel={len(velocity)}."
            )

        self.time = np.asarray(time)
        self.position = np.asarray(position)
        self.velocity = np.asarray(velocity)
        self.omega = omega
        
        # Inicialización de atributos
        self.period: float = 2.0 * np.pi / self.omega
        self.x_strobe: Optional[np.ndarray] = None
        self.v_strobe: Optional[np.ndarray] = None
        self.fig: Optional[plt.Figure] = None

    def compute_map(self) -> None:
 
        # Calcular dt promedio (asume paso uniforme, típico en RK4)
        dt = np.mean(np.diff(self.time))
        steps_per_period = int(np.round(self.period / dt))

        if steps_per_period == 0:
            raise ValueError(
                "El paso de tiempo dt es demasiado grande para resolver el período T. "
                "No se pueden extraer puntos estroboscópicos."
            )

        # Extraer puntos usando strides (mucho más rápido y preciso que buscar t % T == 0)
        # Omitimos el último punto si no completa un período exacto.
        n_points = int(np.floor(len(self.time) / steps_per_period))
        
        self.x_strobe = self.position[:n_points * steps_per_period:steps_per_period]
        self.v_strobe = self.velocity[:n_points * steps_per_period:steps_per_period]

        if len(self.x_strobe) < 2:
            print(f"[Advertencia] Solo se extrajeron {len(self.x_strobe)} puntos. "
                  "Considere simular un tiempo final 'tf' más largo.")

    def get_points(self) -> Tuple[np.ndarray, np.ndarray]:

        if self.x_strobe is None or self.v_strobe is None:
            raise RuntimeError("Debe ejecutar compute_map() antes de obtener los puntos.")
        return self.x_strobe, self.v_strobe

    def plot_map(self, figsize: tuple = (8, 6)) -> plt.Figure:

        if self.x_strobe is None:
            raise RuntimeError("Debe ejecutar compute_map() antes de graficar.")

        # Configuración de estilo tipográfico (artículo científico)
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.titlesize": 15,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8
        })

        fig, ax = plt.subplots(figsize=figsize)
        
        # Graficar puntos discretos
        # Usamos un marcador pequeño y un color sobrio (azul marino)
        ax.scatter(
            self.x_strobe, self.v_strobe, 
            s=15, c='#1f3a93', alpha=0.7, edgecolors='none'
        )

        ax.set_xlabel(r'Posición estroboscópica $x_n$')
        ax.set_ylabel(r'Velocidad estroboscópica $v_n$')
        ax.set_title(r'Mapa estroboscópico (Sección de Poincaré)')
        
        # Asegurar relación de aspecto cuadrada para no distorsionar el atractor
        ax.set_aspect('equal', adjustable='datalim')
        
        self.fig = fig
        return fig

    def save_map(self, filename: str, formats: list = ['png', 'pdf']) -> None:

        if self.fig is None:
            raise RuntimeError("Debe ejecutar plot_map() antes de guardar.")
        
        for fmt in formats:
            fname = f"{filename}.{fmt}"
            self.fig.savefig(fname, format=fmt, bbox_inches='tight')
            print(f"[Stroboscopic] Mapa guardado como: {fname}")

    def statistics(self) -> Dict[str, Any]:
    
        if self.x_strobe is None:
            raise RuntimeError("Debe ejecutar compute_map() antes de calcular estadísticas.")

        stats = {
            "n_points": len(self.x_strobe),
            "x_range": (float(np.min(self.x_strobe)), float(np.max(self.x_strobe))),
            "v_range": (float(np.min(self.v_strobe)), float(np.max(self.v_strobe))),
            "x_mean": float(np.mean(self.x_strobe)),
            "v_mean": float(np.mean(self.v_strobe)),
            "x_std": float(np.std(self.x_strobe)),
            "v_std": float(np.std(self.v_strobe))
        }
        return stats