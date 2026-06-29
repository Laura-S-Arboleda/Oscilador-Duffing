import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from typing import Dict, Any, Optional

# Importamos el módulo previamente desarrollado
from stroboscopic import StroboscopicMap


class ChaosAnalyzer:
    """
    Clase para la comparación y análisis de la dinámica del oscilador
    de Duffing bajo distintos parámetros de forzamiento.
    """

    def __init__(self, results_dict: Dict[str, Dict[str, Any]]) -> None:

        self.results = results_dict
        self.fig = None

        # Configuración tipográfica global (artículo científico)
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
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

    def _get_case_label(self, case_key: str) -> str:
        """Método auxiliar para generar etiquetas basadas en F0."""
        f0 = self.results[case_key]["parameters"]["F0"]
        return r'$F_0 = ' + f'{f0}' + r'$'

    def compare_time_series(self) -> plt.Figure:

        fig = plt.figure(figsize=(14, 5))
        gs = GridSpec(1, 3, figure=fig, wspace=0.2)
        
        keys = list(self.results.keys())
        for i, key in enumerate(keys):
            ax = fig.add_subplot(gs[0, i])
            res = self.results[key]
            ax.plot(res["time"], res["position"], color='#1f77b4', linewidth=0.8)
            ax.set_title(self._get_case_label(key))
            ax.set_xlabel(r'Tiempo $t$ [s]')
            if i == 0:
                ax.set_ylabel(r'Posición $x(t)$ [m]')
        
        fig.suptitle(r'Comparación de Series Temporales $x(t)$', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        return fig

    def compare_phase_space(self) -> plt.Figure:
        fig = plt.figure(figsize=(14, 5))
        gs = GridSpec(1, 3, figure=fig, wspace=0.2)
        
        keys = list(self.results.keys())
        for i, key in enumerate(keys):
            ax = fig.add_subplot(gs[0, i])
            res = self.results[key]
            ax.plot(res["position"], res["velocity"], color='#2ca02c', linewidth=0.5, alpha=0.7)
            ax.set_title(self._get_case_label(key))
            ax.set_xlabel(r'Posición $x$ [m]')
            if i == 0:
                ax.set_ylabel(r'Velocidad $v$ [m/s]')
            ax.set_aspect('equal', adjustable='datalim')
            
        fig.suptitle(r'Comparación del Espacio de Fases $(x, v)$', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        return fig

    def compare_energy(self) -> plt.Figure:

        fig = plt.figure(figsize=(14, 5))
        gs = GridSpec(1, 3, figure=fig, wspace=0.2)
        
        keys = list(self.results.keys())
        for i, key in enumerate(keys):
            ax = fig.add_subplot(gs[0, i])
            res = self.results[key]
            ax.plot(res["time"], res["energy"], color='#ff7f0e', linewidth=0.8)
            ax.set_title(self._get_case_label(key))
            ax.set_xlabel(r'Tiempo $t$ [s]')
            if i == 0:
                ax.set_ylabel(r'Energía $E(t)$ [J]')
                
        fig.suptitle(r'Comparación de Energía Mecánica $E(t)$', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        return fig

    def compare_stroboscopic_maps(self) -> plt.Figure:

        fig = plt.figure(figsize=(14, 5))
        gs = GridSpec(1, 3, figure=fig, wspace=0.2)
        
        keys = list(self.results.keys())
        for i, key in enumerate(keys):
            ax = fig.add_subplot(gs[0, i])
            res = self.results[key]
            
            # Instanciar y calcular el mapa
            strobe = StroboscopicMap(
                time=res["time"],
                position=res["position"],
                velocity=res["velocity"],
                omega=res["parameters"]["omega"]
            )
            strobe.compute_map()
            x_n, v_n = strobe.get_points()
            
            ax.scatter(x_n, v_n, s=10, c='#1f3a93', alpha=0.6, edgecolors='none')
            ax.set_title(self._get_case_label(key))
            ax.set_xlabel(r'Posición $x_n$ [m]')
            if i == 0:
                ax.set_ylabel(r'Velocidad $v_n$ [m/s]')
            ax.set_aspect('equal', adjustable='datalim')
            
        fig.suptitle(r'Comparación de Mapas Estroboscópicos', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        return fig

    def summary_statistics(self) -> Dict[str, Dict[str, float]]:

        stats = {}
        for key, res in self.results.items():
            pos = res["position"]
            vel = res["velocity"]
            energy = res["energy"]
            
            stats[key] = {
                "max_pos": float(np.max(pos)),
                "min_pos": float(np.min(pos)),
                "amplitud_max": float(np.max(np.abs(pos))),
                "energia_media": float(np.mean(energy)),
                "energia_max": float(np.max(energy)),
                "energia_min": float(np.min(energy)),
                "std_pos": float(np.std(pos)),
                "std_vel": float(np.std(vel))
            }
        return stats

    def generate_report(self) -> str:

        stats = self.summary_statistics()
        report_lines = [
            "="*60,
            "INFORME DE ANÁLISIS DINÁMICO DEL OSCILADOR DE DUFFING",
            "="*60,
        ]
        
        for key, data in stats.items():
            f0 = self.results[key]["parameters"]["F0"]
            report_lines.append(f"\n>> Análisis para el caso: {key} (F0 = {f0})")
            report_lines.append("-" * 40)
            report_lines.append(f"  - Amplitud máxima de posición: {data['amplitud_max']:.4f} m")
            report_lines.append(f"  - Desviación estándar (posición): {data['std_pos']:.4f}")
            report_lines.append(f"  - Desviación estándar (velocidad): {data['std_vel']:.4f}")
            report_lines.append(f"  - Rango energético: [{data['energia_min']:.4f}, {data['energia_max']:.4f}] J")
            
            # Lógica de interpretación cautelosa
            if f0 == 0:
                report_lines.append("  > Interpretación: Sistema autónomo conservativo. Se espera un")
                report_lines.append("    comportamiento estrictamente periódico con órbitas cerradas.")
            elif f0 < 0.1:
                report_lines.append("  > Interpretación: Forzamiento débil. Las desviaciones estándar")
                report_lines.append("    muestran baja dispersión, consistente con un régimen de")
                report_lines.append("    cuasiperiodicidad (toros KAM).")
            else:
                if data['std_pos'] > 0.5 and (data['energia_max'] - data['energia_min']) > 0.5:
                    report_lines.append("  > Interpretación: Alta dispersión espacial y energética. La")
                    report_lines.append("    amplitud y las desviaciones estándar revelan una mayor")
                    report_lines.append("    complejidad dinámica. Esto sugiere un posible comportamiento")
                    report_lines.append("    caótico, caracterizado por saltos intermitentes entre pozos.")
                else:
                    report_lines.append("  > Interpretación: Forzamiento moderado/fuerte, pero la dinámica")
                    report_lines.append("    podría permanecer en una región regular o de complejidad")
                    report_lines.append("    intermedia (estructura compatible con caos débil).")

        report_lines.append("\n" + "="*60)
        report_lines.append("NOTA: La confirmación definitiva de caos requiere el cálculo de")
        report_lines.append("exponentes de Lyapunov o análisis de estructuras fractales.")
        report_lines.append("="*60)
        
        return "\n".join(report_lines)

