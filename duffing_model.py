import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Tipo de alias para claridad semántica en las firmas de métodos
# ---------------------------------------------------------------------------
State = NDArray[np.float64]   # Vector de estado: [x, v]


class DuffingOscillator:

    def __init__(
        self,
        m: float,
        k: float,
        l: float,
        F0: float,
        omega: float,
    ) -> None:

        if m <= 0:
            raise ValueError(
                f"La masa m debe ser estrictamente positiva. Se recibió m={m}."
            )

        # ------------------------------------------------------------------
        # Almacenamiento de parámetros como atributos de instancia.
        # Se usan nombres cortos (m, k, l, F0, omega) para mantener
        # correspondencia directa con la notación del artículo fuente.
        # ------------------------------------------------------------------
        self.m: float = m          # Masa [kg]
        self.k: float = k          # Rigidez lineal [N/m]
        self.l: float = l          # No-linealidad cúbica [N/m³]
        self.F0: float = F0        # Amplitud de fuerza externa [N]
        self.omega: float = omega  # Frecuencia de excitación [rad/s]

        # ------------------------------------------------------------------
        # Período de la fuerza externa: T = 2π/ω.
        # Protección frente a omega ≈ 0: en ese caso no existe un período
        # finito bien definido (fuerza constante o nula), por lo que se
        # asigna +inf. Esto evita divisiones por cero y permite que los
        # mapas estroboscópicos detecten la ausencia de periodicidad.
        # ------------------------------------------------------------------
        if np.isclose(self.omega, 0.0):
            self.period: float = np.inf
        else:
            self.period = 2.0 * np.pi / self.omega

        # ------------------------------------------------------------------
        # Bandera semántica: ¿el sistema está sometido a fuerza externa?
        # Se considera "forzado" cuando F0 no es despreciable.
        # ------------------------------------------------------------------
        self.forced: bool = not np.isclose(self.F0, 0.0)

    # -----------------------------------------------------------------------
    # Representación legible del objeto (útil en notebooks y depuración)
    # -----------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            "DuffingOscillator(\n"
            f"    m={self.m},\n"
            f"    k={self.k},\n"
            f"    l={self.l},\n"
            f"    F0={self.F0},\n"
            f"    omega={self.omega},\n"
            f"    period={self.period},\n"
            f"    forced={self.forced}\n"
            ")"
        )

    # -----------------------------------------------------------------------
    # Fuerza de restauración: F_rest(x) = −dU/dx
    # -----------------------------------------------------------------------
    def restoring_force(
        self, x: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
       
        # F_rest(x) = k·x − l·x³
        # NumPy maneja de forma transparente escalares y arrays.
        return self.k * x - self.l * x**3

    # -----------------------------------------------------------------------
    # Fuerza externa periódica: F_ext(t) = F0·cos(ω·t)
    # -----------------------------------------------------------------------
    def external_force(
        self, t: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
     
        return self.F0 * np.cos(self.omega * t)

    # -----------------------------------------------------------------------
    # Campo vectorial: interfaz principal de integración numérica
    # -----------------------------------------------------------------------
    def derivatives(self, t: float, state: State) -> State:
       
        # Desempacar el vector de estado
        x: float = state[0]   # Posición
        v: float = state[1]   # Velocidad

        # --- Ecuación 1: cinemática ----------------------------------------
        # La tasa de cambio de posición es simplemente la velocidad.
        dx_dt: float = v

        # --- Ecuación 2: dinámica (Segunda Ley de Newton) ------------------
        # Se reutilizan los métodos públicos para garantizar consistencia
        # entre el integrador, los gráficos de energía y las animaciones.
        fuerza_restauradora = self.restoring_force(x)
        fuerza_externa = self.external_force(t)

        # Aceleración por la segunda ley de Newton: a = ΣF / m
        dv_dt: float = (fuerza_restauradora + fuerza_externa) / self.m

        return np.array([dx_dt, dv_dt], dtype=np.float64)

    # -----------------------------------------------------------------------
    # Energía potencial del sistema autónomo (sin fuerza externa)
    # -----------------------------------------------------------------------
    def potential(self, x: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
     
        # U(x) = −½·k·x² + ¼·l·x⁴
        # El signo negativo del término cuadrático crea el "cuello" central
        # que separa los dos pozos de potencial.
        return -0.5 * self.k * x**2 + 0.25 * self.l * x**4

    # -----------------------------------------------------------------------
    # Energía mecánica total (Hamiltoniano del sistema sin perturbación)
    # -----------------------------------------------------------------------
    def total_energy(
        self,
        x: float | NDArray[np.float64],
        v: float | NDArray[np.float64],
    ) -> float | NDArray[np.float64]:
       
        # Energía cinética: T = ½·m·v²
        energia_cinetica: float | NDArray[np.float64] = 0.5 * self.m * v**2

        # Energía potencial: U(x) = −½·k·x² + ¼·l·x⁴
        energia_potencial: float | NDArray[np.float64] = self.potential(x)

        return energia_cinetica + energia_potencial

    # -----------------------------------------------------------------------
    # Método utilitario: puntos de equilibrio del sistema autónomo
    # -----------------------------------------------------------------------
    def equilibrium_points(self) -> NDArray[np.float64]:
      
        equilibrios = [0.0]

        # Los dos pozos estables solo existen cuando k/l > 0
        if self.k * self.l > 0:
            x_pozo = np.sqrt(self.k / self.l)
            equilibrios.extend([x_pozo, -x_pozo])

        return np.array(sorted(equilibrios), dtype=np.float64)

