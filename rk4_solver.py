import numpy as np
from numpy.typing import NDArray
from typing import Any, Tuple


class RK4Solver:
   
    def __init__(self, model: Any, dt: float) -> None:
        
        if dt <= 0:
            raise ValueError(
                f"El paso de tiempo dt debe ser estrictamente positivo. Se recibió dt={dt}."
            )

        self.model = model
        self.dt: float = dt

        # Atributos para almacenar los resultados de la última integración.
        # Se mantienen internamente para permitir que otros módulos
        # (visualización, análisis de caos) accedan a ellos sin recalcular.
        self.times: NDArray[np.float64] | None = None
        self.states: NDArray[np.float64] | None = None

    def integrate(
        self,
        t0: float,
        tf: float,
        initial_state: NDArray[np.float64]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
       
        # ------------------------------------------------------------------
        # 1. Validaciones de entrada
        # ------------------------------------------------------------------
        if tf <= t0:
            raise ValueError(
                f"El tiempo final tf debe ser mayor que el inicial t0. "
                f"Se recibió t0={t0}, tf={tf}."
            )

        initial_state = np.asarray(initial_state, dtype=np.float64)
        if initial_state.ndim != 1 or initial_state.size != 2:
            raise ValueError(
                f"initial_state debe ser un array 1D de tamaño 2 [x, v]. "
                f"Se recibió shape={initial_state.shape}."
            )

        # ------------------------------------------------------------------
        # 2. Preparación de arreglos de almacenamiento
        # ------------------------------------------------------------------
        # Número de pasos base. Se añade 1 para incluir la condición inicial.
        n_steps = int(np.ceil((tf - t0) / self.dt))
        
        # Pre-asignación de memoria (mucho más eficiente que append en bucles)
        times = np.zeros(n_steps + 1, dtype=np.float64)
        states = np.zeros((n_steps + 1, initial_state.size), dtype=np.float64)

        times[0] = t0
        states[0, :] = initial_state

        current_t: float = t0
        current_state: NDArray[np.float64] = initial_state.copy()
        dt: float = self.dt

        # ------------------------------------------------------------------
        # 3. Bucle principal de integración RK4
        # ------------------------------------------------------------------
        for i in range(1, n_steps + 1):
            # Ajuste del último paso para caer exactamente en tf
            if current_t + dt > tf:
                dt = tf - current_t

            # --- Evaluaciones del método RK4 ---
            
            # k1: Pendiente al inicio del intervalo
            k1 = self.model.derivatives(current_t, current_state)
            
            # k2: Pendiente en el punto medio usando k1
            k2 = self.model.derivatives(
                current_t + 0.5 * dt,
                current_state + 0.5 * dt * k1
            )
            
            # k3: Pendiente en el punto medio usando k2
            k3 = self.model.derivatives(
                current_t + 0.5 * dt,
                current_state + 0.5 * dt * k2
            )
            
            # k4: Pendiente al final del intervalo usando k3
            k4 = self.model.derivatives(
                current_t + dt,
                current_state + dt * k3
            )

            # --- Actualización del estado y el tiempo ---
            # La fórmula de actualización de RK4 promedia las 4 pendientes,
            # dando más peso a las pendientes intermedias (k2, k3).
            current_state = current_state + (dt / 6.0) * (
                k1 + 2.0 * k2 + 2.0 * k3 + k4
            )
            
            current_t = current_t + dt

            # Guardado en los arreglos pre-asignados
            times[i] = current_t
            states[i, :] = current_state

            # Si se alcanzó el tiempo final tras el ajuste, rompemos el bucle.
            if np.isclose(current_t, tf):
                # Recortamos arreglos si el paso final fue más corto
                if i < n_steps:
                    times = times[:i+1]
                    states = states[:i+1]
                break

        # ------------------------------------------------------------------
        # 4. Almacenamiento interno y retorno
        # ------------------------------------------------------------------
        self.times = times
        self.states = states

        return times, states