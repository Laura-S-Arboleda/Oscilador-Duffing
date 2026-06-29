import numpy as np
from numpy.typing import NDArray
from typing import Dict, Any, List, Optional

# Importación de los módulos previamente desarrollados
from duffing_model import DuffingOscillator
from rk4_solver import RK4Solver


class SimulationManager:

    def __init__(self) -> None:

        # Almacén interno para evitar recalcular simulaciones ya realizadas.
        # Estructura: { "case_name": { "time": ..., "position": ..., ... } }
        self.results: Dict[str, Dict[str, Any]] = {}

    def run_simulation(
        self,
        m: float,
        k: float,
        l: float,
        F0: float,
        omega: float,
        dt: float,
        t0: float,
        tf: float,
        initial_state: NDArray[np.float64],
        case_name: Optional[str] = None
    ) -> Dict[str, Any]:
        
        # 1. Creación de instancias de modelo y solver
        model = DuffingOscillator(m=m, k=k, l=l, F0=F0, omega=omega)
        solver = RK4Solver(model=model, dt=dt)

        # 2. Ejecución de la integración numérica
        times, states = solver.integrate(t0=t0, tf=t0 + tf, initial_state=initial_state)

        # 3. Extracción de variables de estado
        position = states[:, 0]
        velocity = states[:, 1]

        # 4. Cálculo de energía mecánica total usando el método del modelo
        energy = model.total_energy(position, velocity)

        # 5. Empaquetado de resultados
        result_data = {
            "time": times,
            "position": position,
            "velocity": velocity,
            "energy": energy,
            "parameters": {
                "m": m, "k": k, "l": l, "F0": F0, "omega": omega,
                "dt": dt, "t0": t0, "tf": tf,
                "initial_state": initial_state,
                "period": model.period,
                "forced": model.forced
            }
        }

        # 6. Almacenamiento interno si se especifica un nombre de caso
        if case_name is not None:
            self.results[case_name] = result_data

        return result_data

    def run_case_autonomous(
        self,
        tf: float = 50.0,
        dt: float = 0.01,
        initial_state: Optional[NDArray[np.float64]] = None
    ) -> Dict[str, Any]:
       
        if initial_state is None:
            initial_state = np.array([0.5, 0.0])

        print("[Simulación] Ejecutando Caso A: Oscilador autónomo...")
        return self.run_simulation(
            m=1.0, k=1.0, l=1.0, F0=0.0, omega=1.2,
            dt=dt, t0=0.0, tf=tf,
            initial_state=initial_state,
            case_name="autonomous"
        )

    def run_case_weak_forcing(
        self,
        tf: float = 200.0,
        dt: float = 0.01,
        initial_state: Optional[NDArray[np.float64]] = None
    ) -> Dict[str, Any]:
        
        if initial_state is None:
            initial_state = np.array([0.5, 0.0])

        print("[Simulación] Ejecutando Caso B: Forzamiento débil...")
        return self.run_simulation(
            m=1.0, k=1.0, l=1.0, F0=0.003, omega=1.2,
            dt=dt, t0=0.0, tf=tf,
            initial_state=initial_state,
            case_name="weak_forcing"
        )

    def run_case_strong_forcing(
        self,
        tf: float = 500.0,
        dt: float = 0.01,
        initial_state: Optional[NDArray[np.float64]] = None
    ) -> Dict[str, Any]:
        
        if initial_state is None:
            initial_state = np.array([0.5, 0.0])

        print("[Simulación] Ejecutando Caso C: Forzamiento fuerte...")
        return self.run_simulation(
            m=1.0, k=1.0, l=1.0, F0=1.0, omega=1.2,
            dt=dt, t0=0.0, tf=tf,
            initial_state=initial_state,
            case_name="strong_forcing"
        )

    def run_all_cases(self) -> None:
        """
        Ejecuta automáticamente los tres escenarios principales del proyecto
        y los almacena en self.results bajo sus respectivos nombres.
        """
        self.run_case_autonomous()
        self.run_case_weak_forcing()
        self.run_case_strong_forcing()
        print("[Simulación] Todos los casos han sido ejecutados y almacenados.")

    def get_result(self, case_name: str) -> Dict[str, Any]:
       
        if case_name not in self.results:
            raise KeyError(
                f"El caso '{case_name}' no ha sido simulado. "
                f"Casos disponibles: {self.list_available_results()}"
            )
        return self.results[case_name]

    def list_available_results(self) -> List[str]:
        
        return list(self.results.keys())