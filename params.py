from dataclasses import dataclass
import numpy as np

SPIN = {"corrected": np.array([1.0, 1.0, -1.0, -1.0]),
        "article":   np.array([1.0, -1.0, 1.0, -1.0])}

@dataclass(kw_only=True)
class Params:
    # корпус
    m: float
    Jx: float
    Jy: float
    Jz: float
    r: float

    # винты (скаляр или массив из 4-х значений)
    alpha: np.NDArray[np.float64]
    rho: float
    D: np.NDArray[np.float64]

    # двигатель и привод стабилизации скорости (скаляр или массив из 4)
    Jn: float
    Ra: float
    La: float
    cm: float
    ce: float
    kvz: float
    ku: float
    kk: float
    Tk: float
    ktg: float
    kd: float

    # автопилот: коэффициенты (нужны только для замкнутого контура)
    Kx: float = None
    Kxd: float = None
    Kth: float = None
    Kxth: float = None
    Kwz: float = None
    Kz: float = None
    Kzd: float = None
    Kga: float = None
    Kzga: float = None
    Kwx: float = None
    Ky: float = None
    Kyd: float = None
    Kpsi: float = None
    Kpsid: float = None
    Kwy: float = None
    Kmg: float = None
    # пределы насыщения f_огр
    theta_max: float = None
    gamma_max: float = None  

    g: float = 9.81          
    layout: str = "article"

    @property
    def KF(self) -> np.ndarray:
        """Коэффициент тяги: F = KF * Omega**2."""
        return self.alpha * self.rho * np.asarray(self.D) ** 4 / (4 * np.pi ** 2)

