import numpy as np
import matplotlib.pyplot as plt


class SpawnAreaGenerator:
    """
    Генератор области спавна с различными методами генерации точек.
    """

    def __init__(self, a, b, ro, bad_zone_params=None):
        """
        Инициализация генератора.

        Параметры:
        a (float): ширина области
        b (float): высота области
        ro (float): плотность точек на единицу длины
        """
        self.a = a
        self.b = b
        self.ro = ro
        self.dr = 1 / ro
        self.r_max = np.sqrt(b**2 + a**2 / 4)
        default_bad_zone = {
            "ellipse": {
                "enabled": True,
                "center_x": -3.0,
                "center_y": 2.0,
                "a": 4.0,
                "b": 1.0,
            },
            "circle": {
                "enabled": True,
                "center_x": 1.0,
                "center_y": 2.0,
                "radius": 0.75,
            },
        }
        if bad_zone_params is not None:
            if "ellipse" in bad_zone_params:
                default_bad_zone["ellipse"].update(bad_zone_params["ellipse"])
            if "circle" in bad_zone_params:
                default_bad_zone["circle"].update(bad_zone_params["circle"])
        self.bad_zone_params = default_bad_zone

    def _is_point_in_bad_zone(self, x: float, y: float) -> bool:
        ellipse = self.bad_zone_params.get("ellipse", {})
        if ellipse.get("enabled", False):
            dx = x - float(ellipse.get("center_x", -3.0))
            dy = y - float(ellipse.get("center_y", 2.0))
            a = float(ellipse.get("a", 4.0))
            b = float(ellipse.get("b", 1.0))
            if ((dx / a) ** 2) + ((dy / b) ** 2) <= 1.0:
                return True

        circle = self.bad_zone_params.get("circle", {})
        if circle.get("enabled", False):
            dx_circle = x - float(circle.get("center_x", 1.0))
            dy_circle = y - float(circle.get("center_y", 2.0))
            radius = float(circle.get("radius", 0.75))
            if dx_circle**2 + dy_circle**2 <= radius**2:
                return True

        return False

    def generate_arcs(self, exclude_bad_zone: bool = False):
        """
        Генерирует дуги для области спавна.

        Возвращает:
        list: список массивов точек дуг
        """
        rs = np.arange(self.dr, self.r_max, self.dr)

        theta_max_s = np.zeros_like(rs)
        lengths = np.zeros_like(rs)
        point_nums = np.zeros_like(rs)

        arcs = []
        eps = 0.01

        for i, r in enumerate(rs):
            if r <= self.a / 2:
                theta_max = np.pi / 2
            else:
                theta_max = np.arcsin(self.a / 2 / r)

            theta_max_s[i] = theta_max
            lengths[i] = 2 * r * theta_max
            point_nums[i] = self.ro * lengths[i]

            arc = []
            thetas = np.linspace(
                -theta_max + eps, theta_max - eps, int(point_nums[i] + 1)
            )

            for theta in thetas:
                x = r * np.sin(theta)
                y = -r * np.cos(theta) + self.b

                if -self.a / 2 < x < self.a / 2 and 0 < y < self.b:
                    if exclude_bad_zone and self._is_point_in_bad_zone(x, y):
                        continue
                    arc.append((x, y))

            if arc:
                arc = np.array(arc)
                arcs.append(arc)

        return arcs

    def raw_points(self):
        arcs = self.generate_arcs()
        points = np.concatenate(arcs)
        return points

    def distance_matrix(self):
        points = self.raw_points()
        dist_matrix = np.zeros((len(points), len(points)))
        for i, point_1 in enumerate(points):
            for j, point_2 in enumerate(points):
                if i == j:
                    dist_matrix[i, j] = np.nan
                else:
                    dist_matrix[i, j] = np.linalg.norm(point_1 - point_2)
        return dist_matrix

    def distance_stats(self):
        dist_matrix = self.distance_matrix()
        mins = np.nanmin(dist_matrix, axis=1)
        return mins


class SpawnAreaGeneratorGradualDensity(SpawnAreaGenerator):
    """
    Генератор области спавна с постепенно растущей плотностью точек.
    Плотность увеличивается линейно по мере удаления от цели (сверху вниз).
    """

    def __init__(self, a, b, ro, density_growth_factor=1.0, bad_zone_params=None):
        """
        Инициализация генератора с переменной плотностью.

        Параметры:
        a (float): ширина области
        b (float): высота области
        ro (float): базовая плотность точек на единицу длины (для верхней дуги)
        density_growth_factor (float): множитель роста плотности
            - 1.0: равномерная плотность (как в базовом классе)
            - >1.0: плотность растет линейно при удалении от цели
            Формула: ro_arc = ro * (1 + (density_growth_factor - 1) * progress)
            где progress = 0..1 (0 = верхняя дуга, 1 = нижняя дуга)
        bad_zone_params: параметры плохих зон (опционально)
        """
        super().__init__(a, b, ro, bad_zone_params)
        self.density_growth_factor = density_growth_factor

    def generate_arcs(self, exclude_bad_zone: bool = False):
        """
        Генерирует дуги с постепенно растущей плотностью.

        Возвращает:
        list: список массивов точек дуг
        """
        rs = np.arange(self.dr, self.r_max, self.dr)
        num_arcs = len(rs)

        arcs = []
        eps = 0.01

        for arc_idx, r in enumerate(rs):
            # Вычисляем прогресс (0 = верхняя дуга у цели, 1 = нижняя дуга)
            progress = arc_idx / max(num_arcs - 1, 1)

            # Вычисляем плотность для текущей дуги
            # При density_growth_factor=1.0: ro_arc = ro (константа)
            # При density_growth_factor>1.0: ro_arc растет линейно от ro до ro*density_growth_factor
            ro_arc = self.ro * (1.0 + (self.density_growth_factor - 1.0) * progress)

            # Вычисляем максимальный угол для дуги
            if r <= self.a / 2:
                theta_max = np.pi / 2
            else:
                theta_max = np.arcsin(self.a / 2 / r)

            # Длина дуги и количество точек с учетом переменной плотности
            arc_length = 2 * r * theta_max
            num_points = int(ro_arc * arc_length + 1)

            arc = []
            thetas = np.linspace(-theta_max + eps, theta_max - eps, num_points)

            for theta in thetas:
                x = r * np.sin(theta)
                y = -r * np.cos(theta) + self.b

                if -self.a / 2 < x < self.a / 2 and 0 < y < self.b:
                    if exclude_bad_zone and self._is_point_in_bad_zone(x, y):
                        continue
                    arc.append((x, y))

            if arc:
                arc = np.array(arc)
                arcs.append(arc)

        return arcs


def add_gaussian_noise_to_spawn(x: float, y: float, rho: float = 2.0, p: float = 0.99, seed: int = None) -> tuple[float, float]:
    """
    Добавляет гауссовский шум к точке спавна для увеличения разнообразия.

    Args:
        x: исходная X координата
        y: исходная Y координата
        rho: расстояние между соседними точками (характерный масштаб)
        p: вероятность попадания в радиус rho/2 (обычно 0.99)
        seed: random seed для воспроизводимости (опционально)

    Returns:
        (x_new, y_new): новые координаты с шумом
    """
    if seed is not None:
        np.random.seed(seed)

    # Вычисляем sigma так, чтобы с вероятностью p точка была в радиусе rho/2
    radius = rho / 2
    sigma = radius / np.sqrt(-2 * np.log(1 - p))

    # Генерируем шум из двумерного гауссовского распределения
    noise = np.random.multivariate_normal([0, 0], sigma**2 * np.eye(2))

    x_new = x + noise[0]
    y_new = y + noise[1]

    return x_new, y_new
