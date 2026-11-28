import numpy as np


DEFAULT_POP = 40
DEFAULT_ALPHA = 0.35
MUTATION_PROBABILITY = 0.25
MUTATION_SCALE = (0.10, 0.005)
TOURNAMENT_SIZE = 3
ELITE_COUNT = 2
LOCAL_EVERY = 2
LOCAL_NFE = 180
LOCAL_SHARE = 0.65
IMMIGRANTS = 12
START_DISTANCE = 0.08
AGREEMENT_DISTANCE = 1e-4
AGREEMENT_RUNS = 8
MIN_EXPLORATION = 1100
INITIAL_STEP_CAP = 0.25
DIFF_STEP = 1e-6
GRAD_TOL = 1e-7
STEP_TOL = 1e-10


class Evaluations:
    """Считает вызовы f, преобразует координаты и запоминает улучшения."""

    def __init__(self, f, bounds, max_nfe):
        limits = np.asarray(bounds, dtype=float)
        if limits.shape != (2, 2) or not np.all(np.isfinite(limits)):
            raise ValueError("bounds must contain two finite intervals")
        self.low = limits[:, 0]
        self.high = limits[:, 1]
        self.width = self.high - self.low
        if not np.all(np.isfinite(self.width)) or np.any(self.width <= 0):
            raise ValueError("bounds must be increasing")
        if not isinstance(max_nfe, (int, np.integer)) or not 1 <= max_nfe <= 10000:
            raise ValueError("max_nfe must be an integer between 1 and 10000")
        self.f = f
        self.limit = int(max_nfe)
        self.best_f = np.inf
        self.best_x = None
        self.trajectory = []
        self.history = []
        self.switches = []
        self.local_nfe = 0

    @property
    def nfe(self):
        return len(self.history)

    def __call__(self, point):
        if self.nfe == self.limit:
            raise RuntimeError("objective evaluation budget exhausted")
        x = np.clip(self.low + self.width * point, self.low, self.high)
        value = float(self.f(x.copy()))
        if np.isfinite(value) and value < self.best_f:
            self.best_f = value
            self.best_x = x
            self.trajectory.append(x.copy())
        self.history.append(self.best_f)
        return value if np.isfinite(value) else np.inf

    def result(self):
        if self.best_x is None:
            raise ValueError("f did not return a finite value")
        return dict(x=self.best_x, f=self.best_f, nfe=self.nfe,
                    history=self.history, switches=self.switches,
                    trajectory=np.asarray(self.trajectory),
                    local_nfe=self.local_nfe)


def numeric_gradient(evaluate, point, value, limit):
    if evaluate.nfe + 4 > limit:
        return None

    gradient = np.empty(2)
    for axis in range(2):
        lower = point[axis]
        upper = 1.0 - lower
        direction = np.zeros(2)
        if min(lower, upper) >= DIFF_STEP:
            direction[axis] = DIFF_STEP
            forward = evaluate(point + direction)
            backward = evaluate(point - direction)
            gradient[axis] = (forward - backward) / (2 * DIFF_STEP)
        else:
            step = DIFF_STEP if upper >= lower else -DIFF_STEP
            direction[axis] = step
            gradient[axis] = (evaluate(point + direction) - value) / step
    return gradient


def projected_direction(point, direction):
    blocked = ((point == 0) & (direction < 0)) | ((point == 1) & (direction > 0))
    return np.where(blocked, 0.0, direction)


def bfgs(evaluate, point, value, limit):
    """BFGS в нормированных координатах с проекцией и условием Армихо."""
    identity = np.eye(2)
    inverse_hessian = identity.copy()
    if not np.isfinite(value):
        return point, value
    gradient = numeric_gradient(evaluate, point, value, limit)

    while gradient is not None and np.all(np.isfinite(gradient)):
        descent = projected_direction(point, -gradient)
        if np.linalg.norm(descent, ord=np.inf) <= GRAD_TOL:
            break
        direction = projected_direction(point, -inverse_hessian @ gradient)
        if gradient @ direction >= 0:
            inverse_hessian = identity.copy()
            direction = descent

        step_size = min(1.0, INITIAL_STEP_CAP / np.max(np.abs(direction)))
        while step_size >= 1e-12 and evaluate.nfe < limit:
            candidate = np.clip(point + step_size * direction, 0.0, 1.0)
            step = candidate - point
            slope = gradient @ step
            if slope < 0:
                candidate_value = evaluate(candidate)
                if candidate_value < value and candidate_value <= value + 1e-4 * slope:
                    break
            step_size *= 0.5
        else:
            break

        point, value = candidate, candidate_value
        if np.linalg.norm(step, ord=np.inf) <= STEP_TOL:
            break
        new_gradient = numeric_gradient(evaluate, point, value, limit)
        if new_gradient is None or not np.all(np.isfinite(new_gradient)):
            break
        change = new_gradient - gradient
        curvature = change @ step
        if curvature > 1e-12 * np.linalg.norm(change) * np.linalg.norm(step):
            transform = identity - np.outer(step, change) / curvature
            inverse_hessian = (
                transform @ inverse_hessian @ transform.T
                + np.outer(step, step) / curvature
            )
        else:
            inverse_hessian = identity.copy()
        gradient = new_gradient

    return point, value


def tournament(rng, values, count):
    contestants = rng.integers(len(values), size=(count, TOURNAMENT_SIZE))
    winners = np.argmin(values[contestants], axis=1)
    return contestants[np.arange(count), winners]


def next_generation(points, values, count, immigrants, sigma, alpha, rng):
    bred = count - immigrants
    left = points[tournament(rng, values, bred)]
    right = points[tournament(rng, values, bred)]
    spread = alpha * np.abs(left - right)
    children = rng.uniform(np.minimum(left, right) - spread,
                           np.maximum(left, right) + spread)
    mutation = rng.random((bred, 2)) < MUTATION_PROBABILITY
    children += mutation * rng.normal(0.0, sigma, (bred, 2))
    return np.vstack((np.clip(children, 0.0, 1.0), rng.random((immigrants, 2))))


def local_candidate(points, values, starts, endpoints, polished_best):
    for index in np.argsort(values, kind="stable"):
        if not np.isfinite(values[index]):
            break
        point = points[index]
        if values[index] < polished_best and all(
            np.linalg.norm(point - other) > AGREEMENT_DISTANCE for other in endpoints
        ):
            return index
        if all(np.linalg.norm(point - other) >= START_DISTANCE
               for other in (*starts[-AGREEMENT_RUNS:], *endpoints[-AGREEMENT_RUNS:])):
            return index
    return None


def genetic(evaluate, rng, pop, alpha, local_every, local_nfe, local_share):
    size = min(pop, evaluate.limit)
    points = rng.random((size, 2))
    values = np.array([evaluate(point) for point in points])
    local_budget = int(local_share * evaluate.limit)
    generation = 0
    starts = []
    endpoints = []
    polished_best = np.inf

    while evaluate.nfe < evaluate.limit:
        ranked = np.argsort(values, kind="stable")
        elite = ranked[:ELITE_COUNT]
        count = min(size - ELITE_COUNT, evaluate.limit - evaluate.nfe)
        progress = evaluate.nfe / evaluate.limit
        sigma = MUTATION_SCALE[0] * (MUTATION_SCALE[1] / MUTATION_SCALE[0]) ** progress
        immigrants = min(IMMIGRANTS, count // 3) if local_budget else 0
        children = next_generation(points, values, count, immigrants, sigma, alpha, rng)
        points = np.vstack((points[elite], children))
        values = np.r_[values[elite], [evaluate(child) for child in children]]
        generation += 1

        allowance = min(local_nfe, local_budget - evaluate.local_nfe,
                        evaluate.limit - evaluate.nfe)
        if allowance < 5 or generation % local_every:
            continue
        leader = local_candidate(points, values, starts, endpoints, polished_best)
        if leader is None:
            continue
        start = points[leader].copy()
        before = evaluate.nfe
        point, value = bfgs(evaluate, start, values[leader], before + allowance)
        used = evaluate.nfe - before
        evaluate.switches.append(before + 1)
        evaluate.local_nfe += used
        if value < values[leader]:
            points[leader], values[leader] = point, value
        starts.append(start)
        endpoints.append(point)
        polished_best = min(polished_best, value)

        # Несколько пространственно разнесённых стартов сошлись в одну точку.
        if evaluate.nfe >= MIN_EXPLORATION and len(endpoints) >= AGREEMENT_RUNS:
            best = (evaluate.best_x - evaluate.low) / evaluate.width
            if all(np.linalg.norm(endpoint - best) <= AGREEMENT_DISTANCE
                   for endpoint in endpoints[-AGREEMENT_RUNS:]):
                break
        if evaluate.nfe < evaluate.limit:
            evaluate.switches.append(evaluate.nfe + 1)


def run_genetic(f, bounds, max_nfe, seed, pop, alpha, local_every, local_nfe, local_share):
    if not isinstance(pop, (int, np.integer)) or pop <= ELITE_COUNT:
        raise ValueError("pop must be an integer greater than the elite count")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if not isinstance(local_every, (int, np.integer)) or local_every < 1:
        raise ValueError("local_every must be a positive integer")
    if not isinstance(local_nfe, (int, np.integer)) or local_nfe < 0:
        raise ValueError("local_nfe must be a nonnegative integer")
    if not 0 <= local_share < 1:
        raise ValueError("local_share must be in [0, 1)")
    evaluate = Evaluations(f, bounds, max_nfe)
    genetic(evaluate, np.random.default_rng(seed), pop, alpha,
            local_every, local_nfe, local_share)
    return evaluate.result()


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Ламарковский гибрид ГА BLX-α с локальным BFGS для задачи 2D."""
    if constraints is not None and len(constraints):
        raise ValueError("variant 4 uses only box bounds")
    return run_genetic(
        f, bounds, max_nfe, seed,
        params.get("pop", DEFAULT_POP),
        params.get("alpha", DEFAULT_ALPHA),
        params.get("local_every", LOCAL_EVERY),
        params.get("local_nfe", LOCAL_NFE),
        params.get("local_share", LOCAL_SHARE),
    )


def optimize_ga(f, bounds, max_nfe=10000, seed=None):
    return run_genetic(f, bounds, max_nfe, seed, DEFAULT_POP, DEFAULT_ALPHA,
                       LOCAL_EVERY, 0, 0.0)


def optimize_bfgs(f, bounds, max_nfe=10000, seed=None):
    evaluate = Evaluations(f, bounds, max_nfe)
    point = np.random.default_rng(seed).random(2)
    value = evaluate(point)
    bfgs(evaluate, point, value, evaluate.limit)
    evaluate.local_nfe = evaluate.nfe
    return evaluate.result()

