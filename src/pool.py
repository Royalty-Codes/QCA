"""Train heterogeneous model pools once and cache integer predictions."""

from dataclasses import dataclass, field
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import DatasetSplit, load_dataset
from .io_utils import replace_file

CACHE_VERSION = 1


@dataclass
class PoolData:
    name: str
    P_train: np.ndarray
    P_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    _P_test: np.ndarray = field(repr=False)
    _y_test: np.ndarray = field(repr=False)
    model_specs: list[dict] = field(default_factory=list)
    _final_evaluation: bool = field(default=False, init=False, repr=False)

    @property
    def N(self) -> int:
        return self.P_val.shape[1]

    @property
    def P_test(self) -> np.ndarray:
        assert self._final_evaluation, "Test predictions may only be read in final evaluation"
        return self._P_test

    @property
    def y_test(self) -> np.ndarray:
        assert self._final_evaluation, "Test labels may only be read in final evaluation"
        return self._y_test


def _make_model(kind: int, rng: np.random.Generator, seed: int, csv_features: bool = False):
    scale = False
    if kind == 0:
        model = DecisionTreeClassifier(max_depth=int(rng.choice([3, 4, 5, 7, 10, 15])), random_state=seed)
    elif kind == 1:
        model = LogisticRegression(C=float(10 ** rng.uniform(-2, 2)), max_iter=2000, random_state=seed)
        scale = True
    elif kind == 2:
        model = SVC(C=float(10 ** rng.uniform(-0.5, 1.5)), kernel=str(rng.choice(["linear", "rbf"])),
                    gamma=str(rng.choice(["scale", "auto"])), random_state=seed)
        scale = True
    elif kind == 3:
        model = KNeighborsClassifier(n_neighbors=int(rng.choice([3, 5, 7, 9, 11])))
        scale = True
    elif kind == 4:
        model = GaussianNB(var_smoothing=float(10 ** rng.uniform(-11, -7)))
    elif kind == 5:
        model = GradientBoostingClassifier(n_estimators=int(rng.choice([30, 50, 80])),
            max_depth=int(rng.choice([1, 2, 3])), learning_rate=float(rng.choice([0.05, 0.1])), random_state=seed)
    else:
        model = MLPClassifier(hidden_layer_sizes=(int(rng.choice([8, 16, 32])),),
                              alpha=float(10 ** rng.uniform(-4, -1)), max_iter=600, random_state=seed)
        scale = True
    if csv_features:
        steps = [ColumnTransformer([
            ("numeric", "passthrough", make_column_selector(dtype_include=np.number)),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             make_column_selector(dtype_exclude=np.number)),
        ])]
    else:
        steps = [SimpleImputer(strategy="median")]
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps, model), {
        "type": type(model).__name__, "params": model.get_params(), "bootstrap": kind == 0,
    }


def _cache_key(dataset: DatasetSplit, seed: int, N: int) -> str:
    digest = hashlib.sha256(f"{CACHE_VERSION}:{version('scikit-learn')}:{np.__version__}:{seed}:{N}".encode())
    for arr in (dataset.X_train, dataset.X_val, dataset.X_test,
                dataset.y_train, dataset.y_val, dataset.y_test):
        digest.update(str(arr.shape).encode())
        if isinstance(arr, pd.DataFrame):
            digest.update(repr(list(zip(arr.columns, map(str, arr.dtypes)))).encode())
            digest.update(pd.util.hash_pandas_object(arr, index=False).to_numpy().tobytes())
        else:
            digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()[:24]


def build_pool(dataset: DatasetSplit | str, seed: int, N: int = 30,
               cache_dir: str | Path | None = ".cache/pools") -> PoolData:
    """Fit only on training rows; predict each split once; reuse a content-keyed cache."""
    if N < 1:
        raise ValueError("N must be positive")
    if isinstance(dataset, str):
        dataset = load_dataset(dataset, seed)
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"{_cache_key(dataset, seed, N)}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                return PoolData(dataset.name, z["P_train"], z["P_val"], z["y_train"], z["y_val"],
                                z["P_test"], z["y_test"], json.loads(str(z["model_specs"])))
    rng = np.random.default_rng(seed)
    kinds = np.concatenate([rng.permutation(7) for _ in range((N + 6) // 7)])[:N]
    matrices: list[list[np.ndarray]] = [[], [], []]
    specs = []
    csv_features = isinstance(dataset.X_train, pd.DataFrame)
    for kind in kinds:
        model_seed = int(rng.integers(0, 2**31 - 1))
        model, spec = _make_model(int(kind), rng, model_seed, csv_features)
        rows = np.arange(len(dataset.y_train))
        if kind == 0:
            # Stratified bootstrap prevents a one-class training sample on small datasets.
            rows = np.concatenate([rng.choice(np.flatnonzero(dataset.y_train == c),
                    size=int(np.sum(dataset.y_train == c)), replace=True) for c in np.unique(dataset.y_train)])
        X_train = dataset.X_train.iloc[rows] if csv_features else dataset.X_train[rows]
        model.fit(X_train, dataset.y_train[rows])
        for columns, X in zip(matrices, (dataset.X_train, dataset.X_val, dataset.X_test)):
            columns.append(model.predict(X).astype(np.int64))
        specs.append(spec)
    predictions = [np.column_stack(columns) for columns in matrices]
    pool = PoolData(dataset.name, predictions[0], predictions[1], dataset.y_train, dataset.y_val,
                    predictions[2], dataset.y_test, specs)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, P_train=predictions[0], P_val=predictions[1], P_test=predictions[2],
            y_train=dataset.y_train, y_val=dataset.y_val, y_test=dataset.y_test,
            model_specs=json.dumps(specs))
        replace_file(temporary, cache)
    return pool
