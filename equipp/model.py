"""Risk model: versioned logistic model with exact additive explanations (FR-02, FR-05)."""
import hashlib, json
from dataclasses import dataclass, field
import numpy as np
from . import config as C
from .metrics import sigmoid


@dataclass
class RiskModel:
    beta: np.ndarray            # effective coefficients (logit = intercept + X @ beta)
    intercept: float
    mode: str = "reference"     # reference | intercept | logistic | refit
    base_beta: np.ndarray = None  # reference coefficients (for the delta-method interval)
    base_intercept: float = 0.0
    params: np.ndarray = None   # updated parameters (a) / (a, b) / (a, beta...)
    cov: np.ndarray = None      # covariance of the updated parameters
    features: tuple = tuple(C.FEATURES)
    meta: dict = field(default_factory=dict)

    @property
    def version(self):
        blob = json.dumps([self.mode, np.round(self.beta, 8).tolist(), round(float(self.intercept), 8)])
        return f"equipp-{self.mode}-{hashlib.sha256(blob.encode()).hexdigest()[:8]}"

    def X(self, df):
        return df[list(self.features)].to_numpy(float)

    def logit(self, df_or_X):
        X = self.X(df_or_X) if hasattr(df_or_X, "columns") else df_or_X
        return self.intercept + X @ self.beta

    def predict(self, df_or_X):
        return sigmoid(self.logit(df_or_X))

    def contributions(self, df_or_X):
        """n x (p+1) matrix; column 0 is the baseline. Rows sum exactly to the logit (FR-05)."""
        X = self.X(df_or_X) if hasattr(df_or_X, "columns") else df_or_X
        return np.column_stack([np.full(len(X), self.intercept), X * self.beta])

    def top_drivers(self, df_or_X, k=3):
        X = self.X(df_or_X) if hasattr(df_or_X, "columns") else df_or_X
        contrib = X * self.beta
        order = np.argsort(-contrib, axis=1, kind="stable")[:, :k]
        names = np.array(self.features)
        vals = np.take_along_axis(contrib, order, axis=1)
        return [[names[j] for j, v in zip(o, vv) if v > 0] for o, vv in zip(order, vals)]

    def risk_interval(self, df_or_X, z=1.96):
        """95% interval for predicted risk from parameter uncertainty of the local update."""
        X = self.X(df_or_X) if hasattr(df_or_X, "columns") else df_or_X
        eta = self.logit(X)
        if self.cov is None:
            return np.full(len(eta), np.nan), np.full(len(eta), np.nan)
        if self.mode == "intercept":
            var = np.full(len(eta), self.cov[0, 0])
        elif self.mode == "logistic":
            lp = X @ self.base_beta + self.base_intercept
            var = self.cov[0, 0] + 2 * lp * self.cov[0, 1] + lp ** 2 * self.cov[1, 1]
        else:
            Xd = np.column_stack([np.ones(len(X)), X])
            var = np.einsum("ij,jk,ik->i", Xd, self.cov, Xd)
        se = np.sqrt(np.maximum(var, 0))
        return sigmoid(eta - z * se), sigmoid(eta + z * se)

    def to_json(self):
        return json.dumps(dict(version=self.version, mode=self.mode, intercept=float(self.intercept),
                               beta=self.beta.tolist(), features=list(self.features), meta=self.meta), indent=2)

    @staticmethod
    def from_json(s):
        d = json.loads(s)
        return RiskModel(np.array(d["beta"]), d["intercept"], d["mode"], features=tuple(d["features"]), meta=d["meta"])


def reference_model():
    """B2: the unmodified 'published' model."""
    from .synth import reference_intercept
    a = reference_intercept()
    return RiskModel(C.REF_BETA.copy(), a, "reference", C.REF_BETA.copy(), a)
