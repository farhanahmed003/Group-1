"""Central configuration: seeds, model definition, data-generating process and thresholds.

Every value that influences a reported result lives here so that results are reproducible.
"""
import numpy as np

SEED = 20261219  # master seed; experiments derive child seeds from it

FEATURES = [
    "age_35_plus", "first_birth", "cesarean", "hypertensive_disorder", "gestational_diabetes",
    "chronic_hypertension", "severe_maternal_morbidity", "preterm_birth", "mental_health_dx",
    "substance_use_dx", "long_stay", "medicaid", "prior_hospital_use",
]
GROUPS = ["Black", "Hispanic", "White", "Other"]

# "Published" reference model (B2). Illustrative coefficients: Part 2 uses a synthetic stand-in
# for the Janevic et al. model because the original coefficients/data are access-controlled.
REF_BETA = np.array([0.35, 0.20, 0.75, 1.30, 0.50, 1.10, 1.60, 0.75, 0.95, 1.10, 0.75, 0.85, 1.25])
SOURCE_PHU = 0.057   # development-site prevalence (Part 1, Glazer et al.)
TARGET_PHU = 0.074   # deployment-site prevalence (Part 1 site shift scenario)

# ---- synthetic data-generating process (DGP) --------------------------------------------
GROUP_P = [0.20, 0.25, 0.45, 0.10]
MEDICAID_P = {"Black": 0.55, "Hispanic": 0.55, "White": 0.28, "Other": 0.35}
RURAL_P = {"Black": 0.12, "Hispanic": 0.10, "White": 0.24, "Other": 0.08}
BASE_PREV = {  # White-patient prevalence of each clinical predictor (medicaid handled above)
    "age_35_plus": .22, "first_birth": .38, "cesarean": .30, "hypertensive_disorder": .07,
    "gestational_diabetes": .08, "chronic_hypertension": .03, "severe_maternal_morbidity": .015,
    "preterm_birth": .08, "mental_health_dx": .10, "substance_use_dx": .03, "long_stay": .12,
    "prior_hospital_use": .06,
}
PREV_MULT = {
    "Black": {"hypertensive_disorder": 1.6, "chronic_hypertension": 2.0, "cesarean": 1.25,
              "severe_maternal_morbidity": 1.8, "preterm_birth": 1.5, "long_stay": 1.5,
              "prior_hospital_use": 1.5, "mental_health_dx": 0.8},
    "Hispanic": {"gestational_diabetes": 1.4, "cesarean": 1.1, "long_stay": 1.2,
                 "prior_hospital_use": 1.2, "hypertensive_disorder": 1.1},
    "Other": {"age_35_plus": 1.3, "gestational_diabetes": 1.5},
    "White": {},
}
FRAILTY_LOADING = 0.4                      # shared latent factor correlating predictors
TARGET_SLOPE = 0.65                         # true slope of reference lp at deployment site (G1)
TARGET_GROUP_OFFSET = {"Black": 0.35, "Hispanic": 0.15, "White": 0.0, "Other": 0.0}
LATENT_SD = {"Black": 1.20, "Hispanic": 0.70, "White": 0.40, "Other": 0.40}  # unmeasured risk

# ---- thresholds (operationalising Part 1 requirements) ------------------------------------
TH = dict(
    fr01_pass_rate=0.99, fr02_tol=1e-6, fr02_p95_s=2.0,
    slope_lo=0.9, slope_hi=1.1, intercept_abs=0.05, auc_min=0.67,          # FR-03 / MR-01
    grp_slope_lo=0.8, grp_slope_hi=1.2, grp_auc_min=0.63, grp_min_n=200,   # MR-02
    flag_volume_tol=0.05,                                                  # FR-04
    capacity=0.15, effect_rr=0.20,                                         # capacity K, assumed RRR
    bootstrap=300, cv_folds=5, ridge=1.0,
    gate_rule="ci",   # "point" = Part 1 rule as written; "ci" = FAIL only if the 95% CI excludes the band
)
MON = dict(  # NFR-04 monitoring thresholds
    missing_max=0.05, schema_fail_max=0.02, score_shift_max=0.25, slope_lo=0.80, slope_hi=1.20,
    citl_abs=0.15, subgroup_auc_min=0.60, volume_ratio_lo=0.90, volume_ratio_hi=1.10,
    override_max=0.30, navigators=10, flags_per_navigator_month=90, min_group_n=200,
)
SAFETY_NET_RULE = ("hypertensive_disorder", "severe_maternal_morbidity")
