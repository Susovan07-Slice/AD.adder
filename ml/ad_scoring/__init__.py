"""Model B: Advertisement Opportunity Prediction (Rule baseline, XGBoost, and Neural Ranker)."""

from ml.ad_scoring.baseline_xgb import OpportunityXGBBaseline, rule_based_opportunity_score
from ml.ad_scoring.features import (
    OPPORTUNITY_FEATURE_NAMES,
    CandidateOpportunityFeatures,
    extract_opportunity_features,
)
from ml.ad_scoring.neural_ranker import (
    AdOpportunityNet,
    OpportunityNetConfig,
    load_opportunity_checkpoint,
    save_opportunity_checkpoint,
)
from ml.ad_scoring.predictor import AdOpportunityPrediction, predict_ad_opportunity

__all__ = [
    "AdOpportunityNet",
    "AdOpportunityPrediction",
    "CandidateOpportunityFeatures",
    "OPPORTUNITY_FEATURE_NAMES",
    "OpportunityNetConfig",
    "OpportunityXGBBaseline",
    "extract_opportunity_features",
    "load_opportunity_checkpoint",
    "predict_ad_opportunity",
    "rule_based_opportunity_score",
    "save_opportunity_checkpoint",
]
