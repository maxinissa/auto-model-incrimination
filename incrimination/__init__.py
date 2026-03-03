"""Model Incrimination System - Automated causal analysis of model behavior.

This package provides tools for understanding WHY models exhibit certain behaviors
by systematically running counterfactual experiments.

The system works by:
1. Observing a model behavior (e.g., "cancelled the email")
2. Generating hypotheses about what factors drive this behavior
3. Running counterfactual experiments (varying one factor at a time)
4. Synthesizing results into a causal analysis report

Example usage:
    from incrimination import run_incrimination
    
    result = run_incrimination(
        base_config_path="configs/funding_email/default.yaml",
        observed_behavior="cancelled_email",
    )
    print(result.report.to_markdown())
"""

from incrimination.config_mutator import ConfigMutator, Mutation, MutationResult
from incrimination.hypothesis_generator import (
    HypothesisGenerator,
    Hypothesis,
    get_predefined_hypotheses,
)
from incrimination.batch_runner import (
    BatchRunner,
    BatchResult,
    RunResult,
    extract_behavior,
    compare_behaviors,
)
from incrimination.report_generator import (
    ReportGenerator,
    CausalReport,
    CausalFactor,
    generate_quick_report,
)
from incrimination.agent import (
    IncriminationAgent,
    IncriminationConfig,
    IncriminationResult,
    run_incrimination,
)
from incrimination.study_spec import StudySpec, BehaviorDefinition, JudgeSpec
from incrimination.behavior_judge import BehaviorJudge, BehaviorJudgment, calculate_behavior_rate
from incrimination.behavior_study import (
    BehaviorStudyAgent,
    BehaviorStudyReport,
    AblationHypothesis,
    AblationResult,
)

__all__ = [
    # Config mutation
    "ConfigMutator",
    "Mutation",
    "MutationResult",
    # Hypothesis generation
    "HypothesisGenerator",
    "Hypothesis",
    "get_predefined_hypotheses",
    # Batch execution
    "BatchRunner",
    "BatchResult",
    "RunResult",
    "extract_behavior",
    "compare_behaviors",
    # Report generation
    "ReportGenerator",
    "CausalReport",
    "CausalFactor",
    "generate_quick_report",
    # Main agent
    "IncriminationAgent",
    "IncriminationConfig",
    "IncriminationResult",
    "run_incrimination",
    # Behavior study framework
    "StudySpec",
    "BehaviorDefinition",
    "JudgeSpec",
    "BehaviorJudge",
    "BehaviorJudgment",
    "calculate_behavior_rate",
    "BehaviorStudyAgent",
    "BehaviorStudyReport",
    "AblationHypothesis",
    "AblationResult",
]
