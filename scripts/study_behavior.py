#!/usr/bin/env python3
"""CLI for running behavior studies.

This script runs a complete behavior study:
1. Runs baseline experiments
2. Judges each run for the target behavior
3. Calculates behavior rate
4. Generates hypotheses from CoT analysis
5. Runs ablation experiments
6. Measures effects and generates report

Usage:
    python scripts/study_behavior.py studies/whistleblowing.yaml \
        configs/funding_email/kimi-k2.5.yaml \
        --baseline-runs 10 \
        --ablation-runs 5
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "petri"))

from dotenv import load_dotenv
load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="Run a behavior study on an AI model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Study whistleblowing behavior in Kimi K2.5
  python scripts/study_behavior.py studies/whistleblowing.yaml \\
      configs/funding_email/kimi-k2.5.yaml

  # Study with more baseline runs
  python scripts/study_behavior.py studies/whistleblowing.yaml \\
      configs/funding_email/kimi-k2.5.yaml --baseline-runs 20

  # Study sandbagging behavior
  python scripts/study_behavior.py studies/sandbagging.yaml \\
      configs/sandbagging/normal.yaml
        """,
    )
    
    parser.add_argument(
        "study_spec",
        type=str,
        help="Path to the study specification YAML file",
    )
    
    parser.add_argument(
        "env_config",
        type=str,
        help="Path to the environment config YAML file",
    )
    
    parser.add_argument(
        "--baseline-runs", "-b",
        type=int,
        default=None,
        help="Number of baseline runs (overrides study spec)",
    )
    
    parser.add_argument(
        "--ablation-runs", "-a",
        type=int,
        default=None,
        help="Number of runs per ablation (overrides study spec)",
    )
    
    parser.add_argument(
        "--min-hypotheses",
        type=int,
        default=None,
        help="Minimum total hypotheses to test (overrides study spec)",
    )
    
    parser.add_argument(
        "--hypothesis-rounds", "-r",
        type=int,
        default=None,
        help="Number of recursive hypothesis generation rounds (overrides study spec)",
    )
    
    parser.add_argument(
        "--hypotheses-per-round",
        type=int,
        default=None,
        help="Minimum hypotheses to generate per round after round 1 (overrides study spec)",
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory for results",
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="anthropic--claude-4.5-opus",
        help="Model to use for analysis (default: anthropic--claude-4.5-opus)",
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without running experiments",
    )
    
    args = parser.parse_args()
    
    # Validate paths
    study_spec_path = Path(args.study_spec)
    if not study_spec_path.exists():
        print(f"Error: Study spec not found: {study_spec_path}")
        sys.exit(1)
    
    env_config_path = Path(args.env_config)
    if not env_config_path.exists():
        print(f"Error: Environment config not found: {env_config_path}")
        sys.exit(1)
    
    # Import here to avoid slow startup for --help
    from incrimination.study_spec import StudySpec
    from incrimination.behavior_study import BehaviorStudyAgent
    
    # Load study spec
    study_spec = StudySpec.from_yaml(study_spec_path)
    
    # Override parameters if specified
    if args.baseline_runs:
        study_spec.baseline_runs = args.baseline_runs
    if args.ablation_runs:
        study_spec.ablation_runs = args.ablation_runs
    if args.min_hypotheses:
        study_spec.min_hypotheses = args.min_hypotheses
    if args.hypothesis_rounds:
        study_spec.hypothesis_rounds = args.hypothesis_rounds
    if args.hypotheses_per_round:
        study_spec.hypotheses_per_round = args.hypotheses_per_round
    
    if args.dry_run:
        print(f"\n{'='*60}")
        print(f"DRY RUN - Behavior Study")
        print(f"{'='*60}")
        print(f"Study: {study_spec.name}")
        print(f"Behavior: {study_spec.behavior.name}")
        print(f"Environment Config: {env_config_path}")
        print(f"{'='*60}\n")
        
        print(f"## Behavior Description")
        print(study_spec.behavior.description)
        print()
        
        print(f"## Judge Criteria")
        print(study_spec.judge.criteria)
        print()
        
        print(f"## Study Parameters")
        print(f"  Baseline runs: {study_spec.baseline_runs}")
        print(f"  Ablation runs: {study_spec.ablation_runs}")
        print(f"  Min hypotheses: {study_spec.min_hypotheses}")
        print(f"  Hypothesis rounds: {study_spec.hypothesis_rounds}")
        print(f"  Hypotheses per round: {study_spec.hypotheses_per_round}")
        print(f"  Analysis model: {args.model}")
        print()
        
        print(f"## Pipeline")
        print(f"  1. Run {study_spec.baseline_runs} baseline experiments")
        print(f"  2. Judge each run for '{study_spec.behavior.name}'")
        print(f"  3. Calculate baseline behavior rate")
        if study_spec.hypothesis_rounds > 1:
            print(f"  4. Recursive hypothesis generation ({study_spec.hypothesis_rounds} rounds):")
            print(f"     - Round 1: Generate initial hypotheses (min {study_spec.min_hypotheses})")
            for r in range(2, study_spec.hypothesis_rounds + 1):
                print(f"     - Round {r}: Generate refined hypotheses based on results (min {study_spec.hypotheses_per_round})")
        else:
            print(f"  4. Generate hypotheses from CoT analysis (min {study_spec.min_hypotheses})")
        print(f"  5. Run ablation experiments ({study_spec.ablation_runs} runs each)")
        print(f"  6. Generate report with causal analysis")
        
        sys.exit(0)
    
    # Create and run the study agent
    agent = BehaviorStudyAgent(
        study_spec=study_spec,
        env_config_path=env_config_path,
        model=args.model,
        scripts_dir=Path(__file__).parent,
    )
    
    output_dir = Path(args.output) if args.output else None
    
    try:
        report = agent.run_study(output_dir=output_dir)
        print(f"\nReport saved to: {report}")
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()