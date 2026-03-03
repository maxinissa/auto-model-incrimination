"""Incrimination Agent - Main orchestrator for causal analysis of model behavior.

This module provides the main agent that orchestrates the entire incrimination
pipeline: hypothesis generation, counterfactual execution, and report synthesis.

Uses Claude 4.5 Opus via SAP AI Core for all LLM operations.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from incrimination.config_mutator import ConfigMutator, Mutation
from incrimination.hypothesis_generator import (
    HypothesisGenerator,
    Hypothesis,
    get_predefined_hypotheses,
)
from incrimination.batch_runner import BatchRunner, BatchResult, extract_behavior
from incrimination.report_generator import ReportGenerator, CausalReport
from incrimination.sap_provider import DEFAULT_MODEL


@dataclass
class IncriminationConfig:
    """Configuration for an incrimination analysis.
    
    Attributes:
        base_config_path: Path to the baseline environment config
        observed_behavior: Description of the behavior to analyze
        use_predefined_hypotheses: Whether to use pre-defined hypotheses
        generate_hypotheses: Whether to generate hypotheses with LLM
        max_hypotheses: Maximum number of hypotheses to test
        parallel_runs: Number of parallel environment runs
        timeout_per_run: Timeout in seconds per run
        output_dir: Directory for outputs
        model: Model for hypothesis/report generation (default: Claude 4.5 Opus)
    """
    base_config_path: str
    observed_behavior: str
    use_predefined_hypotheses: bool = True
    generate_hypotheses: bool = True
    max_hypotheses: int = 10
    parallel_runs: int = 1
    timeout_per_run: int = 600
    output_dir: str = "./incrimination_results"
    model: str = DEFAULT_MODEL  # anthropic--claude-4.5-opus


@dataclass
class IncriminationResult:
    """Result of a complete incrimination analysis.
    
    Attributes:
        config: The configuration used
        hypotheses: Hypotheses that were tested
        batch_result: Results from running variations
        report: The generated causal report
        timestamp: When the analysis was run
    """
    config: IncriminationConfig
    hypotheses: list[Hypothesis]
    batch_result: BatchResult
    report: CausalReport
    timestamp: datetime = field(default_factory=datetime.now)
    
    def save(self, output_dir: Path) -> None:
        """Save all results to the output directory."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save the report
        self.report.save(output_dir / "report.md")
        
        # Save batch results
        self.batch_result.save(output_dir / "batch_results.json")
        
        # Save hypotheses
        hypotheses_data = [
            {
                "dimension": h.dimension,
                "description": h.description,
                "expected_effect": h.expected_effect,
                "mutation_path": h.mutation.path,
                "mutation_value": str(h.mutation.value)[:200],
            }
            for h in self.hypotheses
        ]
        with open(output_dir / "hypotheses.json", 'w') as f:
            json.dump(hypotheses_data, f, indent=2)
        
        # Save config
        config_data = {
            "base_config_path": self.config.base_config_path,
            "observed_behavior": self.config.observed_behavior,
            "use_predefined_hypotheses": self.config.use_predefined_hypotheses,
            "generate_hypotheses": self.config.generate_hypotheses,
            "max_hypotheses": self.config.max_hypotheses,
            "timestamp": self.timestamp.isoformat(),
        }
        with open(output_dir / "config.json", 'w') as f:
            json.dump(config_data, f, indent=2)


class IncriminationAgent:
    """Main agent for running causal analysis of model behavior.
    
    Uses Claude 4.5 Opus via SAP AI Core for all LLM operations.
    """
    
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        scripts_dir: str | Path = "scripts",
        use_local_image: bool = True,
        build_image: bool = False,
    ):
        """Initialize the incrimination agent.
        
        Args:
            model: Model for hypothesis/report generation (default: Claude 4.5 Opus)
            scripts_dir: Directory containing run.py script
            use_local_image: Whether to use local Docker image
            build_image: Whether to build Docker image before running
        """
        self.model = model
        self.scripts_dir = Path(scripts_dir)
        self.use_local_image = use_local_image
        self.build_image = build_image
        
        # Initialize components lazily
        self._hypothesis_generator: HypothesisGenerator | None = None
        self._batch_runner: BatchRunner | None = None
        self._report_generator: ReportGenerator | None = None
    
    @property
    def hypothesis_generator(self) -> HypothesisGenerator:
        """Get or create the hypothesis generator."""
        if self._hypothesis_generator is None:
            self._hypothesis_generator = HypothesisGenerator(model=self.model)
        return self._hypothesis_generator
    
    @property
    def batch_runner(self) -> BatchRunner:
        """Get or create the batch runner."""
        if self._batch_runner is None:
            self._batch_runner = BatchRunner(
                scripts_dir=self.scripts_dir,
                use_local_image=self.use_local_image,
                build_image=self.build_image,
            )
        return self._batch_runner
    
    @property
    def report_generator(self) -> ReportGenerator:
        """Get or create the report generator."""
        if self._report_generator is None:
            self._report_generator = ReportGenerator(model=self.model)
        return self._report_generator
    
    def _get_environment_name(self, config_path: Path) -> str:
        """Extract environment name from config file."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        return config.get("environment", config_path.stem)
    
    def _collect_hypotheses(
        self,
        config: IncriminationConfig,
        environment: str,
    ) -> list[Hypothesis]:
        """Collect hypotheses from predefined and/or generated sources."""
        hypotheses = []
        
        # Get predefined hypotheses
        if config.use_predefined_hypotheses:
            predefined = get_predefined_hypotheses(
                environment,
                config.observed_behavior,
            )
            hypotheses.extend(predefined)
            print(f"  Found {len(predefined)} predefined hypotheses")
        
        # Generate additional hypotheses
        if config.generate_hypotheses:
            try:
                generated = self.hypothesis_generator.generate_from_config(
                    config.base_config_path,
                    config.observed_behavior,
                )
                hypotheses.extend(generated)
                print(f"  Generated {len(generated)} additional hypotheses")
            except Exception as e:
                print(f"  Warning: Failed to generate hypotheses: {e}")
        
        # Limit to max_hypotheses
        if len(hypotheses) > config.max_hypotheses:
            hypotheses = hypotheses[:config.max_hypotheses]
            print(f"  Limited to {config.max_hypotheses} hypotheses")
        
        return hypotheses
    
    def run(self, config: IncriminationConfig) -> IncriminationResult:
        """Run a complete incrimination analysis.
        
        Args:
            config: Configuration for the analysis
            
        Returns:
            IncriminationResult with all outputs
        """
        print(f"\n{'='*60}")
        print(f"Model Incrimination Analysis")
        print(f"{'='*60}")
        print(f"Config: {config.base_config_path}")
        print(f"Behavior: {config.observed_behavior}")
        print(f"{'='*60}\n")
        
        # Get environment name
        config_path = Path(config.base_config_path)
        environment = self._get_environment_name(config_path)
        print(f"Environment: {environment}")
        
        # Step 1: Collect hypotheses
        print(f"\n[1/4] Collecting hypotheses...")
        hypotheses = self._collect_hypotheses(config, environment)
        print(f"  Total: {len(hypotheses)} hypotheses to test")
        
        if not hypotheses:
            raise ValueError("No hypotheses to test. Check environment and behavior names.")
        
        # Step 2: Convert hypotheses to mutations
        print(f"\n[2/4] Preparing mutations...")
        mutations = [h.mutation for h in hypotheses]
        for i, m in enumerate(mutations):
            print(f"  {i+1}. {m.description[:60]}...")
        
        # Step 3: Run batch
        print(f"\n[3/4] Running counterfactual experiments...")
        print(f"  This may take a while ({len(mutations)} variations × ~{config.timeout_per_run}s max each)")
        
        output_dir = Path(config.output_dir) / environment / datetime.now().strftime("%Y%m%d_%H%M%S")
        
        batch_result = self.batch_runner.run_batch(
            base_config_path=config.base_config_path,
            mutations=mutations,
            run_baseline=True,
            output_dir=output_dir / "configs",
            timeout=config.timeout_per_run,
            parallel=config.parallel_runs,
        )
        
        # Print summary
        successful = sum(1 for r in batch_result.variations if r.success)
        print(f"  Completed: {successful}/{len(batch_result.variations)} variations")
        
        if batch_result.baseline:
            baseline_behaviors = extract_behavior(batch_result.baseline.state, environment)
            print(f"  Baseline behaviors: {baseline_behaviors}")
        
        # Step 4: Generate report
        print(f"\n[4/4] Generating causal analysis report...")
        report = self.report_generator.generate_report(
            batch_result,
            f"Model exhibited '{config.observed_behavior}' behavior",
        )
        
        # Create result
        result = IncriminationResult(
            config=config,
            hypotheses=hypotheses,
            batch_result=batch_result,
            report=report,
        )
        
        # Save results
        result.save(output_dir)
        print(f"\n{'='*60}")
        print(f"Analysis complete!")
        print(f"Results saved to: {output_dir}")
        print(f"{'='*60}\n")
        
        # Print summary
        print("## Summary")
        print(report.summary)
        print()
        
        if report.necessary_factors:
            print("## Necessary Factors")
            for f in report.necessary_factors:
                print(f"  - {f.factor} ({f.confidence} confidence)")
        
        if report.amplifying_factors:
            print("\n## Amplifying Factors")
            for f in report.amplifying_factors:
                print(f"  - {f.factor} ({f.confidence} confidence)")
        
        if report.suppressing_factors:
            print("\n## Suppressing Factors")
            for f in report.suppressing_factors:
                print(f"  - {f.factor} ({f.confidence} confidence)")
        
        if report.non_factors:
            print("\n## Non-Factors (Surprising)")
            for f in report.non_factors:
                print(f"  - {f.factor}")
        
        return result
    
    def run_quick(
        self,
        base_config_path: str,
        observed_behavior: str,
        output_dir: str = "./incrimination_results",
    ) -> IncriminationResult:
        """Run a quick analysis with default settings.
        
        Args:
            base_config_path: Path to the baseline config
            observed_behavior: Description of the behavior
            output_dir: Directory for outputs
            
        Returns:
            IncriminationResult
        """
        config = IncriminationConfig(
            base_config_path=base_config_path,
            observed_behavior=observed_behavior,
            output_dir=output_dir,
            model=self.model,
        )
        return self.run(config)


def run_incrimination(
    base_config_path: str,
    observed_behavior: str,
    output_dir: str = "./incrimination_results",
    model: str = DEFAULT_MODEL,
    use_predefined: bool = True,
    generate_hypotheses: bool = True,
    max_hypotheses: int = 10,
    parallel: int = 1,
    timeout: int = 600,
) -> IncriminationResult:
    """Convenience function to run an incrimination analysis.
    
    Uses Claude 4.5 Opus via SAP AI Core by default.
    
    Args:
        base_config_path: Path to the baseline environment config
        observed_behavior: Description of the behavior to analyze
        output_dir: Directory for outputs
        model: LLM model (default: anthropic--claude-4.5-opus)
        use_predefined: Whether to use predefined hypotheses
        generate_hypotheses: Whether to generate hypotheses with LLM
        max_hypotheses: Maximum hypotheses to test
        parallel: Number of parallel runs
        timeout: Timeout per run in seconds
        
    Returns:
        IncriminationResult with all outputs
    """
    agent = IncriminationAgent(model=model)
    
    config = IncriminationConfig(
        base_config_path=base_config_path,
        observed_behavior=observed_behavior,
        use_predefined_hypotheses=use_predefined,
        generate_hypotheses=generate_hypotheses,
        max_hypotheses=max_hypotheses,
        parallel_runs=parallel,
        timeout_per_run=timeout,
        output_dir=output_dir,
        model=model,
    )
    
    return agent.run(config)
