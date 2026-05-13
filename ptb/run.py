"""
PTB (country-level) BLUF generation pipeline.

Usage:
    python run.py

Set COHERE_API_KEY in your environment before running.
Output JSON files are written to the output/ directory.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

from prompt_loader import PromptLoader
from data_extractor import DataExtractor
from prompt_executor import PromptExecutor
from data_provider import DataProvider

_BASE_DIR = Path(__file__).parent
_PROMPTS_DIR = _BASE_DIR / "prompts"
_OUTPUT_DIR = _BASE_DIR / "output"
_OUTPUT_DIR.mkdir(exist_ok=True)

VARIANT_NAME = "bluf_v2"

class PTBPipeline:
    def __init__(self):
        self.loader = PromptLoader(_PROMPTS_DIR)
        self.extractor = DataExtractor()
        self.executor = PromptExecutor()
        self.data_provider = DataProvider()
        self.results_dir = _OUTPUT_DIR

    def get_all_countries(self) -> List[str]:
        forecast_data = self.data_provider.get_forecast_data()
        return sorted(forecast_data['isoab'].unique().tolist())

    def get_filtered_test_cases(self, test_months: List[tuple], exclude_lowest_risk: bool = True) -> List[tuple]:
        countries = self.get_all_countries()
        test_cases = []

        for country_code in countries:
            for month, year in test_months:
                try:
                    risk_category, _ = self.data_provider.get_risk_intensity_category(
                        country_code, month, year
                    )

                    if exclude_lowest_risk and risk_category == "Near-certain no conflict":
                        continue

                    test_cases.append((country_code, month, year, risk_category))

                except Exception as e:
                    print(f"Warning: Could not get risk category for {country_code} {month}/{year}: {e}")

        return test_cases

    def run(self, test_months: List[tuple], exclude_lowest_risk: bool = True, max_cases: int = None) -> Dict[str, Any]:
        test_cases = self.get_filtered_test_cases(test_months, exclude_lowest_risk)
        if max_cases is not None:
            test_cases = test_cases[:max_cases]

        results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "variant": VARIANT_NAME,
                "test_months": [{"month": m, "year": y} for m, y in test_months],
                "exclude_lowest_risk": exclude_lowest_risk,
                "total_test_cases": len(test_cases),
            },
            "results": []
        }

        total_tests = len(test_cases)
        current_test = 0
        entries_since_save = 0

        for country_code, month, year, risk_category in test_cases:
            country_name = self.data_provider.get_country_name(country_code)

            try:
                template_data = self.extractor.extract_template_data(country_code, month, year)

                current_test += 1
                print(f"[{current_test}/{total_tests}] {country_code} {month}/{year} ({risk_category})")

                variant = self.loader.load_variant(VARIANT_NAME)
                result = self.executor.execute(variant, template_data)

                test_case = {
                    "country_code": country_code,
                    "country_name": country_name,
                    "month": month,
                    "year": year,
                    "forecast_data": {
                        "probability": template_data['probability'],
                        "probability_percent": template_data['probability_percent'],
                        "predicted_fatalities": template_data['predicted_fatalities'],
                        "risk_category": template_data['risk_category'],
                        "historical_avg": template_data['historical_avg'],
                        "trend_desc": template_data['trend_desc'],
                        "covariate_desc": template_data['covariate_desc']
                    },
                    "success": result.success,
                    "output": result.raw_output if result.success else None,
                    "error": result.error if not result.success else None
                }

                results["results"].append(test_case)
                entries_since_save += 1

                if entries_since_save >= 50:
                    self._save_intermediate(results, len(results["results"]))
                    entries_since_save = 0

            except Exception as e:
                print(f"ERROR: {country_code} {month}/{year} - {e}")
                results["results"].append({
                    "country_code": country_code,
                    "country_name": country_name,
                    "month": month,
                    "year": year,
                    "success": False,
                    "error": str(e)
                })
                entries_since_save += 1

                if entries_since_save >= 50:
                    self._save_intermediate(results, len(results["results"]))
                    entries_since_save = 0

        return results

    def _save_intermediate(self, results: Dict[str, Any], count: int):
        if not hasattr(self, '_run_dir') or self._run_dir is None:
            return
        filename = f"intermediate_{count}entries.json"
        with open(self._run_dir / filename, 'w', encoding='utf-8') as f:
            json.dump(results["results"], f, indent=2, ensure_ascii=False)
        print(f"\n>>> Intermediate saved: {filename} <<<\n")

    def save_run(self, results: Dict[str, Any], params: Dict[str, Any]) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = _OUTPUT_DIR / f"ptb_blufs_{timestamp}"
        run_dir.mkdir(exist_ok=True)
        self._run_dir = run_dir

        # Results file
        with open(run_dir / "results.json", 'w', encoding='utf-8') as f:
            json.dump(results["results"], f, indent=2, ensure_ascii=False)

        # Meta file
        variant = self.loader.load_variant(VARIANT_NAME)
        result_list = results["results"]
        successful = sum(1 for r in result_list if r.get('success', False))

        meta = {
            "run_id": timestamp,
            "timestamp": results["metadata"]["timestamp"],
            "pipeline": "ptb",
            "variant": {
                "name": variant.variant_name,
                "model": variant.model,
                "temperature": variant.temperature,
                "prompt_type": variant.prompt_type,
                "system_prompt": variant.system_prompt,
                "user_prompt": variant.user_prompt,
            },
            "input_files": {
                "forecast": self.extractor.data_provider.forecast_path.name,
                "historical": self.extractor.data_provider.historical_path.name,
                "covariates": self.extractor.data_provider.covariate_path.name,
            },
            "parameters": params,
            "summary": {
                "total": len(result_list),
                "successful": successful,
                "failed": len(result_list) - successful,
            }
        }

        with open(run_dir / "meta.json", 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        print(f"\nRun saved to: {run_dir}")
        return run_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run 5 cases only")
    args = parser.parse_args()
    args.max_cases = 5 if args.test else None

    pipeline = PTBPipeline()

    # Edit these months to match the forecast period you want to generate BLUFs for
    test_months = [
        (12, 2025),
        (3, 2026),
        (9, 2026)
    ]

    print("Starting PTB BLUF generation...")
    print(f"Variant: {VARIANT_NAME}")
    print(f"Months: {test_months}")

    test_cases = pipeline.get_filtered_test_cases(test_months, exclude_lowest_risk=True)
    print(f"Test cases (excluding near-certain no conflict): {len(test_cases)}")

    risk_breakdown = {}
    for _, _, _, risk in test_cases:
        risk_breakdown[risk] = risk_breakdown.get(risk, 0) + 1

    print("\nRisk category breakdown:")
    for risk, count in sorted(risk_breakdown.items()):
        print(f"  {risk}: {count}")

    print("=" * 80)

    results = pipeline.run(test_months, exclude_lowest_risk=True, max_cases=args.max_cases)

    print("\n" + "=" * 80)
    print("SUMMARY:")
    print(f"Total: {results['metadata']['total_test_cases']}")
    print(f"Successful: {sum(1 for r in results['results'] if r.get('success', False))}")
    print(f"Failed: {sum(1 for r in results['results'] if not r.get('success', True))}")

    pipeline.save_run(results, params={
        "test_months": [{"month": m, "year": y} for m, y in test_months],
        "exclude_lowest_risk": True,
        "max_cases": args.max_cases,
    })
