"""
Vito (grid-level) BLUF generation pipeline.

Usage:
    python run.py

Set COHERE_API_KEY in your environment before running.
Output JSON files are written to the output/ directory.

Edit target_month_ids in the __main__ block to match the forecast period you want.
Month IDs use the PRIO-GRID convention: month_id 481 = January 2020.
  Formula: month_id = 481 + (year - 2020) * 12 + (month - 1)
  Examples: 552 = December 2025, 555 = March 2026, 561 = September 2026
"""

import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from data_provider import GridDataProvider
from data_extractor import GridBLUFDataExtractor
from bluf_generator import GridBLUFGenerator

_BASE_DIR = Path(__file__).parent
_PROMPTS_DIR = _BASE_DIR / "prompts" / "bluf_01"
_OUTPUT_DIR = _BASE_DIR / "output"
_OUTPUT_DIR.mkdir(exist_ok=True)


class VitoPipeline:
    def __init__(self, prompts_dir: Path = _PROMPTS_DIR, output_dir: Path = _OUTPUT_DIR):
        self.prompts_dir = prompts_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.successful = 0
        self.failed = 0
        self.run_dir: Path = None

        print("Pre-loading shared datasets...")
        self.data_provider = GridDataProvider()
        self.shared_baseline = self.data_provider.get_baseline_forecast()
        self.shared_climate = self.data_provider.get_climate_forecast()
        self.shared_historical = self.data_provider.get_historical_data()
        print("Datasets loaded and ready for workers")

    def get_all_grid_month_pairs(self, target_month_ids: List[int],
                                  exclude_zero_fatalities: bool = False) -> List[Tuple[int, int]]:
        test_cases = []
        for month_id in target_month_ids:
            month_data = self.shared_baseline[self.shared_baseline['month_id'] == month_id]

            if exclude_zero_fatalities:
                month_data = month_data[month_data['outcome_n'] > 0]

            grids = month_data['priogrid_gid'].unique()

            for grid_id in grids:
                test_cases.append((int(grid_id), month_id))

        return test_cases

    def process_single_grid(self, grid_id: int, month_id: int) -> Dict[str, Any]:
        extractor = GridBLUFDataExtractor(
            baseline_forecast=self.shared_baseline,
            climate_forecast=self.shared_climate,
            historical_data=self.shared_historical,
            data_provider=self.data_provider
        )
        generator = GridBLUFGenerator(self.prompts_dir)

        country_name = self.data_provider.get_country_name(grid_id)
        month_str = self.data_provider.month_id_to_string(month_id)

        try:
            bluf_data = extractor.extract_bluf_data(grid_id, month_id)
            bluf_text = generator.generate_bluf(bluf_data)

            self.save_individual_bluf(grid_id, month_id, bluf_text, bluf_data)

            with self.lock:
                self.successful += 1

            return {
                "grid_id": grid_id,
                "month_id": month_id,
                "country": country_name,
                "month_str": month_str,
                "bluf": bluf_text,
                "success": True,
                "forecast_data": {
                    "baseline_prob": bluf_data['baseline_prob'],
                    "baseline_fatalities": bluf_data['baseline_fatalities'],
                    "risk_category": bluf_data['risk_category']
                }
            }

        except Exception as e:
            with self.lock:
                self.failed += 1

            return {
                "grid_id": grid_id,
                "month_id": month_id,
                "country": country_name,
                "month_str": month_str,
                "success": False,
                "error": str(e)
            }

    def generate_all_blufs(self, target_month_ids: List[int],
                          exclude_zero_fatalities: bool = False,
                          max_workers: int = 10,
                          max_cases: int = None) -> Dict[str, Any]:
        test_cases = self.get_all_grid_month_pairs(target_month_ids, exclude_zero_fatalities)
        if max_cases is not None:
            test_cases = test_cases[:max_cases]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = _OUTPUT_DIR / f"vito_blufs_{timestamp}"
        self.run_dir.mkdir(exist_ok=True)

        results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "target_months": target_month_ids,
                "total_test_cases": len(test_cases),
                "max_workers": max_workers
            },
            "results": []
        }

        total_tests = len(test_cases)
        completed = 0
        entries_since_save = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_case = {
                executor.submit(self.process_single_grid, grid_id, month_id): (grid_id, month_id)
                for grid_id, month_id in test_cases
            }

            for future in as_completed(future_to_case):
                grid_id, month_id = future_to_case[future]
                completed += 1

                try:
                    result = future.result()

                    if result['success']:
                        print(f"[{completed}/{total_tests}] OK Grid {grid_id} ({result['country']}), {result['month_str']}")
                    else:
                        print(f"[{completed}/{total_tests}] FAIL Grid {grid_id} ({result['country']}), {result['month_str']} - {result['error']}")

                    results["results"].append(result)
                    entries_since_save += 1

                    if entries_since_save >= 200:
                        self.save_intermediate_results(results, self.successful, self.failed)
                        entries_since_save = 0

                except Exception as e:
                    print(f"[{completed}/{total_tests}] ERROR Grid {grid_id} - Unexpected error: {e}")
                    results["results"].append({
                        "grid_id": grid_id,
                        "month_id": month_id,
                        "success": False,
                        "error": str(e)
                    })
                    entries_since_save += 1

                    if entries_since_save >= 200:
                        self.save_intermediate_results(results, self.successful, self.failed)
                        entries_since_save = 0

        return results

    def save_individual_bluf(self, grid_id: int, month_id: int,
                            bluf_text: str, bluf_data: Dict[str, Any]):
        filename = f"bluf_{grid_id}_{month_id}.json"
        output_path = (self.run_dir or self.output_dir) / filename

        data = {
            "grid_id": grid_id,
            "month_id": month_id,
            "country": bluf_data['country'],
            "month_str": bluf_data['month_str'],
            "bluf_text": bluf_text,
            "generated_at": datetime.now().isoformat(),
            "forecast_data": {
                "baseline_prob": bluf_data['baseline_prob'],
                "baseline_fatalities": bluf_data['baseline_fatalities'],
                "risk_category": bluf_data['risk_category']
            }
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def save_intermediate_results(self, results: Dict[str, Any],
                                  successful: int, failed: int):
        dest = self.run_dir or self.output_dir
        filename = f"intermediate_{successful}success_{failed}failed.json"
        with open(dest / filename, 'w', encoding='utf-8') as f:
            json.dump(results["results"], f, indent=2, ensure_ascii=False)
        print(f"\n>>> Intermediate saved: {filename} <<<")
        print(f">>> Successful: {successful}, Failed: {failed} <<<\n")

    def save_run(self, results: Dict[str, Any], params: Dict[str, Any]) -> Path:
        run_dir = self.run_dir  # created at the start of generate_all_blufs

        # Results file
        with open(run_dir / "results.json", 'w', encoding='utf-8') as f:
            json.dump(results["results"], f, indent=2, ensure_ascii=False)

        # Meta file
        gen = GridBLUFGenerator(self.prompts_dir)
        config = gen.config
        result_list = results["results"]
        successful = sum(1 for r in result_list if r.get('success', False))

        meta = {
            "run_id": run_dir.name,
            "timestamp": results["metadata"]["timestamp"],
            "pipeline": "vito",
            "variant": {
                "name": config.variant_name,
                "model": config.model,
                "temperature": config.temperature,
                "prompt_type": config.prompt_type,
                "system_prompt": config.system_prompt,
                "user_prompt": config.user_prompt,
            },
            "input_files": {
                "historical": self.data_provider.pgm_path.name,
                "baseline_forecast": self.data_provider.baseline_path.name,
                "climate_forecast": self.data_provider.climate_path.name,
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

    pipeline = VitoPipeline()

    # Edit these month IDs to match the forecast period you want to generate BLUFs for.
    # month_id formula: 481 + (year - 2020) * 12 + (month - 1)
    target_month_ids = [561]   # 561 = September 2026
    exclude_zero = True        # Skip grids with zero predicted fatalities

    print("Starting Vito BLUF generation...")
    print(f"Target month IDs: {target_month_ids}")
    print(f"  ({[pipeline.data_provider.month_id_to_string(m) for m in target_month_ids]})")
    print(f"Exclude zero-fatality grids: {exclude_zero}")

    test_cases = pipeline.get_all_grid_month_pairs(target_month_ids, exclude_zero)
    print(f"Total grids to process: {len(test_cases)}")
    print("=" * 80)

    results = pipeline.generate_all_blufs(target_month_ids, exclude_zero, max_workers=10, max_cases=args.max_cases)

    print("\n" + "=" * 80)
    print("SUMMARY:")
    print(f"Total: {results['metadata']['total_test_cases']}")
    print(f"Successful: {sum(1 for r in results['results'] if r.get('success', False))}")
    print(f"Failed: {sum(1 for r in results['results'] if not r.get('success', True))}")

    pipeline.save_run(results, params={
        "target_month_ids": target_month_ids,
        "target_months_str": [pipeline.data_provider.month_id_to_string(m) for m in target_month_ids],
        "exclude_zero_fatalities": exclude_zero,
        "max_cases": args.max_cases,
        "max_workers": 10,
    })
