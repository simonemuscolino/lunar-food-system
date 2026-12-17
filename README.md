# 30-Day Lunar Base Crew Food System

A Python engineering simulator for the food-system concept developed for a 30-day lunar surface mission supporting six crew members (3 women and 3 men).

The project couples mission logistics, food mass and stowage sizing, nutritional calculations, water balance, ECLSS gas estimates, a 10-day cyclic menu, and a 30-day ingredient Bill of Materials (BOM).

## Project contents

```text
lunar-food-system/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── lunar_diet_simulator.py
├── tests/
│   └── test_simulator.py
├── docs/
│   └── final_report.docx
└── outputs/
    ├── lunar_10d_cyclic_menu.csv
    ├── lunar_30d_ingredients_bom.csv
    └── lunar_diet_simulation_dashboard.png
```

## Mission baseline

| Parameter | Baseline |
|---|---:|
| Crew | 6 (3 women, 3 men) |
| Nominal surface stay | 30 days |
| Contingency reserve | 10% |
| Daily energy requirement | 3,050 kcal/person/day |
| Daily physical training | 2 h/person |
| Freeze-dried food fraction | 85% |
| Packaging tare assumption | 6% |
| Water Recovery System efficiency | 98% |
| Menu structure | 10-day cycle repeated 3 times |

## Main model capabilities

- Mission-level food upmass and stowage estimates.
- Macronutrient and selected micronutrient accounting.
- Simplified metabolic water and ECLSS O2/CO2 estimates.
- Comparison of four food-system architectures.
- Parametric mission-duration sweep.
- Scaled 10-day menu and ingredient aggregation for the full crew.
- CSV exports and a four-panel engineering dashboard.

## Results reproduced by the supplied model

The current baseline run produces:

- **132 unique ingredients** in the bottom-up BOM.
- **133.15 kg** total packaged food mass from the BOM aggregation.
- **134.77 kg** top-down packaged-food estimate from the system-level sizing model (approximately 134.8 kg when rounded).
- Three generated outputs: the 10-day menu CSV, 30-day BOM CSV, and simulation dashboard PNG.

The BOM and top-down sizing are separate calculation paths. Their values are intentionally reported separately rather than treated as identical.

## Requirements

- Python 3.10 or newer
- NumPy
- pandas
- Matplotlib

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the simulator

From the repository root:

```bash
python src/lunar_diet_simulator.py
```

The script prints the principal tables and writes the generated files to `outputs/`.

## Run the tests

From the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests check baseline mission assumptions and key model outputs. They are regression checks for the supplied implementation, not independent validation of the underlying physiological or engineering assumptions.

## Important scope and limitations

This repository preserves the supplied project model and its assumptions. The calculations are conceptual sizing estimates, not a qualified spacecraft food system, clinical nutrition plan, or flight-certified ECLSS design.

In particular, the nutritional targets, food energy densities, packaging tare, stowage density, water-recovery efficiency, metabolic-water yields, and gas-exchange estimates are model inputs or simplified assumptions. They should not be interpreted as experimentally validated performance.

The report and model contain both bottom-up recipe aggregation and top-down system sizing. Small differences between these approaches are expected and should remain visible during interpretation.

## Report

The final group report is included in [`docs/final_report.docx`](docs/final_report.docx).

## Reproducibility

The generated CSV files and dashboard are committed under `outputs/` so that readers can inspect the baseline results without running the model first. Re-running the script regenerates them from the Python implementation.
