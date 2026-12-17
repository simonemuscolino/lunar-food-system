import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lunar_diet_simulator import MissionParams, LunarDietSimulator


class LunarDietSimulatorTests(unittest.TestCase):
    def setUp(self):
        self.sim = LunarDietSimulator(MissionParams())

    def test_baseline_mission_configuration(self):
        p = self.sim.p
        self.assertEqual(p.n_crew, 6)
        self.assertEqual(p.n_women + p.n_men, 6)
        self.assertEqual(p.duration_days, 30)
        self.assertAlmostEqual(p.eff_kcal_pax_day, 3050.0)

    def test_bom_baseline(self):
        bom, summary = self.sim.generate_ingredient_bill_of_materials()
        self.assertEqual(summary["Total_Unique_Ingredients"], 132)
        self.assertAlmostEqual(
            summary["GRAND_TOTAL_FOOD_UPMASS_KG"], 133.15, places=2
        )
        self.assertEqual(len(bom), 132)

    def test_system_level_top_down_mass(self):
        df = self.sim.compute_system_outputs()
        row = df.loc[
            df["Metric"] == "TOTAL PACKAGED LUNAR FOOD UPMASS"
        ].iloc[0]
        self.assertAlmostEqual(
            row["Total_Mission_Incl_Reserve"], 134.77, places=1
        )

    def test_menu_has_40_meal_events(self):
        menu = self.sim.get_10day_cyclic_menu()
        self.assertEqual(len(menu), 40)


if __name__ == "__main__":
    unittest.main()
