"""
Dynamic Simulation Model - Lunar Base Crew Food System (6 Astronauts: 3F / 3M)
=============================================================================
Parametric simulator for sizing lunar launch upmass, stowage volume (CTB),
water balance (WRS), ECLSS metabolic gas coupling (O2/CO2), nutritional
and nutraceutical profiles (Smart Meals), crew galley time, waste minimization,
and complete 30-day ingredient Bill of Materials (BOM).

Mission Brief Compliance:
1. Crew & Metabolism: 6 astronauts (3 women, 3 men), uniform metabolic profile
   including 2 hours/day of physical training (3,050 kcal/pax/day).
2. Duration: 30 days on the Moon (no intermediate resupply).
3. Mass Optimization: 85% freeze-dried high-energy density rations (4.90 kcal/g).
4. Time Optimization: < 5 min/meal galley prep via PWD + reusable warming sleeves.
5. Waste Minimization (Noé Waste): Edible alginate/pullulan films (6% non-edible tare).
6. Creativity: 10-day modular cycle x 3 + 12-flavor aromatic booster kit.
7. Output Deliverable: Full aggregated ingredient list and total food mass.
"""

from dataclasses import dataclass
import math
import re
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class MissionParams:
    """Configurable lunar mission, physiological, and food-system input parameters."""
    # Mission & Logistics
    n_crew: int = 6                        # [pax] Crew size (3 Women + 3 Men)
    n_women: int = 3                       # [pax] Female crew members
    n_men: int = 3                         # [pax] Male crew members
    duration_days: int = 30                # [days] Total lunar surface stay
    resupply_interval_days: int = 30       # [days] Single-launch autonomous mission
    contingency_margin: float = 0.10       # [-] Contingency / reserve margin (+10% = 3 days)
    launch_cost_per_kg: float = 100000.0   # [$/kg] Specific Lunar Surface cargo cost (TLI/Lander)

    # Physiology & Nutrition (Uniform Metabolic Level + 2h/day Physical Training)
    body_mass_kg: float = 72.0             # [kg] Reference uniform crew body mass (3F/3M average)
    kcal_resting_nominal: float = 2650.0   # [kcal/pax/day] Baseline lunar habitat metabolic demand
    training_hours_per_day: float = 2.0    # [h/pax/day] Mandatory daily physical countermeasure training
    training_kcal_per_hour: float = 200.0  # [kcal/h] Net energy expenditure during 1/6g resistive/aerobic exercise
    pct_cho: float = 0.52                  # [-] Carbohydrate energy share (4 kcal/g)
    pct_pro: float = 0.18                  # [-] Plant protein energy share (4 kcal/g)
    pct_fat: float = 0.30                  # [-] Unsaturated lipid energy share (9 kcal/g)

    # Food Technology & Project Criteria
    pct_freeze_dried: float = 0.85         # [-] Freeze-dried / dehydrated food fraction
    rho_e_dry_kcal_g: float = 4.90         # [kcal/g] Energy density of freeze-dried meals
    rho_e_comp_kcal_g: float = 3.90        # [kcal/g] Energy density of compact bars / thermostabilized items
    pct_packaging_waste: float = 0.06      # [-] Non-edible packaging tare (Noé Waste = 6%)

    # Lunar Habitat Stowage Hardware
    bulk_density_kg_m3: float = 520.0      # [kg/m³] Bulk packing density of stowed food
    ctb_packing_efficiency: float = 0.85   # [-] Geometric packing efficiency inside CTB
    ctb_volume_liters: float = 53.0        # [L] Volume of a single Cargo Transfer Bag (1.0 CTB)

    # Water, ECLSS & In-Situ Cultivation
    wrs_efficiency: float = 0.98           # [-] Closed-loop Water Recovery System (WRS) efficiency
    w_drink_l_pax_day: float = 1.80        # [L/pax/day] Direct hydration water (increased for 2h/day exercise)
    k_rehyd_l_per_kg_dry: float = 2.00     # [L/kg dry] Rehydration water ratio from PWD (75°C)
    in_situ_veg_kg_pax_day: float = 0.030  # [kg/pax/day] Fresh in-situ harvest from Lunar Greenhouse/APH

    # Galley Operations & Creativity
    t_prep_min_per_meal: float = 4.5       # [min/meal] Average preparation time per main meal
    meals_per_day: int = 3                 # [meals/day] Main meals requiring galley prep (snacks = 0 min)
    menu_cycle_days: int = 10              # [days] Cyclic menu rotation period (x3 = 30 days)

    @property
    def eff_kcal_pax_day(self) -> float:
        """Total uniform daily energy requirement including 2h/day physical training."""
        return self.kcal_resting_nominal + (self.training_hours_per_day * self.training_kcal_per_hour)

    def __post_init__(self):
        if self.n_women + self.n_men != self.n_crew:
            raise ValueError("n_women + n_men must equal n_crew.")
        macro_sum = round(self.pct_cho + self.pct_pro + self.pct_fat, 6)
        if not math.isclose(macro_sum, 1.0, rel_tol=1e-4):
            raise ValueError(
                f"Macronutrient energy shares must sum to 1.0 (100%), got: {macro_sum:.4f}"
            )


class LunarDietSimulator:
    """Dynamic engineering simulation engine for the Lunar crew food system."""

    def __init__(self, params: MissionParams):
        self.p = params

    def compute_system_outputs(self) -> pd.DataFrame:
        """Computes all 19 system-level metrics across 4 operational scales."""
        p = self.p
        resupply_days = min(p.duration_days, p.resupply_interval_days)
        n_launches = math.ceil(p.duration_days / p.resupply_interval_days)
        mult_resupply = p.n_crew * resupply_days * (1.0 + p.contingency_margin)
        mult_total = p.n_crew * p.duration_days * (1.0 + p.contingency_margin)

        # Unit quantities (per astronaut / day, uniform across 3F & 3M)
        eff_kcal_pax = p.eff_kcal_pax_day
        avg_rho_e = (
            p.pct_freeze_dried * p.rho_e_dry_kcal_g
            + (1.0 - p.pct_freeze_dried) * p.rho_e_comp_kcal_g
        )
        m_net_pax = (eff_kcal_pax / avg_rho_e) / 1000.0
        m_pack_pax = m_net_pax * p.pct_packaging_waste
        m_tot_pax = m_net_pax + m_pack_pax

        vol_l_pax = (m_tot_pax / p.bulk_density_kg_m3) * 1000.0 / p.ctb_packing_efficiency
        vol_m3_pax = vol_l_pax / 1000.0
        ctb_pax = vol_l_pax / p.ctb_volume_liters

        w_rehyd_pax = m_net_pax * p.pct_freeze_dried * p.k_rehyd_l_per_kg_dry
        w_tot_pax = w_rehyd_pax + p.w_drink_l_pax_day
        w_loss_pax = w_tot_pax * (1.0 - p.wrs_efficiency)

        # Metabolic water generated from substrate oxidation (0.60 g/g CHO, 0.41 g/g PRO, 1.07 g/g FAT)
        g_cho = (eff_kcal_pax * p.pct_cho) / 4.0
        g_pro = (eff_kcal_pax * p.pct_pro) / 4.0
        g_fat = (eff_kcal_pax * p.pct_fat) / 9.0
        w_metab_pax = (g_cho * 0.60 + g_pro * 0.41 + g_fat * 1.07) / 1000.0
        w_bal_pax = w_metab_pax - w_loss_pax

        veg_pax = p.in_situ_veg_kg_pax_day
        t_galley_pax = (p.t_prep_min_per_meal * p.meals_per_day) / 60.0
        t_saved_pax = ((15.0 - p.t_prep_min_per_meal) * p.meals_per_day) / 60.0
        cost_pax = m_tot_pax * p.launch_cost_per_kg

        rows = [
            ("Number of Launches / Resupply Windows", np.nan, np.nan, 1, n_launches, "launches"),
            ("Equivalent Crew-Days (incl. Reserve)", 1.0, p.n_crew, mult_resupply, mult_total, "crew-days"),
            ("Effective Energy Requirement (incl. 2h Training)", eff_kcal_pax, eff_kcal_pax * p.n_crew, eff_kcal_pax * mult_resupply, eff_kcal_pax * mult_total, "kcal"),
            ("Weighted Average Dry Energy Density", avg_rho_e, avg_rho_e, avg_rho_e, avg_rho_e, "kcal/g"),
            ("Net Dry Food Mass (Edible Upmass)", m_net_pax, m_net_pax * p.n_crew, m_net_pax * mult_resupply, m_net_pax * mult_total, "kg"),
            ("Non-Edible Packaging Mass (Solid Waste)", m_pack_pax, m_pack_pax * p.n_crew, m_pack_pax * mult_resupply, m_pack_pax * mult_total, "kg"),
            ("TOTAL PACKAGED LUNAR FOOD UPMASS", m_tot_pax, m_tot_pax * p.n_crew, m_tot_pax * mult_resupply, m_tot_pax * mult_total, "kg"),
            ("Gross Stowage Volume (Rack/CTB)", vol_l_pax, vol_l_pax * p.n_crew, vol_l_pax * mult_resupply, vol_l_pax * mult_total, "Liters"),
            ("Gross Stowage Volume (m³)", vol_m3_pax, vol_m3_pax * p.n_crew, vol_m3_pax * mult_resupply, vol_m3_pax * mult_total, "m³"),
            ("Cargo Transfer Bags (1.0 CTB = 53 L)", ctb_pax, ctb_pax * p.n_crew, math.ceil(ctb_pax * mult_resupply), math.ceil(ctb_pax * mult_total), "CTB"),
            ("Meal Rehydration Water (from PWD)", w_rehyd_pax, w_rehyd_pax * p.n_crew, w_rehyd_pax * mult_resupply, w_rehyd_pax * mult_total, "Liters"),
            ("Total Potable Water (Rehydration + Drinking)", w_tot_pax, w_tot_pax * p.n_crew, w_tot_pax * mult_resupply, w_tot_pax * mult_total, "Liters"),
            ("Net Unrecovered Water Loss (1 - eta_WRS)", w_loss_pax, w_loss_pax * p.n_crew, w_loss_pax * mult_resupply, w_loss_pax * mult_total, "Liters"),
            ("Metabolic Water Generated (Oxidation)", w_metab_pax, w_metab_pax * p.n_crew, w_metab_pax * p.n_crew * resupply_days, w_metab_pax * p.n_crew * p.duration_days, "Liters"),
            ("Net System Water Balance (Metab. - Loss)", w_bal_pax, w_bal_pax * p.n_crew, (w_metab_pax * p.n_crew * resupply_days) - (w_loss_pax * mult_resupply), (w_metab_pax * p.n_crew * p.duration_days) - (w_loss_pax * mult_total), "Liters"),
            ("Fresh In-Situ Biomass Harvest (Lunar Greenhouse)", veg_pax, veg_pax * p.n_crew, veg_pax * p.n_crew * resupply_days, veg_pax * p.n_crew * p.duration_days, "kg"),
            ("Crew Time Spent in Galley", t_galley_pax, t_galley_pax * p.n_crew, t_galley_pax * p.n_crew * resupply_days, t_galley_pax * p.n_crew * p.duration_days, "crew-hours"),
            ("Crew Time Saved vs Standard Baseline", t_saved_pax, t_saved_pax * p.n_crew, t_saved_pax * p.n_crew * resupply_days, t_saved_pax * p.n_crew * p.duration_days, "crew-hours"),
            ("Estimated Lunar Cargo Launch Cost", cost_pax, cost_pax * p.n_crew, cost_pax * mult_resupply, cost_pax * mult_total, "USD ($)"),
        ]

        df = pd.DataFrame(
            rows,
            columns=[
                "Metric",
                "Per_Pax_Day",
                "Crew_Day",
                "Per_Resupply",
                "Total_Mission_Incl_Reserve",
                "Unit",
            ],
        )
        return df

    def compute_nutrition_and_eclss(self) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
        """Computes macronutrient balance, Smart Meals micronutrients, and ECLSS gas loads."""
        p = self.p
        eff_kcal = p.eff_kcal_pax_day
        mult_tot = p.n_crew * p.duration_days * (1.0 + p.contingency_margin)

        macros = [
            ("Complex Carbohydrates", p.pct_cho, eff_kcal * p.pct_cho, (eff_kcal * p.pct_cho) / 4.0),
            ("Plant Proteins (PDCAAS = 1.0)", p.pct_pro, eff_kcal * p.pct_pro, (eff_kcal * p.pct_pro) / 4.0),
            ("Unsaturated Lipids (High Density)", p.pct_fat, eff_kcal * p.pct_fat, (eff_kcal * p.pct_fat) / 9.0),
        ]
        df_macros = pd.DataFrame(macros, columns=["Macronutrient", "Share", "Kcal_Pax_Day", "Grams_Pax_Day"])
        df_macros["Kg_Crew_Day"] = (df_macros["Grams_Pax_Day"] * p.n_crew) / 1000.0
        df_macros["Kg_Total_Mission"] = (df_macros["Grams_Pax_Day"] * mult_tot) / 1000.0

        pro_g_per_kg = df_macros.loc[1, "Grams_Pax_Day"] / p.body_mass_kg

        micros = [
            ("Calcium (Ca)", 1150.0, "mg", "1000-1200 mg", "Counteracts 1/6g lunar bone demineralization"),
            ("Vitamin D3 (Lichen-derived)", 1000.0, "IU", "800-1000 IU", "Compensates for shielded lunar habitat lighting"),
            ("Controlled Sodium (Na)", 1850.0, "mg", "< 2300 mg", "Mitigates fluid shift and bone resorption"),
            ("Non-Heme Iron (Fe)", 8.5, "mg", "<= 8-10 mg", "Balanced for 3F/3M without oxidative overload"),
            ("Potassium (K)", 3800.0, "mg", ">= 3500 mg", "Electrolyte recovery after 2h/day physical training"),
            ("Algal Omega-3 (DHA + EPA)", 1100.0, "mg", "800-1200 mg", "Neuroprotection and muscle recovery"),
            ("Polyphenols & Sulforaphane", 700.0, "mg", ">= 500 mg", "Antioxidant defense against lunar surface GCR/SPE"),
            ("Prebiotic Fiber (Inulin)", 34.0, "g", "28-35 g", "Gut microbiome stability"),
        ]
        df_micros = pd.DataFrame(micros, columns=["Nutrient", "Dose_Pax_Day", "Unit", "Lunar_Target", "Physiological_Function"])
        df_micros["Crew_Day"] = df_micros["Dose_Pax_Day"] * p.n_crew
        df_micros["Total_Mission_Incl_Reserve"] = df_micros["Dose_Pax_Day"] * mult_tot

        # ECLSS Atmospheric Gas Coupling (OGS / CDRA)
        rq = p.pct_cho * 1.00 + p.pct_pro * 0.81 + p.pct_fat * 0.70
        o2_kg_day = ((eff_kcal * p.n_crew) / 4.82) * 1.429 / 1000.0
        co2_kg_day = o2_kg_day * rq * (44.0 / 32.0)

        eclss_metrics = {
            "Crew_Composition": f"{p.n_women} Women + {p.n_men} Men (Uniform Metabolic Profile)",
            "Daily_Energy_Per_Astronaut_kcal": round(eff_kcal, 1),
            "Specific_Protein_g_per_kg_body_mass": round(pro_g_per_kg, 2),
            "Protein_Status": "OPTIMAL (>= 1.50 g/kg for 2h/day training)" if pro_g_per_kg >= 1.50 else "ADEQUATE",
            "Respiratory_Quotient_RQ": round(rq, 3),
            "Crew_O2_Consumption_kg_day": round(o2_kg_day, 2),
            "Crew_CO2_Production_kg_day": round(co2_kg_day, 2),
        }
        return df_macros, df_micros, eclss_metrics

    def compare_architectures(self) -> pd.DataFrame:
        """Benchmarks 4 food-system architectures under the active 30-day lunar scenario."""
        p = self.p
        tot_kcal = p.eff_kcal_pax_day * p.n_crew * p.duration_days * (1.0 + p.contingency_margin)
        sys_df = self.compute_system_outputs().set_index("Metric")

        scenarios = [
            ("Legacy Space Baseline (Mixed + Standard Pack)", 3.80, 0.20, 480.0, 0.82, 15.0),
            ("Standard Vegetarian Diet (Unoptimized)", 4.05, 0.16, 500.0, 0.84, 10.0),
            (
                "OPTIMIZED LUNAR PROJECT (Freeze-Dried + Noé Waste)",
                sys_df.loc["Weighted Average Dry Energy Density", "Per_Pax_Day"],
                p.pct_packaging_waste,
                p.bulk_density_kg_m3,
                p.ctb_packing_efficiency,
                p.t_prep_min_per_meal,
            ),
            ("Ultra-Light Architecture (95% Dry + 3% Pack)", 5.10, 0.03, 540.0, 0.88, 3.5),
        ]

        records = []
        for name, rho_e, f_pack, rho_bulk, eta_ctb, t_prep in scenarios:
            m_net = (tot_kcal / rho_e) / 1000.0
            m_pack = m_net * f_pack
            m_tot = m_net + m_pack
            vol_l = (m_tot / rho_bulk) * 1000.0 / eta_ctb
            n_ctb = math.ceil(vol_l / p.ctb_volume_liters)
            t_galley = (t_prep * p.meals_per_day / 60.0) * p.n_crew * p.duration_days
            cost = m_tot * p.launch_cost_per_kg
            records.append(
                {
                    "Architecture": name,
                    "Energy_Density_kcal_g": round(rho_e, 2),
                    "Packaging_Tare_pct": round(f_pack * 100, 1),
                    "Total_Upmass_kg": round(m_tot, 1),
                    "Packaging_Waste_kg": round(m_pack, 1),
                    "Stowage_CTB": n_ctb,
                    "Total_Galley_Hours": round(t_galley, 1),
                    "Launch_Cost_USD": round(cost, 0),
                }
            )
        return pd.DataFrame(records)

    def parametric_duration_sweep(self, durations: List[int] = None) -> pd.DataFrame:
        """Runs a parametric sweep across mission durations (15 to 180 days) without resupply."""
        if durations is None:
            durations = [15, 30, 45, 60, 90, 120, 180]
        p = self.p
        sys_df = self.compute_system_outputs().set_index("Metric")
        m_tot_cd = sys_df.loc["TOTAL PACKAGED LUNAR FOOD UPMASS", "Crew_Day"]
        m_pack_cd = sys_df.loc["Non-Edible Packaging Mass (Solid Waste)", "Crew_Day"]
        vol_l_cd = sys_df.loc["Gross Stowage Volume (Rack/CTB)", "Crew_Day"]
        w_rehyd_cd = sys_df.loc["Meal Rehydration Water (from PWD)", "Crew_Day"]

        rows = []
        for d in durations:
            mult = d * (1.0 + p.contingency_margin)
            m_tot = m_tot_cd * mult
            vol_l = vol_l_cd * mult
            rows.append(
                {
                    "Duration_Days": d,
                    "Crew_Days_Incl_Reserve": round(p.n_crew * mult, 1),
                    "Total_Upmass_kg": round(m_tot, 1),
                    "Packaging_Waste_kg": round(m_pack_cd * mult, 1),
                    "Stowage_Volume_Liters": round(vol_l, 1),
                    "Number_of_CTB": math.ceil(vol_l / p.ctb_volume_liters),
                    "WRS_Rehydration_Water_L": round(w_rehyd_cd * mult, 1),
                    "Launch_Cost_USD": round(m_tot * p.launch_cost_per_kg, 0),
                }
            )
        return pd.DataFrame(rows)

    def get_10day_cyclic_menu(self) -> pd.DataFrame:
        """
        Complete operational database of all 40 rations in the 10-day cyclic menu (x3 = 30 days),
        dynamically scaled to match the active daily caloric requirement (e.g., 3,050 kcal/day).
        """
        base_menu_kcal = 2750.0
        scale = self.p.eff_kcal_pax_day / base_menu_kcal

        # Structured recipes: (Day, Meal, Title, Ingredients_Dict_Base_g, Base_Kcal, Base_Pro, Base_Carb, Base_Fat, Base_Water_mL, Prep_Min, Criterion)
        raw_rations = [
            # Day 1
            (1, "Breakfast", "Oat porridge, chia seeds, pea protein, wild blueberries, and walnuts",
             {"Rolled oats (freeze-dried)": 65, "Pea protein isolate": 22, "Chia seeds": 15, "Wild blueberries (freeze-dried)": 15, "Walnuts": 15},
             650, 30, 82, 22, 260, 4.0, "Smart Meals (Antioxidants + Omega-3)"),
            (1, "Lunch", "Spiced red lentil & chickpea dhal with turmeric, basmati rice + in-situ microgreens",
             {"Red lentils (freeze-dried)": 55, "Chickpeas (freeze-dried)": 40, "Basmati rice (freeze-dried)": 65, "Coconut milk powder": 12, "Turmeric & garam masala blend": 6},
             850, 38, 115, 25, 360, 5.0, "Sustainability (In-situ Lunar Greenhouse)"),
            (1, "Snack", "Compact date, almond & spirulina bar + crunchy freeze-dried edamame",
             {"Medjool dates (dehydrated)": 35, "Almonds": 22, "Edamame (crunchy freeze-dried)": 22, "Spirulina powder": 3},
             400, 18, 44, 17, 0, 0.0, "Noé Waste (Edible alginate film)"),
            (1, "Dinner", "Creamy shiitake mushroom, green pea & nutritional yeast risotto + black bean tortilla",
             {"Carnaroli rice (freeze-dried)": 75, "Green peas (freeze-dried)": 35, "Black beans (freeze-dried)": 35, "Shiitake mushrooms (freeze-dried)": 15, "Nutritional yeast": 12, "Extra virgin olive oil (encapsulated)": 8},
             850, 38, 117, 25, 350, 5.0, "Creativity (Umami anti-congestion)"),

            # Day 2
            (2, "Breakfast", "Puffed quinoa pudding, raw cacao, hazelnuts, soy milk, and banana",
             {"Puffed quinoa": 60, "Soy milk powder": 28, "Banana (freeze-dried)": 20, "Hazelnuts": 18, "Raw cacao powder": 8},
             650, 28, 84, 22, 250, 4.0, "Calorie/Veg (Complete amino acid profile)"),
            (2, "Lunch", "Plant-based chili with black beans, corn, smoked tempeh, cumin, and quinoa",
             {"Black beans (freeze-dried)": 55, "Quinoa (freeze-dried)": 55, "Smoked tempeh (freeze-dried)": 40, "Sweet corn (freeze-dried)": 20, "Tomato powder & cumin": 12},
             850, 41, 110, 26, 370, 5.0, "Creativity (Bold spices + high cohesion)"),
            (2, "Snack", "Crunchy rosemary roasted chickpea bites + pecan & blueberry trail mix",
             {"Chickpeas (roasted crunchy)": 42, "Pecans": 20, "Wild blueberries (freeze-dried)": 15, "Rosemary & sea salt": 3},
             400, 16, 42, 19, 0, 0.0, "Time of Prep (0 min, crumb-free)"),
            (2, "Dinner", "Velvety pumpkin, ginger & silken tofu soup with whole-grain croutons and pumpkin seeds",
             {"Pumpkin (freeze-dried)": 60, "Silken tofu (freeze-dried)": 45, "Whole-grain croutons": 40, "Pumpkin seeds": 22, "Ginger & garlic powder": 9},
             850, 37, 114, 27, 360, 4.5, "Smart Meals (Prebiotics + Beta-carotene)"),

            # Day 3
            (3, "Breakfast", "Buckwheat cream, hemp protein, freeze-dried raspberries, and almonds",
             {"Buckwheat groats (freeze-dried)": 65, "Hemp protein powder": 25, "Almonds": 22, "Raspberries (freeze-dried)": 18},
             650, 31, 80, 23, 250, 4.0, "Calorie/Veg (High energy density)"),
            (3, "Lunch", "Thai green curry with tofu, green beans, coconut milk, and jasmine rice",
             {"Jasmine rice (freeze-dried)": 75, "Firm tofu (freeze-dried)": 45, "Green beans (freeze-dried)": 25, "Coconut milk powder": 25, "Lemongrass & green curry paste": 10},
             850, 36, 112, 28, 360, 5.0, "Creativity (Intense lemongrass aromatics)"),
            (3, "Snack", "Energy square with figs, pistachios, matcha green tea, and rice protein",
             {"Dried figs": 38, "Pistachios": 24, "Rice protein isolate": 18, "Matcha green tea powder": 4},
             400, 17, 48, 16, 0, 0.0, "Smart Meals (Matcha polyphenols)"),
            (3, "Dinner", "Soft whole-grain polenta with beluga lentil, porcini mushroom & truffle ragù",
             {"Whole-grain cornmeal (instant)": 75, "Beluga lentils (freeze-dried)": 60, "Porcini mushrooms (freeze-dried)": 20, "Extra virgin olive oil (encapsulated)": 15, "Truffle & herb seasoning": 8},
             850, 39, 116, 25, 370, 5.0, "Noé Waste (Water-soluble pouch)"),

            # Day 4
            (4, "Breakfast", "Crunchy oat muesli, flaxseeds, dried apricots, and soy yogurt",
             {"Rolled oats (freeze-dried)": 62, "Soy yogurt powder": 30, "Dried apricots": 25, "Flaxseeds (ground)": 18},
             650, 29, 85, 21, 240, 3.5, "Time of Prep (Cold/hot rehydration)"),
            (4, "Lunch", "Mediterranean whole-wheat couscous with chickpeas, sun-dried tomatoes, olives, and mint",
             {"Whole-wheat couscous": 75, "Chickpeas (freeze-dried)": 55, "Sun-dried tomatoes": 22, "Black olives (freeze-dried)": 18, "Mint & extra virgin olive oil": 9},
             850, 35, 118, 26, 340, 4.5, "Sustainability (Low water footprint)"),
            (4, "Snack", "Crispy nori seaweed, sesame & cashew crisps + stuffed dates",
             {"Cashews": 32, "Medjool dates (dehydrated)": 28, "Sesame seeds": 12, "Nori seaweed sheets": 7},
             400, 15, 43, 19, 0, 0.0, "Smart Meals (Marine iodine & minerals)"),
            (4, "Dinner", "Japanese miso soup with soba noodles, edamame, wakame, and shiitake",
             {"Soba buckwheat noodles": 75, "Edamame (freeze-dried)": 55, "White miso powder": 22, "Shiitake mushrooms (freeze-dried)": 18, "Wakame seaweed": 11},
             850, 42, 114, 24, 390, 4.5, "Creativity (Double umami miso + seaweed)"),

            # Day 5
            (5, "Breakfast", "Amaranth porridge, peanut butter, dark cacao, and freeze-dried strawberries",
             {"Amaranth (puffed/instant)": 65, "Peanut butter powder": 32, "Strawberries (freeze-dried)": 22, "Raw cacao powder": 12},
             650, 31, 79, 23, 260, 4.0, "Calorie/Veg (Complete protein profile)"),
            (5, "Lunch", "Creamy fava bean & tahini hummus with pearled spelt and Veggie radishes",
             {"Pearled spelt (freeze-dried)": 75, "Fava beans (freeze-dried)": 60, "Tahini (sesame paste powder)": 28, "Lemon & cumin seasoning": 14},
             850, 37, 112, 28, 340, 4.5, "Sustainability (Lunar harvest integration)"),
            (5, "Snack", "Oat, sunflower seed, turmeric, black pepper & 85% dark chocolate bar",
             {"Rolled oats (freeze-dried)": 30, "Sunflower seeds": 25, "85% Dark chocolate": 22, "Turmeric & black pepper": 4},
             400, 16, 44, 18, 0, 0.0, "Smart Meals (Curcumin + piperine)"),
            (5, "Dinner", "Moroccan harissa stew with chickpeas, apricots, almonds, and bulgur",
             {"Bulgur wheat (instant)": 75, "Chickpeas (freeze-dried)": 55, "Dried apricots": 22, "Almonds": 18, "Harissa spice blend": 10},
             850, 36, 119, 25, 360, 5.0, "Creativity (Sweet-spiced contrast)"),

            # Day 6
            (6, "Breakfast", "Whole-grain rice cream, soy protein, cinnamon, apples, and pecans",
             {"Whole-grain rice flour": 62, "Soy protein isolate": 25, "Apple (freeze-dried)": 24, "Pecans": 18, "Ceylon cinnamon": 4},
             650, 30, 83, 22, 250, 4.0, "Noé Waste (Zero organic scraps)"),
            (6, "Lunch", "Whole red-lentil pasta with basil pesto, pine nuts, and nutritional yeast",
             {"Red lentil pasta (instant)": 95, "Pine nuts": 28, "Nutritional yeast": 22, "Basil & extra virgin olive oil": 31},
             850, 43, 108, 27, 350, 5.0, "Calorie/Veg (43 g plant protein)"),
            (6, "Snack", "Protein bites with coconut, chlorella, cashews, and lemon",
             {"Cashews": 35, "Desiccated coconut": 22, "Pea protein isolate": 18, "Chlorella & lemon powder": 5},
             400, 18, 41, 18, 0, 0.0, "Smart Meals (Chelating chlorella)"),
            (6, "Dinner", "Plant-based Pad Thai with rice noodles, tofu, peanuts, lime, and tamarind",
             {"Rice noodles (instant)": 78, "Firm tofu (freeze-dried)": 50, "Peanuts (roasted)": 32, "Tamarind & lime powder": 22},
             850, 38, 116, 26, 360, 5.0, "Creativity (Lime acidity counters taste dulling)"),

            # Day 7
            (7, "Breakfast", "Decaf coffee overnight oats with cacao, chia seeds, and hazelnuts",
             {"Rolled oats (freeze-dried)": 65, "Pea protein isolate": 20, "Hazelnuts": 20, "Chia seeds": 15, "Decaf espresso & cacao": 12},
             650, 29, 82, 23, 240, 3.5, "Time of Prep (Ready in 3.5 min)"),
            (7, "Lunch", "Ayurvedic mung dal & basmati kitchari with ginger, cumin, and spinach",
             {"Basmati rice (freeze-dried)": 72, "Mung beans (split freeze-dried)": 62, "Spinach (freeze-dried)": 22, "Extra virgin olive oil (encapsulated)": 14, "Ginger & cumin": 10},
             850, 38, 117, 25, 370, 4.5, "Smart Meals (High digestibility)"),
            (7, "Snack", "Crunchy roasted lupin beans, smoked almonds, and goji berries",
             {"Lupin beans (roasted crunchy)": 38, "Almonds": 24, "Goji berries (dried)": 20},
             400, 21, 40, 17, 0, 0.0, "Calorie/Veg (High-protein snack)"),
            (7, "Dinner", "Split-pea & mint cream with pearled barley, EVOO, and microgreens",
             {"Pearled barley (freeze-dried)": 72, "Yellow split peas (freeze-dried)": 68, "Extra virgin olive oil (encapsulated)": 22, "Mint & vegetable broth": 16},
             850, 39, 115, 26, 360, 4.5, "Sustainability (Fresh greenhouse harvest)"),

            # Day 8
            (8, "Breakfast", "Millet pudding, freeze-dried mango purée, coconut, and pea protein",
             {"Millet flakes (instant)": 64, "Pea protein isolate": 24, "Mango (freeze-dried)": 26, "Desiccated coconut": 20},
             650, 28, 86, 21, 250, 4.0, "Creativity (Refreshing tropical note)"),
            (8, "Lunch", "Mexican burrito bowl: red rice, pinto beans, freeze-dried avocado, and jalapeño",
             {"Red cargo rice (freeze-dried)": 72, "Pinto beans (freeze-dried)": 60, "Avocado (freeze-dried)": 30, "Jalapeño & lime seasoning": 17},
             850, 36, 114, 28, 350, 5.0, "Creativity (Stimulating capsaicin)"),
            (8, "Snack", "Black sesame, maple syrup, pumpkin seed & rice protein bar",
             {"Pumpkin seeds": 28, "Rice protein isolate": 20, "Black sesame seeds": 18, "Maple syrup powder": 15},
             400, 16, 45, 17, 0, 0.0, "Noé Waste (Edible pullulan film)"),
            (8, "Dinner", "Textured soy goulash with smoked paprika, potatoes, and cumin",
             {"Potatoes (freeze-dried diced)": 85, "Textured soy protein (TVP)": 62, "Extra virgin olive oil (encapsulated)": 18, "Smoked paprika & caraway": 15},
             850, 42, 112, 25, 370, 5.0, "Calorie/Veg (Hearty firm texture)"),

            # Day 9
            (9, "Breakfast", "Oat & teff cream with blackberries, hemp seeds, and almond butter",
             {"Rolled oats (freeze-dried)": 45, "Teff flakes": 25, "Almond butter powder": 25, "Hemp seeds": 18, "Blackberries (freeze-dried)": 18},
             650, 31, 80, 23, 250, 4.0, "Smart Meals (Controlled non-heme iron)"),
            (9, "Lunch", "Creamy saffron risotto with chickpeas, freeze-dried zucchini, and cashews",
             {"Carnaroli rice (freeze-dried)": 75, "Chickpeas (freeze-dried)": 52, "Cashews": 25, "Zucchini (freeze-dried)": 18, "Saffron & vegetable broth": 8},
             850, 36, 118, 26, 360, 5.0, "Creativity (Italian gastronomy on the Moon)"),
            (9, "Snack", "Crunchy chili roasted fava bean bites + dates and walnuts",
             {"Fava beans (roasted crunchy)": 38, "Medjool dates (dehydrated)": 24, "Walnuts": 17, "Chili & sea salt": 3},
             400, 17, 45, 17, 0, 0.0, "Time of Prep (Zero preparation)"),
            (9, "Dinner", "Ginger-teriyaki glazed tofu with tricolor quinoa, broccoli, and sesame",
             {"Tricolor quinoa (freeze-dried)": 72, "Firm tofu (freeze-dried)": 55, "Broccoli florets (freeze-dried)": 28, "Sesame seeds & ginger-tamari": 25},
             850, 41, 113, 25, 350, 5.0, "Smart Meals (Sulforaphane from broccoli)"),

            # Day 10
            (10, "Breakfast", "Multigrain porridge, freeze-dried pear, cardamom, walnuts, and soy protein",
             {"Multigrain flakes (oat/barley/rye)": 65, "Soy protein isolate": 24, "Pear (freeze-dried)": 22, "Walnuts": 18, "Green cardamom": 4},
             650, 30, 84, 21, 250, 4.0, "Creativity (Warm aromatic spices)"),
            (10, "Lunch", "Compact Tuscan ribollita stew with cannellini beans, lacinato kale, and spelt",
             {"Cannellini beans (freeze-dried)": 68, "Pearled spelt (freeze-dried)": 65, "Lacinato kale (freeze-dried)": 24, "Extra virgin olive oil (encapsulated)": 16, "Tomato & rosemary": 8},
             850, 39, 116, 25, 380, 4.5, "Sustainability (High-yield crops)"),
            (10, "Snack", "Raw cacao, Piedmont hazelnut, spirulina & cranberry square",
             {"Hazelnuts": 30, "Cranberries (freeze-dried)": 24, "Pea protein isolate": 16, "Raw cacao & spirulina": 10},
             400, 17, 42, 18, 0, 0.0, "Smart Meals (Antioxidants + Omega-3)"),
            (10, "Dinner", "Plant-based tikka masala with tempeh, peas, tomato, garam masala, and basmati",
             {"Basmati rice (freeze-dried)": 72, "Tempeh (freeze-dried)": 52, "Green peas (freeze-dried)": 26, "Coconut milk & tomato powder": 21, "Garam masala": 8},
             850, 41, 113, 26, 360, 5.0, "Creativity (Rich spiced flavor profile)"),
        ]

        records = []
        self._raw_rations_scaled = []
        for day, meal, desc, ing_dict, kcal, pro, carb, fat, water, prep, crit in raw_rations:
            scaled_ing = {k: v * scale for k, v in ing_dict.items()}
            dry_mass_g = sum(scaled_ing.values())
            self._raw_rations_scaled.append((day, meal, desc, scaled_ing))
            records.append(
                {
                    "Day": day,
                    "Meal": meal,
                    "Description": desc,
                    "Dry_Mass_g": round(dry_mass_g, 1),
                    "Energy_kcal": round(kcal * scale, 1),
                    "Protein_g": round(pro * scale, 1),
                    "Carbs_g": round(carb * scale, 1),
                    "Fat_g": round(fat * scale, 1),
                    "PWD_Water_mL": round(water * scale, 0),
                    "Prep_Time_min": prep,
                    "Key_Criterion": crit,
                }
            )
        return pd.DataFrame(records)

    def generate_ingredient_bill_of_materials(self) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Aggregates all individual ingredients across the 30-day mission (3x 10-day cycle)
        for all 6 astronauts, computing net edible mass, contingency reserve (+10%),
        packaging mass (6%), and total mission launch mass.
        """
        if not hasattr(self, "_raw_rations_scaled"):
            self.get_10day_cyclic_menu()

        p = self.p
        cycles = p.duration_days / p.menu_cycle_days  # 3.0 cycles for 30 days
        totals_g_per_pax_cycle: Dict[str, float] = {}

        for _, _, _, scaled_ing in self._raw_rations_scaled:
            for ing_name, grams in scaled_ing.items():
                totals_g_per_pax_cycle[ing_name] = totals_g_per_pax_cycle.get(ing_name, 0.0) + grams

        bom_rows = []
        for ing_name, g_cycle_pax in totals_g_per_pax_cycle.items():
            net_30d_crew_kg = (g_cycle_pax * cycles * p.n_crew) / 1000.0
            net_with_reserve_kg = net_30d_crew_kg * (1.0 + p.contingency_margin)
            pack_mass_kg = net_with_reserve_kg * p.pct_packaging_waste
            total_packaged_kg = net_with_reserve_kg + pack_mass_kg
            bom_rows.append(
                {
                    "Ingredient": ing_name,
                    "Net_30d_Crew_kg": round(net_30d_crew_kg, 2),
                    "Net_Incl_10pct_Reserve_kg": round(net_with_reserve_kg, 2),
                    "Packaging_6pct_kg": round(pack_mass_kg, 2),
                    "Total_Packaged_Mass_kg": round(total_packaged_kg, 2),
                }
            )

        df_bom = pd.DataFrame(bom_rows).sort_values(
            by="Total_Packaged_Mass_kg", ascending=False
        ).reset_index(drop=True)

        # Add percentage share column
        grand_total_kg = df_bom["Total_Packaged_Mass_kg"].sum()
        df_bom["Share_pct"] = ((df_bom["Total_Packaged_Mass_kg"] / grand_total_kg) * 100.0).round(2)

        summary_totals = {
            "Total_Unique_Ingredients": len(df_bom),
            "Total_Net_Edible_Food_30d_kg": round(df_bom["Net_30d_Crew_kg"].sum(), 2),
            "Total_Net_Food_Incl_Reserve_kg": round(df_bom["Net_Incl_10pct_Reserve_kg"].sum(), 2),
            "Total_Packaging_Waste_kg": round(df_bom["Packaging_6pct_kg"].sum(), 2),
            "GRAND_TOTAL_FOOD_UPMASS_KG": round(grand_total_kg, 2),
        }
        return df_bom, summary_totals

    def plot_dashboard(self, save_path: str = "lunar_diet_simulation_dashboard.png") -> None:
        """Generates a 4-panel engineering trade-off and sensitivity dashboard."""
        df_arch = self.compare_architectures()
        df_dur = self.parametric_duration_sweep()
        sys_df = self.compute_system_outputs().set_index("Metric")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(
            f"Lunar Base Food System Simulation — {self.p.n_crew} Astronauts (3F/3M), {self.p.duration_days} Days, {int(self.p.eff_kcal_pax_day)} kcal/day",
            fontsize=13.5,
            fontweight="bold",
            color="#1B365D",
        )

        # Panel 1: Architecture Upmass vs Packaging Waste
        ax1 = axes[0, 0]
        labels_short = ["Legacy Baseline", "Std Vegetarian", "Optimized Lunar", "Ultra-Light"]
        x = np.arange(len(labels_short))
        w = 0.36
        ax1.bar(x - w / 2, df_arch["Total_Upmass_kg"], width=w, label="Total Launch Upmass (kg)", color="#2B6CB0")
        ax1.bar(x + w / 2, df_arch["Packaging_Waste_kg"], width=w, label="Packaging Solid Waste (kg)", color="#DD6B20")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels_short, fontsize=9)
        ax1.set_ylabel("Mass (kg)")
        ax1.set_title("1. Architecture Trade-Off: Total Upmass vs Solid Waste", fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.5)
        ax1.legend()
        for i, v in enumerate(df_arch["Total_Upmass_kg"]):
            ax1.text(i - w / 2, v + 3, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")

        # Panel 2: Mission Duration Parametric Scaling
        ax2 = axes[0, 1]
        ax2_twin = ax2.twinx()
        l1 = ax2.plot(df_dur["Duration_Days"], df_dur["Total_Upmass_kg"], "o-", color="#1B365D", linewidth=2.2, label="Total Upmass (kg)")
        l2 = ax2_twin.plot(df_dur["Duration_Days"], df_dur["Number_of_CTB"], "s--", color="#2F855A", linewidth=2.0, label="Cargo Transfer Bags (CTB)")
        ax2.axvline(self.p.duration_days, color="#E53E3E", linestyle=":", linewidth=1.5, label=f"Lunar Mission ({self.p.duration_days} d)")
        ax2.set_xlabel("Mission Duration Without Resupply (days)")
        ax2.set_ylabel("Total Packaged Upmass (kg)", color="#1B365D")
        ax2_twin.set_ylabel("Number of CTBs (53 L)", color="#2F855A")
        ax2.set_title("2. Parametric Scalability (15 - 180 Days)", fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.5)
        lines = l1 + l2
        ax2.legend(lines, [l.get_label() for l in lines], loc="upper left")

        # Panel 3: Water Balance & WRS Recovery
        ax3 = axes[1, 0]
        w_cats = ["Total Potable\nWater", "Metabolic Water\nGenerated", "Net WRS Loss\n(2% Unrecovered)", "Net System\nWater Balance"]
        w_vals = [
            sys_df.loc["Total Potable Water (Rehydration + Drinking)", "Total_Mission_Incl_Reserve"],
            sys_df.loc["Metabolic Water Generated (Oxidation)", "Total_Mission_Incl_Reserve"],
            sys_df.loc["Net Unrecovered Water Loss (1 - eta_WRS)", "Total_Mission_Incl_Reserve"],
            sys_df.loc["Net System Water Balance (Metab. - Loss)", "Total_Mission_Incl_Reserve"],
        ]
        colors_w = ["#3182CE", "#38A169", "#E53E3E", "#2B6CB0"]
        bars3 = ax3.bar(w_cats, w_vals, color=colors_w, width=0.5)
        ax3.axhline(0, color="black", linewidth=0.8)
        ax3.set_ylabel("Water Volume (Liters)")
        ax3.set_title("3. System Water Balance & WRS Coupling (30-Day Lunar Stay)", fontweight="bold")
        ax3.grid(axis="y", linestyle="--", alpha=0.5)
        for bar in bars3:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + (10 if h >= 0 else -22), f"{h:+.1f} L", ha="center", fontsize=8.5, fontweight="bold")

        # Panel 4: Multi-Parameter Sensitivity (Freeze-Dried % vs Packaging Waste %)
        ax4 = axes[1, 1]
        fd_grid = np.linspace(0.50, 0.95, 50)
        pack_levels = [0.03, 0.06, 0.12, 0.20]
        eff_kcal_tot = self.p.eff_kcal_pax_day * self.p.n_crew * self.p.duration_days * (1.0 + self.p.contingency_margin)
        for pk in pack_levels:
            rho_vec = fd_grid * self.p.rho_e_dry_kcal_g + (1.0 - fd_grid) * self.p.rho_e_comp_kcal_g
            upmass_vec = ((eff_kcal_tot / rho_vec) / 1000.0) * (1.0 + pk)
            style = "-" if math.isclose(pk, self.p.pct_packaging_waste) else "--"
            lw = 2.5 if math.isclose(pk, self.p.pct_packaging_waste) else 1.5
            ax4.plot(fd_grid * 100, upmass_vec, linestyle=style, linewidth=lw, label=f"Packaging Tare = {int(pk*100)}%")
        ax4.scatter([self.p.pct_freeze_dried * 100], [sys_df.loc["TOTAL PACKAGED LUNAR FOOD UPMASS", "Total_Mission_Incl_Reserve"]], color="#E53E3E", zorder=5, s=60, label="Lunar Design Point")
        ax4.set_xlabel("Freeze-Dried Food Share (%)")
        ax4.set_ylabel("Total Mission Upmass (kg)")
        ax4.set_title("4. Upmass Sensitivity: Freeze-Drying vs Noé Waste", fontweight="bold")
        ax4.grid(True, linestyle="--", alpha=0.5)
        ax4.legend(fontsize=8.5)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(save_path, dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    # Initialize 30-day Lunar mission (6 astronauts: 3F + 3M, uniform metabolism + 2h/day training)
    params = MissionParams(
        n_crew=6,
        n_women=3,
        n_men=3,
        duration_days=30,
        resupply_interval_days=30,
        contingency_margin=0.10,
        kcal_resting_nominal=2650.0,
        training_hours_per_day=2.0,
        training_kcal_per_hour=200.0,  # -> 3,050 kcal/pax/day total
    )
    sim = LunarDietSimulator(params)

    print("=== 1. LUNAR SYSTEM-LEVEL SIMULATION OUTPUTS ===")
    print(sim.compute_system_outputs().to_string(index=False))

    df_mac, df_mic, eclss = sim.compute_nutrition_and_eclss()
    print("\n=== 2. MACRONUTRIENT BALANCE ===")
    print(df_mac.to_string(index=False))

    print("\n=== 3. ECLSS & METABOLIC SUMMARY ===")
    for k, v in eclss.items():
        print(f"  - {k}: {v}")

    print("\n=== 4. LOGISTICAL ARCHITECTURE BENCHMARK ===")
    print(sim.compare_architectures().to_string(index=False))

    df_menu = sim.get_10day_cyclic_menu()
    print("\n=== 5. 10-DAY CYCLIC MENU DAILY AVERAGE (SCALED TO 3,050 KCAL/DAY) ===")
    daily_avg = df_menu[["Dry_Mass_g", "Energy_kcal", "Protein_g", "Carbs_g", "Fat_g", "PWD_Water_mL", "Prep_Time_min"]].sum() / 10.0
    print(daily_avg.round(1).to_string())

    df_bom, bom_summary = sim.generate_ingredient_bill_of_materials()
    print("\n=== 6. COMPLETE 30-DAY INGREDIENT BILL OF MATERIALS (ALL 6 ASTRONAUTS) ===")
    print(df_bom.to_string(index=False))

    print("\n=== 7. TOTAL FOOD MASS SUMMARY (30 DAYS, 6 ASTRONAUTS) ===")
    for k, v in bom_summary.items():
        print(f"  - {k}: {v}")

    # Export reproducible outputs into the repository's outputs/ directory.
    from pathlib import Path
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    df_bom.to_csv(output_dir / "lunar_30d_ingredients_bom.csv", index=False)
    df_menu.to_csv(output_dir / "lunar_10d_cyclic_menu.csv", index=False)

    # Generate engineering dashboard
    sim.plot_dashboard(str(output_dir / "lunar_diet_simulation_dashboard.png"))
    print("\\nFiles exported to outputs/: lunar_diet_simulation_dashboard.png, lunar_30d_ingredients_bom.csv, lunar_10d_cyclic_menu.csv")
