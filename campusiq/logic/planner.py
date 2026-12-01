"""Study planner (NumPy): spread your hours over units by difficulty."""
import numpy as np
import pandas as pd


def make_plan(units: pd.DataFrame, days: int, hours_per_day: float, revision_share: float = 0.15):
    """
    units: DataFrame with columns unit_no, unit_title, difficulty (1-5)
    Harder units get more hours. The last part of your time is kept for revision.
    """
    difficulty = units["difficulty"].to_numpy(dtype=float)
    total_hours = days * hours_per_day
    revision_hours = total_hours * revision_share
    study_hours = total_hours - revision_hours

    share = difficulty / difficulty.sum()        # e.g. [0.15, 0.2, 0.3, ...]
    hours = study_hours * share

    plan = units[["unit_no", "unit_title", "difficulty"]].copy()
    plan["hours"] = np.round(hours, 1)
    plan["days"] = np.round(hours / hours_per_day, 1)

    tips = []
    if total_hours < len(units) * 2:
        tips.append("Time is very short. Focus on the hardest units and previous question papers first.")
    if hours_per_day > 8:
        tips.append("More than 8 hours a day is hard to sustain. Add short breaks and sleep well.")
    if days >= 30:
        tips.append("You have plenty of time. Finish all units once, then revise twice.")
    return plan, round(revision_hours, 1), round(total_hours, 1), tips