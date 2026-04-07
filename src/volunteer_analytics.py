"""
Core analytics module for the CrowdDoing volunteer platform.

Provides the VolunteerAnalytics class, which computes engagement metrics,
cohort retention curves, skill supply/demand gaps, and impact scores from
volunteer activity data.

Usage:
    from src.volunteer_analytics import VolunteerAnalytics

    analytics = VolunteerAnalytics(volunteers_df, sessions_df, projects_df, skills_df)
    summary   = analytics.get_dashboard_summary()
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)


class VolunteerAnalytics:
    """
    Analytics engine for CrowdDoing volunteer engagement data.

    Args:
        volunteers: DataFrame with columns:
            volunteer_id (str/int), join_date (datetime-like), skills (str, comma-separated),
            city (str, optional).
        sessions: DataFrame with columns:
            volunteer_id, session_date (datetime-like), hours (float), project_id.
        projects: DataFrame with columns:
            project_id, required_skills (str, comma-separated), outcome_rating (float 0-5),
            status (str: 'completed'|'active'|'cancelled').
        skills: Optional long-format DataFrame with columns:
            volunteer_id, skill_name (str), skill_category (str).
            If None, skills are parsed from volunteers['skills'].
        reference_date: The date used as "today" for retention calculations.
            Defaults to the maximum session date in the data.
    """

    def __init__(
        self,
        volunteers: pd.DataFrame,
        sessions: pd.DataFrame,
        projects: pd.DataFrame,
        skills: Optional[pd.DataFrame] = None,
        reference_date: Optional[datetime] = None,
    ):
        self.volunteers = volunteers.copy()
        self.sessions = sessions.copy()
        self.projects = projects.copy()
        self.skills = skills.copy() if skills is not None else None

        # Coerce date columns
        self.volunteers["join_date"] = pd.to_datetime(self.volunteers["join_date"])
        self.sessions["session_date"] = pd.to_datetime(self.sessions["session_date"])

        if reference_date is None:
            self.reference_date = self.sessions["session_date"].max()
        else:
            self.reference_date = pd.Timestamp(reference_date)

        # Pre-compute merged view used by multiple methods
        self._sessions_with_meta = self.sessions.merge(
            self.volunteers[["volunteer_id", "join_date"]],
            on="volunteer_id",
            how="left",
        )

    # ------------------------------------------------------------------
    # 1. Volunteer Engagement Metrics
    # ------------------------------------------------------------------

    def compute_engagement_metrics(self) -> pd.DataFrame:
        """
        Compute per-volunteer engagement metrics.

        Returns a DataFrame indexed by volunteer_id with columns:
            - total_sessions: Number of volunteering sessions.
            - total_hours: Cumulative hours contributed.
            - distinct_projects: Number of unique projects worked on.
            - first_session_date: Date of first session.
            - last_session_date: Date of most recent session.
            - days_since_last_session: Days from last session to reference_date.
            - avg_hours_per_session: Average session length in hours.
            - is_active: True if active within last 30 days.
            - skill_diversity: Number of distinct skill categories.
            - retention_rate: Fraction of weeks active (out of weeks since joining).
        """
        # Session aggregations
        session_agg = (
            self.sessions.groupby("volunteer_id")
            .agg(
                total_sessions=("session_date", "count"),
                total_hours=("hours", "sum"),
                distinct_projects=("project_id", "nunique"),
                first_session_date=("session_date", "min"),
                last_session_date=("session_date", "max"),
            )
            .reset_index()
        )

        session_agg["avg_hours_per_session"] = (
            session_agg["total_hours"] / session_agg["total_sessions"]
        ).round(2)

        session_agg["days_since_last_session"] = (
            self.reference_date - session_agg["last_session_date"]
        ).dt.days

        session_agg["is_active"] = session_agg["days_since_last_session"] <= 30

        # Skill diversity: count distinct skill categories per volunteer
        if self.skills is not None:
            skill_div = (
                self.skills.groupby("volunteer_id")["skill_category"]
                .nunique()
                .rename("skill_diversity")
                .reset_index()
            )
        else:
            # Parse from volunteers['skills'] column if available
            skill_div = self._compute_skill_diversity_from_profile()

        session_agg = session_agg.merge(skill_div, on="volunteer_id", how="left")
        session_agg["skill_diversity"] = session_agg["skill_diversity"].fillna(0).astype(int)

        # Retention rate: (weeks with at least one session) / (weeks since join)
        retention = self._compute_weekly_retention_rate()
        session_agg = session_agg.merge(retention, on="volunteer_id", how="left")
        session_agg["retention_rate"] = session_agg["retention_rate"].fillna(0.0)

        return session_agg.set_index("volunteer_id")

    def _compute_skill_diversity_from_profile(self) -> pd.DataFrame:
        """Parse skill diversity from the volunteers['skills'] free-text column."""
        if "skills" not in self.volunteers.columns:
            return pd.DataFrame({"volunteer_id": [], "skill_diversity": []})

        def count_skills(skill_str):
            if pd.isna(skill_str):
                return 0
            return len(set(s.strip().lower() for s in str(skill_str).split(",") if s.strip()))

        result = self.volunteers[["volunteer_id"]].copy()
        result["skill_diversity"] = self.volunteers["skills"].apply(count_skills)
        return result

    def _compute_weekly_retention_rate(self) -> pd.DataFrame:
        """
        For each volunteer, compute the fraction of weeks (since joining)
        in which they had at least one session.
        """
        merged = self._sessions_with_meta.copy()
        merged["week"] = merged["session_date"].dt.to_period("W")
        merged["join_week"] = merged["join_date"].dt.to_period("W")

        active_weeks = merged.groupby("volunteer_id")["week"].nunique().rename("active_weeks")
        join_dates   = self.volunteers.set_index("volunteer_id")["join_date"]

        weeks_since_join = (
            (self.reference_date - join_dates).dt.days / 7
        ).clip(lower=1).rename("total_weeks")

        df = pd.concat([active_weeks, weeks_since_join], axis=1).reset_index()
        df["retention_rate"] = (df["active_weeks"] / df["total_weeks"]).clip(upper=1.0).round(4)
        return df[["volunteer_id", "retention_rate"]]

    # ------------------------------------------------------------------
    # 2. Cohort Retention Analysis
    # ------------------------------------------------------------------

    def cohort_retention_analysis(
        self, cohort_period: str = "W", weeks: List[int] = [4, 8, 12]
    ) -> pd.DataFrame:
        """
        Build a cohort retention table.

        Groups volunteers into cohorts by join period, then measures what
        fraction were active at each subsequent time horizon.

        Args:
            cohort_period: Pandas period alias for cohort grouping.
                'W' = weekly cohorts (default), 'M' = monthly cohorts.
            weeks: Time horizons (in weeks after joining) at which to measure retention.

        Returns:
            DataFrame with cohort_label as index and columns for each horizon
            (e.g. 'ret_4w', 'ret_8w', 'ret_12w'), plus 'cohort_size'.
        """
        vols = self.volunteers.copy()
        vols["cohort"] = vols["join_date"].dt.to_period(cohort_period)

        rows = []
        for cohort_label, cohort_vols in vols.groupby("cohort"):
            cohort_ids  = set(cohort_vols["volunteer_id"])
            cohort_size = len(cohort_ids)
            cohort_start = cohort_vols["join_date"].min()

            row: Dict = {"cohort_label": str(cohort_label), "cohort_size": cohort_size}

            for w in weeks:
                cutoff_start = cohort_start + timedelta(weeks=w - 1)
                cutoff_end   = cohort_start + timedelta(weeks=w)
                active_ids = set(
                    self.sessions.loc[
                        (self.sessions["session_date"] >= cutoff_start)
                        & (self.sessions["session_date"] < cutoff_end)
                        & (self.sessions["volunteer_id"].isin(cohort_ids)),
                        "volunteer_id",
                    ]
                )
                row[f"ret_{w}w"] = round(len(active_ids) / cohort_size, 4) if cohort_size > 0 else 0.0

            rows.append(row)

        result = pd.DataFrame(rows).set_index("cohort_label")

        # Drop cohorts that haven't had enough time to reach the max horizon
        max_weeks = max(weeks)
        max_cohort_start = self.reference_date - timedelta(weeks=max_weeks)
        result = result[
            pd.PeriodIndex(result.index, freq=cohort_period).start_time <= max_cohort_start
        ]
        return result

    # ------------------------------------------------------------------
    # 3. Skill Supply vs Demand
    # ------------------------------------------------------------------

    def skill_supply_demand_analysis(self) -> pd.DataFrame:
        """
        Compare skill supply (volunteer profiles) against skill demand (project requirements).

        Returns a DataFrame with columns:
            skill, supply_count, demand_count, gap (demand - supply),
            supply_pct, demand_pct, status ('surplus'|'balanced'|'shortage').
        """
        # --- Supply: skills volunteers have ---
        if self.skills is not None:
            supply_series = self.skills["skill_name"].str.strip().str.lower()
        elif "skills" in self.volunteers.columns:
            supply_series = (
                self.volunteers["skills"]
                .dropna()
                .str.split(",")
                .explode()
                .str.strip()
                .str.lower()
            )
        else:
            return pd.DataFrame(columns=["skill", "supply_count", "demand_count", "gap"])

        supply = supply_series.value_counts().rename("supply_count")

        # --- Demand: skills required by active projects ---
        active_projects = self.projects[
            self.projects["status"].isin(["active", "open"])
        ]
        if "required_skills" not in active_projects.columns or active_projects.empty:
            demand = pd.Series(dtype=int, name="demand_count")
        else:
            demand = (
                active_projects["required_skills"]
                .dropna()
                .str.split(",")
                .explode()
                .str.strip()
                .str.lower()
                .value_counts()
                .rename("demand_count")
            )

        df = pd.concat([supply, demand], axis=1).fillna(0).astype(int)
        df.index.name = "skill"
        df = df.reset_index()

        total_supply = df["supply_count"].sum()
        total_demand = df["demand_count"].sum()
        df["supply_pct"] = (df["supply_count"] / total_supply * 100).round(2)
        df["demand_pct"] = (df["demand_count"] / total_demand * 100).round(2) if total_demand > 0 else 0.0
        df["gap"] = df["demand_count"] - df["supply_count"]

        def classify(gap: int) -> str:
            if gap > 2:
                return "shortage"
            elif gap < -2:
                return "surplus"
            return "balanced"

        df["status"] = df["gap"].apply(classify)
        return df.sort_values("gap", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 4. Impact Scoring
    # ------------------------------------------------------------------

    def compute_impact_scores(self) -> pd.DataFrame:
        """
        Compute a composite impact score (0–100) per volunteer.

        Score components (weights):
          - Completed project count       : 35%
          - Average project outcome rating: 30%
          - Total hours contributed       : 20%
          - Skill-match quality           : 15%

        Returns:
            DataFrame with volunteer_id and impact_score columns, sorted descending.
        """
        # Component 1: completed projects per volunteer
        completed = self.projects[self.projects["status"] == "completed"]
        sessions_completed = self.sessions[
            self.sessions["project_id"].isin(completed["project_id"])
        ]
        project_count = (
            sessions_completed.groupby("volunteer_id")["project_id"]
            .nunique()
            .rename("completed_projects")
        )

        # Component 2: avg outcome rating of completed projects the volunteer worked on
        sessions_with_rating = sessions_completed.merge(
            completed[["project_id", "outcome_rating"]], on="project_id", how="left"
        )
        avg_rating = (
            sessions_with_rating.groupby("volunteer_id")["outcome_rating"]
            .mean()
            .rename("avg_outcome_rating")
        )

        # Component 3: total hours
        total_hours = (
            self.sessions.groupby("volunteer_id")["hours"]
            .sum()
            .rename("total_hours")
        )

        # Component 4: skill-match quality
        # Proxy: volunteers with higher skill diversity score better
        if self.skills is not None:
            skill_match = (
                self.skills.groupby("volunteer_id")["skill_category"]
                .nunique()
                .rename("skill_diversity")
            )
        else:
            skill_match = self._compute_skill_diversity_from_profile().set_index("volunteer_id")[
                "skill_diversity"
            ]

        # Combine
        df = pd.concat([project_count, avg_rating, total_hours, skill_match], axis=1)
        df = df.reindex(self.volunteers["volunteer_id"]).fillna(0)

        # Min-max normalise each component to [0, 1]
        def normalise(series: pd.Series) -> pd.Series:
            vmin, vmax = series.min(), series.max()
            if vmax == vmin:
                return pd.Series(0.0, index=series.index)
            return (series - vmin) / (vmax - vmin)

        weights = {
            "completed_projects": 0.35,
            "avg_outcome_rating": 0.30,
            "total_hours": 0.20,
            "skill_diversity": 0.15,
        }

        score = sum(
            normalise(df[col]) * weight for col, weight in weights.items()
        )
        df["impact_score"] = (score * 100).round(1)

        return (
            df[["impact_score", "completed_projects", "avg_outcome_rating", "total_hours"]]
            .reset_index()
            .rename(columns={"index": "volunteer_id"})
            .sort_values("impact_score", ascending=False)
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # 5. Dashboard Summary
    # ------------------------------------------------------------------

    def get_dashboard_summary(self) -> Dict:
        """
        Generate a summary dictionary suitable for a dashboard rendering.

        Returns a dict with keys:
            as_of_date, total_volunteers, active_volunteers_30d,
            total_hours_contributed, avg_hours_per_volunteer,
            total_completed_projects, top_skills_in_demand,
            skill_shortage_count, cohort_retention_4w,
            cohort_retention_8w, cohort_retention_12w,
            top_10_volunteers_by_impact.
        """
        engagement = self.compute_engagement_metrics()
        impact      = self.compute_impact_scores()
        skill_gap   = self.skill_supply_demand_analysis()

        try:
            cohort = self.cohort_retention_analysis(weeks=[4, 8, 12])
            ret_4w  = round(cohort["ret_4w"].mean() * 100, 1) if "ret_4w" in cohort else None
            ret_8w  = round(cohort["ret_8w"].mean() * 100, 1) if "ret_8w" in cohort else None
            ret_12w = round(cohort["ret_12w"].mean() * 100, 1) if "ret_12w" in cohort else None
        except Exception:
            ret_4w = ret_8w = ret_12w = None

        top_10 = impact.head(10)[["volunteer_id", "impact_score"]].to_dict(orient="records")
        shortages = skill_gap[skill_gap["status"] == "shortage"]["skill"].tolist()
        top_demand = skill_gap.nlargest(5, "demand_count")["skill"].tolist()

        summary = {
            "as_of_date": str(self.reference_date.date()),
            "total_volunteers": len(self.volunteers),
            "active_volunteers_30d": int(engagement["is_active"].sum()),
            "active_pct": round(
                engagement["is_active"].mean() * 100, 1
            ),
            "total_hours_contributed": round(float(engagement["total_hours"].sum()), 1),
            "avg_hours_per_volunteer": round(float(engagement["total_hours"].mean()), 1),
            "total_completed_projects": int(
                (self.projects["status"] == "completed").sum()
            ),
            "top_skills_in_demand": top_demand,
            "skill_shortage_count": len(shortages),
            "skill_shortages": shortages[:10],
            "cohort_retention_4w_pct": ret_4w,
            "cohort_retention_8w_pct": ret_8w,
            "cohort_retention_12w_pct": ret_12w,
            "top_10_volunteers_by_impact": top_10,
        }

        return summary

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def weekly_active_volunteers(self) -> pd.Series:
        """Return a weekly time series of distinct active volunteers."""
        s = self.sessions.copy()
        s["week"] = s["session_date"].dt.to_period("W")
        return s.groupby("week")["volunteer_id"].nunique().rename("active_volunteers")

    def volunteer_leaderboard(self, top_n: int = 20) -> pd.DataFrame:
        """Return the top N volunteers by impact score with engagement context."""
        impact = self.compute_impact_scores().head(top_n)
        engagement = self.compute_engagement_metrics().reset_index()
        return impact.merge(
            engagement[["volunteer_id", "total_sessions", "total_hours", "is_active"]],
            on="volunteer_id",
            how="left",
        )
