from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from joblib import load


ARTIFACTS_PATH = Path("artifacts.joblib")


@dataclass(frozen=True)
class NormCheck:
    label: str
    ok: bool
    actual: str
    expected: str


def _load_or_warn():
    if not ARTIFACTS_PATH.exists():
        st.warning(
            "Model artifacts not found. Run `python train_model.py --save artifacts.joblib` first.",
            icon="⚠️",
        )
        return None
    return load(ARTIFACTS_PATH)


def _approval_score(proba_by_class: dict[str, float]) -> float:
    """
    Convert class probabilities into a single 0-100 'Approval Probability Score'.
    Weighted toward Approved, penalizes Rejected.
    """
    approved = float(proba_by_class.get("Approved", 0.0))
    conditional = float(proba_by_class.get("Conditional", 0.0))
    rejected = float(proba_by_class.get("Rejected", 0.0))
    raw = (1.0 * approved) + (0.55 * conditional) + (0.0 * rejected)
    return float(np.clip(raw * 100.0, 0.0, 100.0))


def _gauge(value_0_100: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value_0_100,
            number={"suffix": " / 100"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#111827"},
                "steps": [
                    {"range": [0, 40], "color": "#fecaca"},
                    {"range": [40, 70], "color": "#fde68a"},
                    {"range": [70, 100], "color": "#bbf7d0"},
                ],
                "threshold": {"line": {"color": "#0f172a", "width": 4}, "thickness": 0.75, "value": 75},
            },
            title={"text": "Approval Probability Score"},
        )
    )
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def _render_check(check: NormCheck):
    bg = "#dcfce7" if check.ok else "#fee2e2"
    border = "#16a34a" if check.ok else "#dc2626"
    st.markdown(
        f"""
        <div style="
          background:{bg};
          border:1px solid {border};
          border-radius:10px;
          padding:12px 14px;
          margin:8px 0;">
          <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start;">
            <div style="font-weight:700;">{check.label}</div>
            <div style="font-weight:800;">{"PASS" if check.ok else "FAIL"}</div>
          </div>
          <div style="margin-top:6px;font-size:0.92rem;opacity:0.9;">
            <div><b>Actual</b>: {check.actual}</div>
            <div><b>Expected</b>: {check.expected}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _compute_checks(inputs: dict) -> list[NormCheck]:
    # Tune these "norms" to match your specific AICTE program type/year.
    norms = {
        "max_faculty_student_ratio": 20.0,  # e.g., 1:20
        "min_built_up_area_sqm": 6000.0,
        "min_lab_equipment_value": 8_000_000.0,
        "min_placement_percentage": 50.0,
        "min_research_papers_per_year": 3.0,
    }

    ratio = inputs["Faculty_Student_Ratio"]
    checks = [
        NormCheck(
            label="Faculty : Student ratio",
            ok=ratio <= norms["max_faculty_student_ratio"],
            actual=f"1:{ratio:.1f}",
            expected=f"≤ 1:{norms['max_faculty_student_ratio']:.0f}",
        ),
        NormCheck(
            label="Built-up area",
            ok=inputs["Built_up_Area_SqM"] >= norms["min_built_up_area_sqm"],
            actual=f"{inputs['Built_up_Area_SqM']:,.0f} sq.m",
            expected=f"≥ {norms['min_built_up_area_sqm']:,.0f} sq.m",
        ),
        NormCheck(
            label="Lab equipment value",
            ok=inputs["Lab_Equipment_Value"] >= norms["min_lab_equipment_value"],
            actual=f"₹{inputs['Lab_Equipment_Value']:,.0f}",
            expected=f"≥ ₹{norms['min_lab_equipment_value']:,.0f}",
        ),
        NormCheck(
            label="Placement percentage",
            ok=inputs["Placement_Percentage"] >= norms["min_placement_percentage"],
            actual=f"{inputs['Placement_Percentage']:.1f}%",
            expected=f"≥ {norms['min_placement_percentage']:.0f}%",
        ),
        NormCheck(
            label="Research papers per year",
            ok=inputs["Research_Papers_Per_Year"] >= norms["min_research_papers_per_year"],
            actual=f"{inputs['Research_Papers_Per_Year']:.1f}",
            expected=f"≥ {norms['min_research_papers_per_year']:.0f}",
        ),
    ]
    return checks


def main():
    st.set_page_config(page_title="Academic Regulatory Intelligence System", layout="wide")

    st.title("Academic Regulatory Intelligence System")
    st.caption("Synthetic demo: RandomForest on KPI-style metrics (not an official AICTE predictor).")

    artifacts = _load_or_warn()

    with st.sidebar:
        st.header("Institutional Metrics")

        col_a, col_b = st.columns(2)
        with col_a:
            faculty_count = st.number_input("Faculty count", min_value=1, value=60, step=1)
        with col_b:
            student_count = st.number_input("Student count", min_value=1, value=1200, step=10)

        faculty_student_ratio = float(student_count) / float(faculty_count)

        research_papers = st.number_input("Research papers per year", min_value=0, value=6, step=1)
        built_up_area = st.number_input("Built-up area (sq.m)", min_value=0.0, value=12000.0, step=250.0)
        lab_equipment_value = st.number_input("Lab equipment value (₹)", min_value=0.0, value=20000000.0, step=500000.0)
        placement_pct = st.slider("Placement percentage (%)", min_value=0, max_value=100, value=65, step=1)

        st.divider()
        st.subheader("Derived KPI")
        st.metric("Faculty : Student ratio", f"1:{faculty_student_ratio:.1f}")

    inputs = {
        "Faculty_Student_Ratio": faculty_student_ratio,
        "Research_Papers_Per_Year": float(research_papers),
        "Built_up_Area_SqM": float(built_up_area),
        "Lab_Equipment_Value": float(lab_equipment_value),
        "Placement_Percentage": float(placement_pct),
    }

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.subheader("Approval Probability")

        if artifacts is None:
            st.info("Train and save the model first to enable predictions.")
        else:
            pipe = artifacts["pipeline"]
            le = artifacts["label_encoder"]
            feature_names = artifacts.get("features")

            X = pd.DataFrame([inputs], columns=feature_names)
            proba = pipe.predict_proba(X)[0]
            class_probs = {cls: float(p) for cls, p in zip(le.classes_, proba)}

            score = _approval_score(class_probs)
            st.plotly_chart(_gauge(score), use_container_width=True)

            st.markdown("**Class probabilities**")
            st.dataframe(
                pd.DataFrame(
                    [{"Class": k, "Probability": v} for k, v in sorted(class_probs.items(), key=lambda kv: kv[1], reverse=True)]
                ),
                use_container_width=True,
                hide_index=True,
            )

    with right:
        st.subheader("Compliance Checklist")
        checks = _compute_checks(inputs)
        for c in checks:
            _render_check(c)


if __name__ == "__main__":
    main()

