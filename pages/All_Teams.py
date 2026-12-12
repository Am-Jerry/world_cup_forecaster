"""
pages/All_Teams.py
-------------------
Full table for all 48 real teams, reading directly from
outputs/simulation_results.csv.

The preferred view is Streamlit's interactive st.dataframe (sortable
columns, progress bars). That needs the pyarrow library, which can fail
to import on a freshly rebuilt Streamlit Cloud environment if pyarrow and
numpy end up on incompatible versions. Rather than letting the whole page
crash, we catch that and render the same data as a plain HTML table, which
has no pyarrow dependency at all.
"""

import streamlit as st
from src.theme import inject_css, load_results, flag, render_bottom_nav, render_footer, COLORS

st.set_page_config(page_title="All Teams — WC26", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")
inject_css()
render_bottom_nav("teams")

st.markdown("## 📊 All 48 Teams")
st.markdown(
    '<p class="wc-muted">Every team\'s tournament journey. 100% marks a stage a team reached, '
    "0% a stage it never got to — the tournament is over, so none of this is a forecast anymore.</p>",
    unsafe_allow_html=True,
)

df = load_results().copy()
df = df.sort_values("Winner%", ascending=False).reset_index(drop=True)

search = st.text_input("Search for a team", placeholder="e.g. Argentina")
if search:
    df = df[df["team"].str.contains(search, case=False)]

STAGE_COLS = ["R32%", "R16%", "QF%", "SF%", "Final%", "Winner%"]


def flat(html: str) -> str:
    """No indentation, no blank lines — keeps Streamlit's markdown parser from breaking the block."""
    return "\n".join(line.strip() for line in html.splitlines() if line.strip())


def render_html_table(frame):
    """pyarrow-free fallback: the same table as plain HTML with progress bars."""
    head = "".join(
        f'<th style="text-align:right;padding:10px 12px;font-size:10px;letter-spacing:1px;'
        f'text-transform:uppercase;color:{COLORS["text_muted"]};">{c.replace("%", "")}</th>'
        for c in STAGE_COLS
    )
    rows = ""
    for rank, (_, r) in enumerate(frame.iterrows(), start=1):
        cells = ""
        for c in STAGE_COLS:
            pct = float(r[c])
            color = COLORS["gold"] if c == "Winner%" and pct > 0 else "#FFFFFF"
            cells += (
                f'<td style="padding:8px 12px;text-align:right;position:relative;">'
                f'<div style="position:absolute;top:0;right:0;bottom:0;width:{pct:.0f}%;'
                f'background:{COLORS["accent"]};opacity:0.14;"></div>'
                f'<span style="position:relative;font-weight:600;color:{color};">{pct:.0f}%</span></td>'
            )
        rows += (
            f'<tr style="border-top:1px solid rgba(255,255,255,0.05);">'
            f'<td style="padding:8px 12px;color:rgba(255,255,255,0.35);font-size:12px;">{rank}</td>'
            f'<td style="padding:8px 12px;white-space:nowrap;font-weight:600;">{flag(r["team"])} {r["team"]}</td>'
            f"{cells}</tr>"
        )
    st.markdown(
        flat(
            f'<div style="overflow-x:auto;border:1px solid rgba(255,255,255,0.06);border-radius:14px;">'
            f'<table style="width:100%;border-collapse:collapse;font-size:13px;">'
            f'<thead><tr><th style="padding:10px 12px;"></th>'
            f'<th style="text-align:left;padding:10px 12px;font-size:10px;letter-spacing:1px;'
            f'text-transform:uppercase;color:{COLORS["text_muted"]};">Team</th>{head}</tr></thead>'
            f"<tbody>{rows}</tbody></table></div>"
        ),
        unsafe_allow_html=True,
    )


try:
    table = df.copy()
    table.insert(0, "Flag", table["team"].apply(flag))
    table.index = table.index + 1
    st.dataframe(
        table,
        use_container_width=True,
        height=560,
        column_config={
            "Flag": st.column_config.TextColumn("", width="small"),
            "team": st.column_config.TextColumn("Team"),
            "R32%": st.column_config.ProgressColumn("R32%", min_value=0, max_value=100, format="%.0f%%"),
            "R16%": st.column_config.ProgressColumn("R16%", min_value=0, max_value=100, format="%.0f%%"),
            "QF%": st.column_config.ProgressColumn("QF%", min_value=0, max_value=100, format="%.0f%%"),
            "SF%": st.column_config.ProgressColumn("SF%", min_value=0, max_value=100, format="%.0f%%"),
            "Final%": st.column_config.ProgressColumn("Final%", min_value=0, max_value=100, format="%.0f%%"),
            "Winner%": st.column_config.ProgressColumn("Winner%", min_value=0, max_value=100, format="%.0f%%"),
        },
    )
except ImportError:
    render_html_table(df)

render_footer()
