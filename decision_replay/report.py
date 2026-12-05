"""Interactive single-file Plotly HTML comparison report generator (M4).


Strictly reuses frozen dataclasses from ``decision_replay.schema`` (v1.0.0)
and comparison utilities from ``decision_replay.metrics``.
"""


from __future__ import annotations


from datetime import date
from decimal import Decimal
import html
from pathlib import Path
from typing import Any, Optional, Sequence


from decision_replay.metrics import (
    build_comparison_summary,
    summarize_c_ledger_by_category,
)
from decision_replay.schema import (
    BranchMetrics,
    BranchResult,
    CLedgerRow,
    ReplaySnapshot,
    RuleInterventionLog,
    RulePolicy,
)


BRANCH_COLORS: tuple[str, ...] = (
    "#1d4ed8",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#e11d48",
    "#0891b2",
    "#4f46e5",
    "#ca8a04",
)


TIER_COLORS: dict[str, str] = {
    "living_pool": "rgba(16, 185, 129, 0.58)",
    "basket": "rgba(59, 130, 246, 0.55)",
    "main_equity": "rgba(99, 102, 241, 0.52)",
    "free_cash": "rgba(245, 158, 11, 0.50)",
    "liabilities": "rgba(220, 38, 38, 0.65)",
}


LIVING_POOL_FLOOR_CNY = 1_200_000.0
BASKET_FLOOR_CNY = 2_000_000.0
FORCED_REVIEW_DD_PCT = -40.0
DEEP_DD_THRESHOLD = Decimal("-0.30")




def _import_plotly() -> tuple[Any, Any]:
    """Lazily import plotly and raise an actionable ImportError when missing."""
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
    except ImportError as exc:
        raise ImportError(
            "生成交互式 HTML 报告需要安装 plotly，请先运行: pip install plotly"
        ) from exc
    return go, pio




def _ordered_branch_ids(
    results: dict[str, BranchResult],
    metrics: dict[str, BranchMetrics],
    baseline_id: str,
) -> list[str]:
    """Return branch IDs present in both results and metrics, baseline first."""
    common = [bid for bid in results if bid in metrics]
    if not common:
        raise ValueError("results 与 metrics 之间没有可对齐的 branch_id。")
    if baseline_id in common:
        return [baseline_id] + [bid for bid in common if bid != baseline_id]
    return common




def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert #rrggbb hex string to rgba(r, g, b, alpha)."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"




def _fmt_cny(val: Optional[Decimal], signed: bool = False) -> str:
    if val is None:
        return "—"
    f = float(val)
    if signed:
        if f > 0:
            return f"+¥{f:,.0f}"
        if f < 0:
            return f"-¥{abs(f):,.0f}"
        return "¥0"
    if f < 0:
        return f"-¥{abs(f):,.0f}"
    return f"¥{f:,.0f}"




def _fmt_pct(val: Optional[Decimal], signed: bool = False, decimals: int = 2) -> str:
    if val is None:
        return "—"
    pct = float(val) * 100.0
    if signed:
        return f"{pct:+.{decimals}f}%"
    return f"{pct:.{decimals}f}%"




def _fmt_num(val: Optional[Decimal], signed: bool = False, decimals: int = 2) -> str:
    if val is None:
        return "—"
    f = float(val)
    if signed:
        return f"{f:+.{decimals}f}"
    return f"{f:.{decimals}f}"




def _fmt_days(val: int, signed: bool = False) -> str:
    if signed:
        return f"{val:+d} 天"
    return f"{val:,d} 天"




def _sign_class(val: Optional[Decimal | int], invert: bool = False) -> str:
    """Return CSS tone class ('pos', 'neg', or 'neu')."""
    if val is None:
        return "neu"
    num = float(val)
    if abs(num) < 1e-12:
        return "neu"
    if invert:
        return "pos" if num < 0 else "neg"
    return "pos" if num > 0 else "neg"




def _base_layout(
    title: str,
    yaxis_title: str,
    height: int = 440,
    hovermode: str = "x unified",
) -> dict[str, Any]:
    return {
        "title": {
            "text": title,
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 15, "color": "#0f172a"},
        },
        "template": "plotly_white",
        "height": height,
        "hovermode": hovermode,
        "margin": {"l": 64, "r": 24, "t": 62, "b": 48},
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#ffffff",
        "font": {
            "family": "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif",
            "size": 12,
            "color": "#334155",
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(255,255,255,0.85)",
        },
        "xaxis": {
            "showgrid": True,
            "gridcolor": "#f1f5f9",
            "zeroline": False,
            "tickformat": "%Y-%m-%d",
        },
        "yaxis": {
            "title": yaxis_title,
            "showgrid": True,
            "gridcolor": "#f1f5f9",
            "zerolinecolor": "#cbd5e1",
        },
    }




def _build_twr_chart(
    go: Any,
    ordered_ids: list[str],
    results: dict[str, BranchResult],
    color_map: dict[str, str],
    baseline_id: str,
) -> Any:
    """Chart 1: Parallel-universe TWR index curves + RuleInterventionLog markers."""
    fig = go.Figure()


    for bid in ordered_ids:
        res = results[bid]
        snaps = sorted(res.snapshots, key=lambda s: s.snap_date)
        if not snaps:
            continue
        dates = [s.snap_date.isoformat() for s in snaps]
        twr_vals = [float(s.twr_index) for s in snaps]
        nav_vals = [float(s.nav_cny) for s in snaps]
        base_twr = float(snaps[0].twr_index) if snaps[0].twr_index > 0 else 1.0
        ret_pcts = [(v / base_twr - 1.0) * 100.0 for v in twr_vals]
        custom = [[r, n] for r, n in zip(ret_pcts, nav_vals)]


        is_base = bid == baseline_id
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=twr_vals,
                mode="lines",
                name=f"{res.name} ({bid})",
                line={
                    "color": color_map[bid],
                    "width": 2.8 if is_base else 2.2,
                    "dash": "solid",
                },
                customdata=custom,
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "日期: %{x}<br>"
                    "TWR 指数: %{y:.4f} (%{customdata[0]:+.2f}%)<br>"
                    "总净值: ¥%{customdata[1]:,.0f}"
                    "<extra></extra>"
                ),
            )
        )


        if res.interventions:
            snap_by_date: dict[date, ReplaySnapshot] = {s.snap_date: s for s in snaps}
            sorted_snap_dates = [s.snap_date for s in snaps]
            int_x: list[str] = []
            int_y: list[float] = []
            int_text: list[str] = []
            for log in sorted(res.interventions, key=lambda x: (x.snap_date, x.event_id)):
                snap = snap_by_date.get(log.snap_date)
                if snap is None:
                    prior = [d for d in sorted_snap_dates if d <= log.snap_date]
                    snap = snap_by_date[prior[-1]] if prior else snaps[0]
                int_x.append(log.snap_date.isoformat())
                int_y.append(float(snap.twr_index))
                sym = log.symbol or "—"
                int_text.append(
                    f"<b>干预 · {html.escape(res.name)}</b><br>"
                    f"日期: {log.snap_date.isoformat()}<br>"
                    f"规则: {html.escape(log.rule_code)} | 动作: {html.escape(log.action_taken)}<br>"
                    f"标的: {html.escape(sym)} | 金额: {_fmt_cny(log.amount_cny)}<br>"
                    f"说明: {html.escape(log.detail)}"
                )


            fig.add_trace(
                go.Scatter(
                    x=int_x,
                    y=int_y,
                    mode="markers",
                    name=f"{res.name} 规则干预点",
                    marker={
                        "symbol": "diamond",
                        "size": 9,
                        "color": color_map[bid],
                        "line": {"width": 1.5, "color": "#ffffff"},
                    },
                    hovertext=int_text,
                    hoverinfo="text",
                )
            )


    fig.add_hline(y=1.0, line_dash="dot", line_color="#94a3b8", line_width=1)
    fig.update_layout(**_base_layout("图 1 · 平行宇宙 TWR 净值指数对比与规则干预点", "TWR 净值指数"))
    return fig




def _build_nav_structure_chart(
    go: Any,
    ordered_ids: list[str],
    results: dict[str, BranchResult],
    color_map: dict[str, str],
    baseline_id: str,
    living_pool_floor_cny: float = LIVING_POOL_FLOOR_CNY,
    basket_floor_cny: float = BASKET_FLOOR_CNY,
) -> Any:
    """Chart 2: Absolute NAV (CNY) + 3-tier capital structure stacked area + floor lines."""
    fig = go.Figure()


    stack_trace_ranges: dict[str, tuple[int, int]] = {}
    for idx, bid in enumerate(ordered_ids):
        res = results[bid]
        snaps = sorted(res.snapshots, key=lambda s: s.snap_date)
        if not snaps:
            continue
        dates = [s.snap_date.isoformat() for s in snaps]
        visible = idx == 0
        start_i = len(fig.data)


        tier_specs = [
            ("生活池 (Living Pool)", [float(s.living_pool_cny) for s in snaps], TIER_COLORS["living_pool"], "tiers"),
            ("篮子 (Basket T2)", [float(s.basket_cny) for s in snaps], TIER_COLORS["basket"], "tiers"),
            ("主仓权益 (Main T1)", [float(s.main_equity_cny) for s in snaps], TIER_COLORS["main_equity"], "tiers"),
            ("自由现金 (Free Cash)", [float(s.free_cash_cny) for s in snaps], TIER_COLORS["free_cash"], "tiers"),
        ]
        for label, ys, fill_rgba, stackgroup in tier_specs:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=ys,
                    mode="lines",
                    name=label,
                    stackgroup=f"{stackgroup}_{bid}",
                    line={"width": 0.6, "color": fill_rgba},
                    fillcolor=fill_rgba,
                    visible=visible,
                    hovertemplate=f"{label}: ¥%{{y:,.0f}}<extra></extra>",
                )
            )


        liab_ys = [-float(abs(s.liabilities_cny)) for s in snaps]
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=liab_ys,
                mode="lines",
                name="负债 (Liabilities)",
                fill="tozeroy",
                line={"width": 1.2, "color": TIER_COLORS["liabilities"]},
                fillcolor="rgba(220, 38, 38, 0.25)",
                visible=visible,
                hovertemplate="负债: ¥%{y:,.0f}<extra></extra>",
            )
        )
        end_i = len(fig.data)
        stack_trace_ranges[bid] = (start_i, end_i)


    nav_start_i = len(fig.data)
    for bid in ordered_ids:
        res = results[bid]
        snaps = sorted(res.snapshots, key=lambda s: s.snap_date)
        if not snaps:
            continue
        dates = [s.snap_date.isoformat() for s in snaps]
        navs = [float(s.nav_cny) for s in snaps]
        is_base = bid == baseline_id
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=navs,
                mode="lines",
                name=f"总净值 · {res.name}",
                line={
                    "color": color_map[bid],
                    "width": 2.6 if is_base else 2.0,
                    "dash": "solid" if is_base else "dash",
                },
                hovertemplate="<b>%{fullData.name}</b>: ¥%{y:,.0f}<extra></extra>",
            )
        )
    total_traces = len(fig.data)


    if living_pool_floor_cny > 0:
        fig.add_hline(
            y=living_pool_floor_cny,
            line_dash="dash",
            line_color="#059669",
            line_width=1.4,
            annotation_text=f"生活池底线 ¥{living_pool_floor_cny:,.0f}",
            annotation_position="top left",
            annotation_font={"size": 11, "color": "#059669"},
        )
    if basket_floor_cny > 0:
        fig.add_hline(
            y=basket_floor_cny,
            line_dash="dash",
            line_color="#2563eb",
            line_width=1.4,
            annotation_text=f"篮子底线 ¥{basket_floor_cny:,.0f}",
            annotation_position="top left",
            annotation_font={"size": 11, "color": "#2563eb"},
        )


    layout = _base_layout("图 2 · 绝对总净值（CNY）与三层资金结构堆叠", "金额 (CNY)", height=470)
    layout["yaxis"]["tickprefix"] = "¥"
    layout["yaxis"]["tickformat"] = ",.0f"


    if len(stack_trace_ranges) > 1:
        buttons = []
        for bid in ordered_ids:
            if bid not in stack_trace_ranges:
                continue
            s_start, s_end = stack_trace_ranges[bid]
            vis = [False] * total_traces
            for i in range(s_start, s_end):
                vis[i] = True
            for i in range(nav_start_i, total_traces):
                vis[i] = True
            buttons.append(
                {
                    "label": f"堆叠结构: {results[bid].name}",
                    "method": "update",
                    "args": [{"visible": vis}],
                }
            )
        layout["updatemenus"] = [
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 0.01,
                "xanchor": "left",
                "y": 1.15,
                "yanchor": "top",
                "bgcolor": "#f8fafc",
                "bordercolor": "#cbd5e1",
                "font": {"size": 11},
            }
        ]
        layout["margin"]["t"] = 84


    fig.update_layout(**layout)
    return fig




def _build_underwater_chart(
    go: Any,
    ordered_ids: list[str],
    results: dict[str, BranchResult],
    color_map: dict[str, str],
    baseline_id: str,
    forced_review_dd_pct: float = FORCED_REVIEW_DD_PCT,
) -> Any:
    """Chart 3: Multi-branch underwater drawdown area chart + -40% forced review line."""
    fig = go.Figure()


    for bid in ordered_ids:
        res = results[bid]
        snaps = sorted(res.snapshots, key=lambda s: s.snap_date)
        if not snaps:
            continue
        dates = [s.snap_date.isoformat() for s in snaps]
        dds = [float(s.twr_drawdown_pct) * 100.0 for s in snaps]
        is_base = bid == baseline_id
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=dds,
                mode="lines",
                name=f"{res.name} ({bid})",
                fill="tozeroy",
                line={"color": color_map[bid], "width": 2.2 if is_base else 1.8},
                fillcolor=_hex_to_rgba(color_map[bid], 0.18 if is_base else 0.12),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "日期: %{x}<br>"
                    "水下回撤: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )


    fig.add_hline(
        y=forced_review_dd_pct,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.6,
        annotation_text=f"强制复核警戒线 ({forced_review_dd_pct:.0f}%)",
        annotation_position="bottom left",
        annotation_font={"size": 11, "color": "#dc2626"},
    )


    layout = _base_layout("图 3 · 水下回撤面积图（Underwater Area · 心理痛感对比）", "TWR 回撤 (%)")
    layout["yaxis"]["ticksuffix"] = "%"
    layout["yaxis"]["rangemode"] = "tozero"
    fig.update_layout(**layout)
    return fig




def _find_dd30_intervals(snapshots: Sequence[ReplaySnapshot]) -> list[tuple[str, str]]:
    """Extract contiguous date intervals where main_drawdown_pct <= -0.30."""
    intervals: list[tuple[str, str]] = []
    start: Optional[date] = None
    end: Optional[date] = None
    for snap in snapshots:
        if snap.main_drawdown_pct <= DEEP_DD_THRESHOLD:
            if start is None:
                start = snap.snap_date
            end = snap.snap_date
        else:
            if start is not None and end is not None:
                intervals.append((start.isoformat(), end.isoformat()))
            start = None
            end = None
    if start is not None and end is not None:
        intervals.append((start.isoformat(), end.isoformat()))
    return intervals




def _build_dry_powder_chart(
    go: Any,
    ordered_ids: list[str],
    results: dict[str, BranchResult],
    color_map: dict[str, str],
    baseline_id: str,
) -> Any:
    """Chart 4: Dry powder ratio (%) time series with shaded Main DD <= -30% stress windows."""
    fig = go.Figure()


    for bid in ordered_ids:
        res = results[bid]
        snaps = sorted(res.snapshots, key=lambda s: s.snap_date)
        if not snaps:
            continue
        dates = [s.snap_date.isoformat() for s in snaps]
        dp_pcts = [float(s.dry_powder_ratio) * 100.0 for s in snaps]
        main_dds = [float(s.main_drawdown_pct) * 100.0 for s in snaps]
        is_base = bid == baseline_id
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=dp_pcts,
                mode="lines",
                name=f"{res.name} ({bid})",
                line={"color": color_map[bid], "width": 2.4 if is_base else 2.0},
                customdata=main_dds,
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "日期: %{x}<br>"
                    "可用弹药占比: %{y:.2f}%<br>"
                    "主仓回撤: %{customdata:.2f}%"
                    "<extra></extra>"
                ),
            )
        )


    base_snaps = sorted(results[ordered_ids[0]].snapshots, key=lambda s: s.snap_date)
    for idx, (x0, x1) in enumerate(_find_dd30_intervals(base_snaps)):
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(220, 38, 38, 0.08)",
            line_width=0,
            annotation_text="大跌期 (主仓≤-30%)" if idx == 0 else None,
            annotation_position="top left",
            annotation_font={"size": 10, "color": "#b91c1c"},
        )


    layout = _base_layout("图 4 · 大跌期可用弹药占比（Dry Powder %）时间序列", "可用弹药占比 (%)")
    layout["yaxis"]["ticksuffix"] = "%"
    layout["yaxis"]["rangemode"] = "tozero"
    fig.update_layout(**layout)
    return fig




def _render_kpi_cards(summary_rows: list[dict[str, Any]], baseline_name: str) -> str:
    """Render top KPI comparison cards for all branches."""
    cards_html: list[str] = []
    for row in summary_rows:
        is_base = row["is_baseline"]
        badge = (
            '<span class="badge badge-base">基准实盘</span>'
            if is_base
            else f'<span class="badge badge-fork">平行分支 · vs {html.escape(baseline_name)}</span>'
        )
        delta_nav_html = (
            ""
            if is_base
            else f'<span class="delta {_sign_class(row["delta_nav_cny"])}">Δ {_fmt_cny(row["delta_nav_cny"], signed=True)}</span>'
        )
        delta_twr_html = (
            ""
            if is_base
            else f'<span class="delta {_sign_class(row["delta_twr_return"])}">Δ {_fmt_pct(row["delta_twr_return"], signed=True)}</span>'
        )
        delta_ulcer_html = (
            ""
            if is_base
            else f'<span class="delta {_sign_class(row["ulcer_index_reduction"])}">降幅 {_fmt_num(row["ulcer_index_reduction"], signed=True)}</span>'
        )
        delta_dd_html = (
            ""
            if is_base
            else f'<span class="delta {_sign_class(row["max_drawdown_improvement"])}">改善 {_fmt_pct(row["max_drawdown_improvement"], signed=True)}</span>'
        )
        delta_uw_html = (
            ""
            if is_base
            else f'<span class="delta {_sign_class(row["delta_underwater_days"], invert=True)}">Δ {_fmt_days(row["delta_underwater_days"], signed=True)}</span>'
        )
        delta_dp_html = (
            ""
            if is_base or row["delta_avg_dry_powder_dd30"] is None
            else f'<span class="delta {_sign_class(row["delta_avg_dry_powder_dd30"])}">Δ {_fmt_pct(row["delta_avg_dry_powder_dd30"], signed=True)}</span>'
        )


        cards_html.append(
            f"""
            <div class="kpi-card {'kpi-card-base' if is_base else ''}">
              <div class="kpi-card-head">
                <div>
                  <div class="kpi-branch-name">{html.escape(str(row['name']))}</div>
                  <div class="kpi-branch-id">{html.escape(str(row['branch_id']))} · {row['start_date'].isoformat()} ~ {row['end_date'].isoformat()}</div>
                </div>
                {badge}
              </div>
              <div class="kpi-grid">
                <div class="kpi-item">
                  <div class="kpi-label">期末总净值 (CNY)</div>
                  <div class="kpi-val">{_fmt_cny(row['final_nav_cny'])}</div>
                  {delta_nav_html}
                </div>
                <div class="kpi-item">
                  <div class="kpi-label">累计 TWR / 年化 CAGR</div>
                  <div class="kpi-val {_sign_class(row['total_twr_return'])}">{_fmt_pct(row['total_twr_return'], signed=True)} <span class="kpi-sub">({ _fmt_pct(row['cagr_twr'], signed=True) })</span></div>
                  {delta_twr_html}
                </div>
                <div class="kpi-item">
                  <div class="kpi-label">最大回撤 (TWR)</div>
                  <div class="kpi-val neg">{_fmt_pct(row['max_drawdown_twr'])}</div>
                  {delta_dd_html}
                </div>
                <div class="kpi-item">
                  <div class="kpi-label">溃疡指数 / Martin Ratio</div>
                  <div class="kpi-val">{_fmt_num(row['ulcer_index'])} <span class="kpi-sub">/ {_fmt_num(row['martin_ratio'])}</span></div>
                  {delta_ulcer_html}
                </div>
                <div class="kpi-item">
                  <div class="kpi-label">最长水下天数</div>
                  <div class="kpi-val">{_fmt_days(row['max_underwater_days'])}</div>
                  {delta_uw_html}
                </div>
                <div class="kpi-item">
                  <div class="kpi-label">大跌期平均弹药 (≤-30%)</div>
                  <div class="kpi-val">{_fmt_pct(row['avg_dry_powder_during_dd30'])}</div>
                  {delta_dp_html}
                </div>
              </div>
            </div>
            """
        )
    return "\n".join(cards_html)




def _render_comparison_table(summary_rows: list[dict[str, Any]]) -> str:
    """Render side-by-side summary table with delta vs baseline."""
    body_rows: list[str] = []
    for r in summary_rows:
        is_base = r["is_baseline"]
        row_cls = ' class="row-baseline"' if is_base else ""
        base_tag = ' <span class="tag-mini">基准</span>' if is_base else ""
        body_rows.append(
            f"""
            <tr{row_cls}>
              <td class="col-text"><strong>{html.escape(str(r['name']))}</strong>{base_tag}<div class="cell-sub">{html.escape(str(r['branch_id']))}</div></td>
              <td>{_fmt_cny(r['final_nav_cny'])}<div class="cell-sub {_sign_class(r['delta_nav_cny'])}">{'—' if is_base else _fmt_cny(r['delta_nav_cny'], signed=True)}</div></td>
              <td class="{_sign_class(r['net_profit_cny'])}">{_fmt_cny(r['net_profit_cny'], signed=True)}</td>
              <td class="{_sign_class(r['total_twr_return'])}">{_fmt_pct(r['total_twr_return'], signed=True)}<div class="cell-sub {_sign_class(r['delta_twr_return'])}">{'—' if is_base else _fmt_pct(r['delta_twr_return'], signed=True)}</div></td>
              <td class="{_sign_class(r['cagr_twr'])}">{_fmt_pct(r['cagr_twr'], signed=True)}</td>
              <td class="neg">{_fmt_pct(r['max_drawdown_twr'])}<div class="cell-sub {_sign_class(r['max_drawdown_improvement'])}">{'—' if is_base else '改善 ' + _fmt_pct(r['max_drawdown_improvement'], signed=True)}</div></td>
              <td>{_fmt_num(r['ulcer_index'])}<div class="cell-sub {_sign_class(r['ulcer_index_reduction'])}">{'—' if is_base else '降幅 ' + _fmt_num(r['ulcer_index_reduction'], signed=True)}</div></td>
              <td>{_fmt_num(r['martin_ratio'])}</td>
              <td>{_fmt_days(r['max_underwater_days'])}<div class="cell-sub {_sign_class(r['delta_underwater_days'], invert=True)}">{'—' if is_base else _fmt_days(r['delta_underwater_days'], signed=True)}</div></td>
              <td>{_fmt_pct(r['avg_dry_powder_during_dd30'])}<div class="cell-sub">最低 {_fmt_pct(r['min_dry_powder_during_dd30'])}</div></td>
              <td>{r['living_pool_breach_days']} / {r['basket_floor_breach_days']}</td>
              <td>{r['intervention_count']}</td>
              <td class="{_sign_class(r['c_ledger_net_effect_cny'])}">{_fmt_cny(r['c_ledger_net_effect_cny'], signed=True)}</td>
            </tr>
            """
        )
    return f"""
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th class="col-text">分支名称</th>
            <th>期末总净值 / Δ</th>
            <th>净盈利 (CNY)</th>
            <th>累计 TWR / Δ</th>
            <th>年化 CAGR</th>
            <th>最大回撤 / 改善</th>
            <th>Ulcer Index / 降幅</th>
            <th>Martin Ratio</th>
            <th>最长水下 / Δ</th>
            <th>大跌期弹药 (均/低)</th>
            <th>底线击穿 (池/篮)</th>
            <th>干预次数</th>
            <th>C 账净效果 (CNY)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(body_rows)}
        </tbody>
      </table>
    </div>
    """




def _render_interventions_table(
    ordered_ids: list[str],
    results: dict[str, BranchResult],
) -> str:
    """Render rule intervention attribution log across all branches."""
    logs: list[tuple[str, RuleInterventionLog]] = []
    for bid in ordered_ids:
        res = results[bid]
        for log in res.interventions:
            logs.append((res.name, log))
    logs.sort(key=lambda item: (item[1].snap_date, item[1].branch_id, item[1].event_id))


    if not logs:
        return '<div class="empty-state">本次回测区间内无规则干预记录。</div>'


    rows_html: list[str] = []
    for branch_name, log in logs:
        rows_html.append(
            f"""
            <tr>
              <td>{log.snap_date.isoformat()}</td>
              <td class="col-text"><strong>{html.escape(branch_name)}</strong><div class="cell-sub">{html.escape(log.branch_id)}</div></td>
              <td><code>{html.escape(log.event_id)}</code></td>
              <td><span class="pill">{html.escape(log.rule_code)}</span></td>
              <td class="col-text">{html.escape(log.action_taken)}</td>
              <td>{html.escape(log.symbol or '—')}</td>
              <td>{_fmt_cny(log.amount_cny)}</td>
              <td class="col-text">{html.escape(log.detail)}</td>
            </tr>
            """
        )


    return f"""
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>日期</th>
            <th class="col-text">分支</th>
            <th>事件 ID</th>
            <th>规则代码</th>
            <th class="col-text">干预动作</th>
            <th>标的</th>
            <th>涉及金额 (CNY)</th>
            <th class="col-text">归因说明</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    """




def _render_c_ledger_tables(
    ordered_ids: list[str],
    metrics: dict[str, BranchMetrics],
) -> str:
    """Render C-ledger category subtotals and detailed sell-discipline rows."""
    all_rows: list[tuple[str, str, CLedgerRow]] = []
    for bid in ordered_ids:
        m = metrics[bid]
        for row in m.c_ledger_rows:
            all_rows.append((m.branch_id, m.name, row))


    if not all_rows:
        return '<div class="empty-state">本次回测区间内无有效卖出交易（SELL），暂无 C 账机会成本记录。</div>'


    subtotal_rows_html: list[str] = []
    for bid in ordered_ids:
        m = metrics[bid]
        if not m.c_ledger_rows:
            continue
        cat_summaries = summarize_c_ledger_by_category(m.c_ledger_rows)
        for item in cat_summaries:
            subtotal_rows_html.append(
                f"""
                <tr>
                  <td class="col-text"><strong>{html.escape(m.name)}</strong></td>
                  <td class="col-text"><span class="pill">{html.escape(item['sell_reason_cat'])}</span></td>
                  <td>{item['trade_count']}</td>
                  <td class="pos">{item['saved_count']}</td>
                  <td class="neg">{item['missed_count']}</td>
                  <td>{_fmt_pct(item['win_rate'])}</td>
                  <td>{_fmt_cny(item['total_sell_cny'])}</td>
                  <td class="{_sign_class(item['avg_hedge_rate'])}">{_fmt_pct(item['avg_hedge_rate'], signed=True)}</td>
                  <td class="{_sign_class(item['net_effect_cny'])}"><strong>{_fmt_cny(item['net_effect_cny'], signed=True)}</strong></td>
                </tr>
                """
            )
        total_sell_m = sum(
            (r.sell_value_cny if r.sell_value_cny is not None else r.sell_price_raw * r.quantity * (r.sell_fx or Decimal("1")) for r in m.c_ledger_rows),
            Decimal("0"),
        )
        avg_hedge_m = (m.c_ledger_net_effect_cny / total_sell_m) if total_sell_m > 0 else Decimal("0")
        subtotal_rows_html.append(
            f"""
            <tr class="row-subtotal">
              <td class="col-text"><strong>{html.escape(m.name)} · 合计</strong></td>
              <td class="col-text">全部分类</td>
              <td>{len(m.c_ledger_rows)}</td>
              <td class="pos">{sum(1 for r in m.c_ledger_rows if r.net_effect_cny > 0)}</td>
              <td class="neg">{sum(1 for r in m.c_ledger_rows if r.net_effect_cny < 0)}</td>
              <td>{_fmt_pct(Decimal(sum(1 for r in m.c_ledger_rows if r.net_effect_cny > 0)) / Decimal(len(m.c_ledger_rows)))}</td>
              <td>{_fmt_cny(total_sell_m)}</td>
              <td class="{_sign_class(avg_hedge_m)}">{_fmt_pct(avg_hedge_m, signed=True)}</td>
              <td class="{_sign_class(m.c_ledger_net_effect_cny)}"><strong>{_fmt_cny(m.c_ledger_net_effect_cny, signed=True)}</strong></td>
            </tr>
            """
        )


    detail_rows_html: list[str] = []
    for bid, bname, r in all_rows:
        horizon_badge = (
            f"{r.horizon_days}天 <span class=\"tag-warn\">未满期</span>"
            if r.is_partial_horizon
            else f"{r.horizon_days}天"
        )
        verdict = "卖对了" if r.net_effect_cny > 0 else ("卖飞了" if r.net_effect_cny < 0 else "持平")
        detail_rows_html.append(
            f"""
            <tr>
              <td class="col-text"><strong>{html.escape(bname)}</strong></td>
              <td><code>{html.escape(r.event_id)}</code></td>
              <td>{r.sell_date.isoformat()}</td>
              <td>{r.eval_date.isoformat()}</td>
              <td><strong>{html.escape(r.symbol)}</strong></td>
              <td>{float(r.quantity):,.2f}</td>
              <td>{float(r.sell_price_raw):,.3f}</td>
              <td>{float(r.eval_price_raw):,.3f}</td>
              <td>{html.escape(r.currency)}</td>
              <td class="{_sign_class(r.price_change_pct, invert=True)}">{_fmt_pct(r.price_change_pct, signed=True)}</td>
              <td class="col-text"><span class="pill">{html.escape(r.sell_reason_cat)}</span></td>
              <td>{horizon_badge}</td>
              <td class="{_sign_class(r.net_effect_cny)}"><strong>{_fmt_cny(r.net_effect_cny, signed=True)}</strong><div class="cell-sub">{verdict}</div></td>
            </tr>
            """
        )


    return f"""
    <h3 class="sub-heading">按卖出原因分类小计（sell_reason_cat）</h3>
    <div class="table-wrap" style="margin-bottom: 18px;">
      <table class="data-table">
        <thead>
          <tr>
            <th class="col-text">分支</th>
            <th class="col-text">卖出原因分类</th>
            <th>卖出笔数</th>
            <th>卖对笔数 (+)</th>
            <th>卖飞笔数 (-)</th>
            <th>卖出胜率</th>
            <th>总卖出额 (CNY)</th>
            <th>平均避险率</th>
            <th>C 账净效果小计 (CNY)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(subtotal_rows_html)}
        </tbody>
      </table>
    </div>
    <h3 class="sub-heading">逐笔卖出纪律 C 账明细（正值=卖对避险，负值=卖飞踏空）</h3>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th class="col-text">分支</th>
            <th>事件 ID</th>
            <th>卖出日</th>
            <th>评估日</th>
            <th>标的</th>
            <th>卖出股数</th>
            <th>卖出价(未复权)</th>
            <th>评估价(未复权)</th>
            <th>币种</th>
            <th>期间涨跌幅</th>
            <th class="col-text">卖出原因</th>
            <th>观察窗口</th>
            <th>C 账净效果 (CNY)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(detail_rows_html)}
        </tbody>
      </table>
    </div>
    """




def generate_comparison_html(
    results: dict[str, BranchResult],
    metrics: dict[str, BranchMetrics],
    output_path: str | Path,
    title: str = "Decision Replay · 平行宇宙决策回测报告",
    baseline_id: str = "main",
    include_plotlyjs: str | bool = "cdn",
    *,
    policy: Optional[RulePolicy] = None,
    living_pool_floor_cny: Optional[Decimal] = None,
    basket_floor_cny: Optional[Decimal] = None,
    main_dd_review_alert: Optional[Decimal] = None,
) -> Path:
    """Generate a self-contained, responsive interactive Plotly HTML comparison report."""
    go, pio = _import_plotly()


    ordered_ids = _ordered_branch_ids(results, metrics, baseline_id)
    effective_baseline_id = ordered_ids[0]
    color_map = {
        bid: BRANCH_COLORS[idx % len(BRANCH_COLORS)]
        for idx, bid in enumerate(ordered_ids)
    }


    metrics_list = [metrics[bid] for bid in ordered_ids]
    summary_rows = build_comparison_summary(metrics_list, baseline_id=effective_baseline_id)
    baseline_name = metrics[effective_baseline_id].name

    eff_living_floor = float(
        living_pool_floor_cny
        if living_pool_floor_cny is not None
        else (policy.living_pool_floor_cny if policy is not None else LIVING_POOL_FLOOR_CNY)
    )
    eff_basket_floor = float(
        basket_floor_cny
        if basket_floor_cny is not None
        else (policy.basket_floor_cny if policy is not None else BASKET_FLOOR_CNY)
    )
    eff_dd_alert_pct = (
        float(main_dd_review_alert) * 100.0
        if main_dd_review_alert is not None
        else (float(policy.main_dd_review_alert) * 100.0 if policy is not None else FORCED_REVIEW_DD_PCT)
    )


    fig_twr = _build_twr_chart(go, ordered_ids, results, color_map, effective_baseline_id)
    fig_nav = _build_nav_structure_chart(
        go,
        ordered_ids,
        results,
        color_map,
        effective_baseline_id,
        living_pool_floor_cny=eff_living_floor,
        basket_floor_cny=eff_basket_floor,
    )
    fig_uw = _build_underwater_chart(
        go,
        ordered_ids,
        results,
        color_map,
        effective_baseline_id,
        forced_review_dd_pct=eff_dd_alert_pct,
    )
    fig_dp = _build_dry_powder_chart(go, ordered_ids, results, color_map, effective_baseline_id)


    plotly_config = {
        "responsive": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    }


    chart1_html = pio.to_html(
        fig_twr,
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        div_id="chart-twr-index",
        config=plotly_config,
    )
    chart2_html = pio.to_html(
        fig_nav,
        full_html=False,
        include_plotlyjs=False,
        div_id="chart-nav-structure",
        config=plotly_config,
    )
    chart3_html = pio.to_html(
        fig_uw,
        full_html=False,
        include_plotlyjs=False,
        div_id="chart-underwater",
        config=plotly_config,
    )
    chart4_html = pio.to_html(
        fig_dp,
        full_html=False,
        include_plotlyjs=False,
        div_id="chart-dry-powder",
        config=plotly_config,
    )


    kpi_cards_html = _render_kpi_cards(summary_rows, baseline_name)
    comparison_table_html = _render_comparison_table(summary_rows)
    interventions_table_html = _render_interventions_table(ordered_ids, results)
    c_ledger_html = _render_c_ledger_tables(ordered_ids, metrics)


    base_m = metrics[effective_baseline_id]
    period_str = f"{base_m.start_date.isoformat()} 至 {base_m.end_date.isoformat()}"
    safe_title = html.escape(title)


    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --pos: #059669;
      --neg: #dc2626;
      --accent: #1d4ed8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif;
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}
    .container {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 24px 20px 56px;
    }}
    .report-header {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
      color: #ffffff;
      border-radius: 14px;
      padding: 24px 28px;
      margin-bottom: 22px;
      box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12);
    }}
    .report-header h1 {{
      margin: 0 0 8px;
      font-size: 24px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }}
    .report-meta {{
      font-size: 13px;
      color: #cbd5e1;
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
    }}
    .section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 22px;
      margin-bottom: 20px;
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }}
    .section-title {{
      margin: 0 0 14px;
      font-size: 17px;
      font-weight: 700;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .section-desc {{
      margin: -6px 0 14px;
      font-size: 13px;
      color: var(--muted);
    }}
    .sub-heading {{
      margin: 8px 0 10px;
      font-size: 14px;
      font-weight: 600;
      color: #334155;
    }}
    .cards-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
      margin-bottom: 18px;
    }}
    .kpi-card {{
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }}
    .kpi-card-base {{
      border-top: 3px solid var(--accent);
    }}
    .kpi-card-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
      margin-bottom: 14px;
      padding-bottom: 10px;
      border-bottom: 1px solid #f1f5f9;
    }}
    .kpi-branch-name {{
      font-size: 16px;
      font-weight: 700;
      color: var(--text);
    }}
    .kpi-branch-id {{
      font-size: 12px;
      color: var(--muted);
      margin-top: 2px;
    }}
    .badge {{
      font-size: 11px;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .badge-base {{
      background: #dbeafe;
      color: #1e40af;
    }}
    .badge-fork {{
      background: #ecfdf5;
      color: #065f46;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px 14px;
    }}
    .kpi-label {{
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 2px;
    }}
    .kpi-val {{
      font-size: 16px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--text);
    }}
    .kpi-sub {{
      font-size: 12px;
      font-weight: 500;
      color: var(--muted);
    }}
    .delta {{
      display: inline-block;
      margin-top: 2px;
      font-size: 11px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
    }}
    .pos {{ color: var(--pos); }}
    .neg {{ color: var(--neg); }}
    .neu {{ color: var(--muted); }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      font-variant-numeric: tabular-nums;
      min-width: 720px;
    }}
    .data-table th, .data-table td {{
      padding: 10px 12px;
      border-bottom: 1px solid #f1f5f9;
      text-align: right;
      vertical-align: middle;
    }}
    .data-table th {{
      background: #f8fafc;
      color: #475569;
      font-weight: 600;
      font-size: 12px;
      white-space: nowrap;
    }}
    .data-table th.col-text, .data-table td.col-text {{
      text-align: left;
    }}
    .data-table tbody tr:hover {{
      background: #f8fafc;
    }}
    .row-baseline {{
      background: #eff6ff;
    }}
    .row-subtotal {{
      background: #f8fafc;
      border-top: 2px solid #cbd5e1;
    }}
    .cell-sub {{
      font-size: 11px;
      color: var(--muted);
      margin-top: 2px;
    }}
    .tag-mini {{
      display: inline-block;
      margin-left: 6px;
      padding: 1px 6px;
      font-size: 10px;
      font-weight: 600;
      background: #dbeafe;
      color: #1e40af;
      border-radius: 4px;
    }}
    .tag-warn {{
      display: inline-block;
      margin-left: 4px;
      padding: 1px 5px;
      font-size: 10px;
      font-weight: 600;
      background: #fef3c7;
      color: #92400e;
      border-radius: 4px;
    }}
    .pill {{
      display: inline-block;
      padding: 2px 8px;
      font-size: 11px;
      font-weight: 600;
      background: #f1f5f9;
      color: #334155;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .chart-box {{
      width: 100%;
      min-height: 400px;
    }}
    .empty-state {{
      padding: 20px;
      text-align: center;
      color: var(--muted);
      font-size: 13px;
      background: #f8fafc;
      border-radius: 8px;
      border: 1px dashed #cbd5e1;
    }}
    .report-footer {{
      text-align: center;
      font-size: 12px;
      color: var(--muted);
      margin-top: 24px;
    }}
    @media (max-width: 768px) {{
      .container {{ padding: 14px 12px 40px; }}
      .report-header {{ padding: 18px 16px; }}
      .report-header h1 {{ font-size: 19px; }}
      .section {{ padding: 14px 14px; }}
      .cards-grid {{ grid-template-columns: 1fr; }}
      .kpi-grid {{ grid-template-columns: 1fr 1fr; gap: 10px; }}
      .kpi-val {{ font-size: 14px; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="report-header">
      <h1>{safe_title}</h1>
      <div class="report-meta">
        <span>回测区间：{period_str}</span>
        <span>基准分支：{html.escape(baseline_name)} ({html.escape(effective_baseline_id)})</span>
        <span>对比分支数：{len(ordered_ids)}</span>
      </div>
    </header>


    <section class="section" id="section-overview">
      <h2 class="section-title">1. 核心指标对比卡片与总对比表</h2>
      <p class="section-desc">聚焦集中价值投资的真实痛感与生存底线：净值与 TWR、溃疡指数（Ulcer Index）、Martin Ratio、最长水下天数及大跌期（主仓回撤 ≤ -30%）可用弹药。</p>
      <div class="cards-grid">
        {kpi_cards_html}
      </div>
      {comparison_table_html}
    </section>


    <section class="section" id="section-twr">
      <h2 class="section-title">2. 平行宇宙 TWR 净值指数对比图</h2>
      <p class="section-desc">剔除外部出入金影响的真实投资复利曲线，菱形标记标注各分支关键规则干预节点（悬停可查看日期、TWR、总净值与干预详情）。</p>
      <div class="chart-box">{chart1_html}</div>
    </section>


    <section class="section" id="section-nav-structure">
      <h2 class="section-title">3. 绝对总净值（CNY）与三层资金结构堆叠图</h2>
      <p class="section-desc">展示生活池、篮子（T2）、主仓权益（T1）、自由现金与负债结构，并按策略配置叠加生活池底线（¥{eff_living_floor:,.0f}）与篮子底线（¥{eff_basket_floor:,.0f}）参考虚线。</p>
      <div class="chart-box">{chart2_html}</div>
    </section>


    <section class="section" id="section-underwater">
      <h2 class="section-title">4. 水下回撤面积图（Underwater Area）</h2>
      <p class="section-desc">多分支叠加呈现水下深度与持续时间（心理痛感面积），红色虚线标示 -40% 强制复核警戒线。</p>
      <div class="chart-box">{chart3_html}</div>
    </section>


    <section class="section" id="section-dry-powder">
      <h2 class="section-title">5. 大跌期可用弹药占比（Dry Powder %）时间序列</h2>
      <p class="section-desc">跟踪各分支可用弹药占比变化；浅红阴影区间标示基准主仓回撤 ≤ -30% 的深度承压窗口。</p>
      <div class="chart-box">{chart4_html}</div>
    </section>


    <section class="section" id="section-interventions">
      <h2 class="section-title">6A. 规则干预逐笔差异归因表</h2>
      <p class="section-desc">按时间顺序记录所有分支触发的规则拦截、再平衡与风控干预明细。</p>
      {interventions_table_html}
    </section>


    <section class="section" id="section-c-ledger">
      <h2 class="section-title">6B. 卖出纪律 C 账（365 天机会成本归因）</h2>
      <p class="section-desc">衡量每笔卖出后在观察窗口内的未复权价差机会成本（CNY）：正值代表卖对了（规避下跌），负值代表卖飞了（错失上涨）。</p>
      {c_ledger_html}
    </section>


    <footer class="report-footer">
      Generated by decision-replay · Module M4 (Pain/C-Ledger Metrics &amp; Interactive Plotly Report)
    </footer>
  </div>
</body>
</html>
"""


    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page_html, encoding="utf-8")
    return out




__all__ = ["generate_comparison_html"]
