"""Paired differences on a common scale for the benchmark reports."""

import numpy as np


def effect_plot(path, rows, baseline, method, confidence="95%", row_label="Aspect / metric"):
    height = 88 + 42 * len(rows)
    bound = max(0.05, np.ceil(max(abs(v) for row in rows for v in row[2:]) * 20) / 20)

    def x(value):
        return round(360 + value / bound * 180, 2)

    chart = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 {height}" role="img">',
        f"<title>{method} minus {baseline} with paired {confidence} bootstrap intervals</title>",
        f'<rect width="840" height="{height}" rx="10" fill="#f6f9fc"/>',
        '<g font-family="Arial,sans-serif" font-size="16" fill="#14324b">',
        f'<text x="22" y="30" font-weight="bold">{row_label}</text>',
        f'<text x="180" y="30">Favors {baseline}</text>',
        f'<text x="540" y="30" text-anchor="end">Favors {method}</text>',
        f'<text x="590" y="30" font-weight="bold">Difference ({confidence} CI)</text>',
        '<path d="M20 43H820" stroke="#b1bcc8"/>',
    ]
    for value in [-bound, 0, bound]:
        color = "#526479" if value == 0 else "#dce4ec"
        chart.append(f'<path d="M{x(value)} 49V{height - 38}" stroke="{color}"/>')
        chart.append(
            f'<text x="{x(value)}" y="{height - 16}" text-anchor="middle">{value:g}</text>'
        )
    for i, (aspect, point, low, high) in enumerate(rows):
        y = 70 + i * 42
        chart.extend(
            [
                f'<text x="22" y="{y + 5}">{aspect}</text>',
                f'<path d="M{x(low)} {y}H{x(high)}" stroke="#00756e" stroke-width="3"/>',
                f'<circle cx="{x(point)}" cy="{y}" r="6" fill="#00756e"/>',
                f'<text x="590" y="{y + 5}">{point:+.4f} [{low:+.4f}, {high:+.4f}]</text>',
            ]
        )
    chart.append("</g></svg>")
    path.write_text("\n".join(chart) + "\n", encoding="ascii")
