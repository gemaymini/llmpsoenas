"""Render query-aligned mean best-so-far validation curves using only the standard library."""

from statistics import mean

STYLES = {
    "llm_pso": ("LLM-PSO", "#006f69", ""),
    "pso": ("PSO without LLM", "#b55216", "9 4"),
    "random": ("Random search", "#566884", "3 5"),
}


def render(traces, path):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 465" width="1120" height="465">',
           '<title>DARTS search on CIFAR-10, mean best validation accuracy across ten seeds</title>',
           '<rect width="1120" height="465" fill="white"/>',
           '<g font-family="Helvetica, Arial, sans-serif" fill="#162f46">']

    def label(x, y, msg, size=14, align="start", color="#162f46", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" '
                   f'fill="{color}" font-weight="{weight}">{msg}</text>')

    label(28, 33, "DARTS  /  CIFAR-10", 20, weight=700)
    label(28, 56, "Mean best validation accuracy (%) across 10 seeds", 15, color="#506479")
    for x, (name, color, dash) in zip((550, 710, 920), STYLES.values()):
        svg.append(f'<path d="M{x} 35h32" stroke="{color}" stroke-width="3" stroke-dasharray="{dash or "none"}"/>')
        label(x+41, 40, name, 15, color=color, weight=600)
    panels = [("gin", "Full space  /  GIN predictions", 93.8, 1.2),
              ("records", "Recorded subset  /  measured validation", 94.2, .8)]
    for i, (backend, title, low, span) in enumerate(panels):
        left = 74 + 550*i
        label(left, 102, title, 17, weight=700)
        for j in range(round(span/.2)+1):
            y = 388 - 260 * j * .2 / span
            label(left-10, y+5, f"{low+j*.2:.1f}", align="end", color="#506479")
            svg.append(f'<path d="M{left} {y}h404" stroke="#dce3e9"/>')
        for query in (10, 25, 50, 75, 100):
            label(left+404*(query-10)/90, 411, query, align="middle", color="#506479")
        label(left+202, 443, "Unique validation queries", 15, "middle")
        for method, (_, color, dash) in reversed(STYLES.items()):
            runs = traces[backend, method]
            values = [mean(row[q-1] for row in runs) for q in range(10, 101)]
            points = [(left+404*j/90, 388-260*(v-low)/span) for j,v in enumerate(values)]
            coords = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
            svg.append(f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="3" '
                       f'stroke-linejoin="round" stroke-dasharray="{dash or "none"}"/>')
            x,y = points[-1]
            svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"/>')
            label(x+10, y+5, f"{values[-1]:.3f}", 14, color=color, weight=700)
    path.write_text("\n".join(svg + ["</g></svg>"]) + "\n")
