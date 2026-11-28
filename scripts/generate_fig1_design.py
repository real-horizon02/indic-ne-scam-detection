"""Generate Figure 1: Study Design & Experimental Pipeline Flowchart.

Draws figures/fig1_study_design.png (300 dpi, white background,
left-to-right flowchart, text readable at 16 cm width, no title inside the image).
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path


def create_study_design_figure(output_path):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # 16 cm is ~6.3 inches. Figure aspect: 7.6 x 4.7 inches
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Color palette
    c_blue_border = '#1E3A8A'
    c_blue_bg = '#F8FAFC'
    c_blue_hdr = '#1E40AF'

    c_teal_border = '#0F766E'
    c_teal_bg = '#F0FDFA'
    c_teal_hdr = '#0F766E'

    c_indigo_border = '#4338CA'
    c_indigo_bg = '#EEF2FF'
    c_indigo_hdr = '#4338CA'

    c_slate_border = '#334155'
    c_slate_bg = '#F8FAFC'
    c_slate_hdr = '#334155'

    c_arrow = '#475569'

    # Box coordinates
    bw = 20.8    # Box width
    bh = 38.0    # Box height
    r1_y = 55.5  # Row 1 bottom
    r2_y = 4.5   # Row 2 bottom

    xs = [2.2, 26.8, 51.4, 76.0]

    boxes_info = [
        # Row 1: Boxes 1 to 4
        {
            'x': xs[0], 'y': r1_y, 'w': bw, 'h': bh,
            'border': c_blue_border, 'bg': c_blue_bg, 'hdr_color': c_blue_hdr,
            'title': '1. Synthetic Corpus',
            'lines': [
                '• 23,138 messages',
                '• 5 low-resource languages:',
                '  Nagamese, Mizo, Khasi,',
                '  Romanised Meiteilon,',
                '  Nepali',
                '• Cybercrime advisory',
                '  incident grounding'
            ]
        },
        {
            'x': xs[1], 'y': r1_y, 'w': bw, 'h': bh,
            'border': c_blue_border, 'bg': c_blue_bg, 'hdr_color': c_blue_hdr,
            'title': '2. Placeholder Masking',
            'lines': [
                'Entity abstraction:',
                '• AMOUNT',
                '• PHONE',
                '• URL',
                '• UPI_ID',
                '• ACCT (and OTP)',
                'Removes surface shortcuts'
            ]
        },
        {
            'x': xs[2], 'y': r1_y, 'w': bw, 'h': bh,
            'border': c_blue_border, 'bg': c_blue_bg, 'hdr_color': c_blue_hdr,
            'title': '3. Exact Deduplication',
            'lines': [
                'Canonical string match:',
                '• 13,843 unique messages',
                '• 8,670 legitimate (0)',
                '• 5,173 fraud (1)',
                '• Zero duplicate label',
                '  conflicts across corpus'
            ]
        },
        {
            'x': xs[3], 'y': r1_y, 'w': bw, 'h': bh,
            'border': c_teal_border, 'bg': c_teal_bg, 'hdr_color': c_teal_hdr,
            'title': '4. Family Grouping',
            'lines': [
                'Union-find clustering:',
                '• Same template & category',
                '• LaBSE ≥ 0.80 (legitimate)',
                '• Character TF-IDF ≥ 0.85',
                '───────────────────────',
                '• 69 disjoint families',
                '  (16 fraud, 53 legitimate)'
            ]
        },

        # Row 2: Boxes 5 to 8
        {
            'x': xs[0], 'y': r2_y, 'w': bw, 'h': bh,
            'border': c_teal_border, 'bg': c_teal_bg, 'hdr_color': c_teal_hdr,
            'title': '5. Fold Checks',
            'lines': [
                'Strict leakage verification:',
                '• No shared family',
                '• No identical text',
                '• No test-train similarity',
                '  ≥ 0.85 (character TF-IDF)',
                'Guarantees zero leakage'
            ]
        },
        {
            'x': xs[1], 'y': r2_y, 'w': bw, 'h': bh,
            'border': c_indigo_border, 'bg': c_indigo_bg, 'hdr_color': c_indigo_hdr,
            'title': '6. Grouped CV',
            'lines': [
                'Grouped cross-validation:',
                '• 5 test folds (disjoint)',
                '• 3 repeats',
                '• 3 random seeds (42, 43, 44)',
                '• 45 runs per model',
                '• Fixed threshold = 0.5'
            ]
        },
        {
            'x': xs[2], 'y': r2_y, 'w': bw, 'h': bh,
            'border': c_indigo_border, 'bg': c_indigo_bg, 'hdr_color': c_indigo_hdr,
            'title': '7. Five Models',
            'lines': [
                'Diverse baseline suite:',
                '• Majority class',
                '• Format-only XGBoost',
                '• Logistic regression (TF-IDF)',
                '• TF-IDF XGBoost',
                '• Character CNN'
            ]
        },
        {
            'x': xs[3], 'y': r2_y, 'w': bw, 'h': bh,
            'border': c_slate_border, 'bg': c_slate_bg, 'hdr_color': c_slate_hdr,
            'title': '8. Experiments',
            'lines': [
                '1 Main comparison (S1)',
                '2A/2B Cross-lingual transfer (S2)',
                '3 Surface-cue tests (S3)',
                '4 Hard legitimate msgs (S4)',
                '5 Learning curve (S5)',
                '6 Speed / throughput (S8)',
                '7 Real-world text audit (S9)'
            ]
        },
    ]

    # Draw boxes
    for b in boxes_info:
        # Box frame
        rect = FancyBboxPatch(
            (b['x'], b['y']), b['w'], b['h'],
            boxstyle="round,pad=0.5,rounding_size=1.2",
            edgecolor=b['border'], facecolor=b['bg'],
            linewidth=1.2, zorder=2
        )
        ax.add_patch(rect)

        # Header bar
        hdr_h = 6.8
        hdr_rect = FancyBboxPatch(
            (b['x'], b['y'] + b['h'] - hdr_h), b['w'], hdr_h,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            edgecolor=b['hdr_color'], facecolor=b['hdr_color'],
            linewidth=0.8, zorder=3
        )
        ax.add_patch(hdr_rect)

        # Header title
        ax.text(
            b['x'] + b['w'] / 2.0, b['y'] + b['h'] - hdr_h / 2.0,
            b['title'],
            ha='center', va='center',
            fontsize=7.4, fontweight='bold', color='white',
            zorder=4
        )

        # Content text
        body_y_start = b['y'] + b['h'] - hdr_h - 2.2
        line_spacing = 4.1
        for i, line in enumerate(b['lines']):
            if line.startswith('•'):
                ax.text(
                    b['x'] + 1.2, body_y_start - i * line_spacing,
                    line,
                    ha='left', va='top',
                    fontsize=6.0, color='#0F172A',
                    zorder=4
                )
            elif '──' in line:
                ax.text(
                    b['x'] + b['w'] / 2.0, body_y_start - i * line_spacing + 1.0,
                    '──────────────────────',
                    ha='center', va='top',
                    fontsize=4.8, color='#94A3B8',
                    zorder=4
                )
            else:
                ax.text(
                    b['x'] + 1.2, body_y_start - i * line_spacing,
                    line,
                    ha='left', va='top',
                    fontsize=5.9, color='#334155',
                    zorder=4
                )

    # Clean horizontal arrows in Row 1 (1 -> 2 -> 3 -> 4)
    y1_arrow = r1_y + bh / 2.0
    for i in range(3):
        arr = FancyArrowPatch(
            (xs[i] + bw + 0.6, y1_arrow),
            (xs[i+1] - 0.6, y1_arrow),
            arrowstyle='-|>',
            mutation_scale=10,
            color=c_arrow,
            lw=1.5,
            zorder=5
        )
        ax.add_patch(arr)

    # Clean horizontal arrows in Row 2 (5 -> 6 -> 7 -> 8)
    y2_arrow = r2_y + bh / 2.0
    for i in range(3):
        arr = FancyArrowPatch(
            (xs[i] + bw + 0.6, y2_arrow),
            (xs[i+1] - 0.6, y2_arrow),
            arrowstyle='-|>',
            mutation_scale=10,
            color=c_arrow,
            lw=1.5,
            zorder=5
        )
        ax.add_patch(arr)

    # Connecting routing between Row 1 and Row 2
    # Exit Box 4 at bottom center, drop to mid-gap (y=49.0), run left, drop to top of Box 5
    y_mid = (r1_y + r2_y + bh) / 2.0  # (55.5 + 42.5)/2 = 49.0
    x_box4 = xs[3] + bw / 2.0
    x_box5 = xs[0] + bw / 2.0

    # Draw stepped connecting line with rounded elbow
    route_path = Path([
        (x_box4, r1_y - 0.5),
        (x_box4, y_mid),
        (x_box5, y_mid),
        (x_box5, r2_y + bh + 0.5)
    ], [
        Path.MOVETO,
        Path.LINETO,
        Path.LINETO,
        Path.LINETO
    ])
    patch_route = PathPatch(
        route_path,
        edgecolor='#2563EB',
        facecolor='none',
        lw=1.5,
        linestyle='--',
        zorder=5
    )
    ax.add_patch(patch_route)

    # Arrow head pointing down into Box 5
    arr_down = FancyArrowPatch(
        (x_box5, y_mid),
        (x_box5, r2_y + bh + 0.6),
        arrowstyle='-|>',
        mutation_scale=10,
        color='#2563EB',
        lw=1.5,
        zorder=6
    )
    ax.add_patch(arr_down)

    # Label box on the transition routing segment
    ax.text(
        49.0, y_mid,
        'Disjoint Partitioning Gate (Zero Train–Test Template Leakage)',
        ha='center', va='center',
        fontsize=6.5, fontweight='bold', color='#1E40AF',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#EFF6FF', edgecolor='#93C5FD', lw=0.9),
        zorder=7
    )

    plt.tight_layout(pad=0.15)
    plt.savefig(output_path, dpi=300, facecolor='white', edgecolor='none')
    plt.close()
    print(f"Generated Figure 1: {output_path}")


if __name__ == '__main__':
    p1 = 'figures/fig1_study_design.png'
    create_study_design_figure(p1)
