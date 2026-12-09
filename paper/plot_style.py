"""Print styling for the camera-ready figures."""
import matplotlib as mpl

INK, MUTED = "#253846", "#52616A"

def use_style():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 9,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'text.color': INK,
        'axes.labelcolor': INK,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'axes.edgecolor': MUTED,
        'axes.linewidth': 0.55,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.axisbelow': True,
        'axes.unicode_minus': True,
        'legend.frameon': False,
        'savefig.dpi': 320,
        'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })
