"""Generate the 40M WSD scaling-law + blinded behavior figure and 1280x640 social preview."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CURVE = ROOT / 'docs/results/olmo-scores/scout-dedup-wsd-lr1.5e-5-cl2r015-g0-40M-curve.tsv'
BEHAV = ROOT / 'docs/results/olmo-scores/scout-dedup-wsd-lr1.5e-5-cl2r015-g0-40M-behavior-jev.tsv'
OUT_MAIN = ROOT / 'docs/results/olmo-wsd40m-scaling.png'
OUT_SOCIAL = ROOT / 'docs/assets/social_preview.png'
SLOP = ROOT / 'slop/plots'
SLOP.mkdir(parents=True, exist_ok=True)


def load_data():
    rows = list(csv.DictReader(CURVE.open(), delimiter='\t'))
    n = np.array([float(r['targets']) for r in rows])
    mix_kl = np.array([float(r['mix_kl']) for r in rows])
    mix_gap = np.array([float(r['mix_kl_gap']) * 100.0 for r in rows])
    wiki_gap = np.array([float(r['wiki_kl_gap']) * 100.0 for r in rows])
    hid_gap = np.array([float(r['wiki_hidden_gap']) * 100.0 for r in rows])
    dir_prog = np.array([float(r['direction_progress']) * 100.0 for r in rows])

    brows = {r['label']: r for r in csv.DictReader(BEHAV.open(), delimiter='\t')}
    labels = [f'{int(r["budget"]) // 10**6}M' for r in rows]
    behav_gap = np.array([float(brows[l]['plain_behavior_gap']) * 100.0 for l in labels])
    chat_behav_gap = np.array([float(brows[l]['chat_behavior_gap']) * 100.0 for l in labels])
    return n, mix_kl, mix_gap, wiki_gap, hid_gap, dir_prog, behav_gap, chat_behav_gap


def fit_curves(n, mix_kl, wiki_gap, hid_gap):
    nf = n[1:7]  # flat 1.5e-5 checkpoints: 4M..36M
    kl0 = 0.887623
    sl_m, ic_m = np.polyfit(np.log(nf), np.log(mix_kl[1:7]), 1)
    cool_m = float(mix_kl[6] - mix_kl[7])

    wiki_kl = 1.1550 * (1.0 - wiki_gap / 100.0)
    sl_w, ic_w = np.polyfit(np.log(nf), np.log(wiki_kl[1:7]), 1)
    cool_w = float(wiki_kl[6] - wiki_kl[7])

    sl_h, ic_h = np.polyfit(np.log2(nf / 1e6), hid_gap[1:7], 1)
    cool_h = float(hid_gap[7] - hid_gap[6])

    def pred_mix(x):
        return (1.0 - (np.exp(ic_m) * (x ** sl_m) - cool_m) / kl0) * 100.0

    def pred_wiki(x):
        return (1.0 - (np.exp(ic_w) * (x ** sl_w) - cool_w) / 1.1550) * 100.0

    def pred_hid(x):
        return ic_h + sl_h * np.log2(x / 1e6) + cool_h

    return pred_mix, pred_wiki, pred_hid


def assert_no_clip(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    for txt in fig.findobj(plt.Text):
        if not txt.get_visible() or not txt.get_text().strip():
            continue
        bb = txt.get_window_extent(renderer=r)
        if bb.x0 < fb.x0 - 2 or bb.x1 > fb.x1 + 2 or bb.y0 < fb.y0 - 2 or bb.y1 > fb.y1 + 2:
            raise AssertionError(f'Clipped text: {txt.get_text()!r} bbox={bb} fig={fb}')


def make_main_figure(n, mix_gap, wiki_gap, hid_gap, dir_prog, behav_gap, pred_mix, pred_wiki, pred_hid):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.edgecolor': '#444444',
        'axes.linewidth': 0.9,
    })
    fig, ax = plt.subplots(figsize=(10.4, 5.6), dpi=180)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    x_ext = np.geomspace(n[-1], 1e9, 120)

    # Reference line for Base (100%)
    ax.axhline(100, color='#555555', lw=1.0, ls='--', alpha=0.75, zorder=2)
    ax.text(2.05e6, 103.0, 'Base (100%)', color='#444444', fontsize=10.0, va='bottom')

    # Shaded extrapolation zone
    ax.axvspan(n[-1], 1.05e9, color='#f5f7f8', zorder=0)
    ax.axvline(n[-1], color='#bbbbbb', lw=0.9, ls='-', zorder=1)
    ax.text(4.3e7, 4.5, 'Power-law extrapolation (lower bound)', color='#666666', fontsize=9.5, style='italic')

    c_beh = '#7c2d8f'
    c_wiki = '#2b5978'
    c_mix = '#007f73'
    c_hid = '#b84a27'

    # Markers at log-spaced checkpoints (2M, 4M, 8M, 16M, 40M), plus 24M on behavior where relativity flips
    mark_idx = [0, 1, 2, 3, 7]
    mark_beh = [0, 1, 2, 3, 4, 7]

    # Behavior recovery (blinded Jev 1.13 v2 rubric on 11 plain prompts, measured 2M..40M)
    ax.plot(n, behav_gap, color=c_beh, lw=2.8, marker='D', ms=5.4, markevery=mark_beh, zorder=6)
    ax.annotate('Plain-text behavior (blinded Jev v2)\n96.6% @ 40M (49.8% Turing vs Base)',
                xy=(n[7], behav_gap[7]), xytext=(5.2e7, 84.5),
                fontsize=9.6, fontweight='bold', color=c_beh, va='center',
                arrowprops=dict(arrowstyle='->', color=c_beh, lw=1.2, shrinkA=3, shrinkB=5))

    # Measured KL, hidden, and weight direction curves (2M..40M)
    ax.plot(n, wiki_gap, color=c_wiki, lw=2.4, marker='o', ms=5.2, markevery=mark_idx, zorder=4)
    ax.plot(n, mix_gap, color=c_mix, lw=2.6, marker='s', ms=5.2, markevery=mark_idx, zorder=5)
    ax.plot(n, hid_gap, color=c_hid, lw=2.4, marker='^', ms=5.2, markevery=mark_idx, zorder=4)
    ax.plot(n, dir_prog, color='#666666', lw=2.0, zorder=4)

    # Dashed extrapolations (40M..1B)
    ax.plot(x_ext, pred_wiki(x_ext), color=c_wiki, lw=1.8, ls='--', alpha=0.85, zorder=3)
    ax.plot(x_ext, pred_mix(x_ext), color=c_mix, lw=2.0, ls='--', alpha=0.9, zorder=3)
    ax.plot(x_ext, pred_hid(x_ext), color=c_hid, lw=1.8, ls='--', alpha=0.85, zorder=3)

    # Highlight 200M mixed KL extrapolated point
    ax.scatter([2e8], [pred_mix(2e8)], color=c_mix, facecolor='white', edgecolor=c_mix, s=46, lw=1.8, zorder=6)
    ax.annotate('~60% at 200M (~$60)', xy=(2e8, pred_mix(2e8)), xytext=(1.3e8, 45.0),
                fontsize=9.6, fontweight='bold', color=c_mix,
                arrowprops=dict(arrowstyle='->', color=c_mix, lw=1.1, shrinkA=2, shrinkB=5))

    # Direct right-hand labels cleanly outside the 1B edge
    ax.text(1.12e9, pred_wiki(1e9) + 1.5, 'WikiText KL\n60.3% @ 40M', color=c_wiki, fontsize=10.0, fontweight='bold', va='bottom', clip_on=False)
    ax.text(1.12e9, pred_mix(1e9) - 2.0, 'Mixed Dolma KL\n56.1% @ 40M', color=c_mix, fontsize=10.0, fontweight='bold', va='top', clip_on=False)
    ax.text(1.12e9, pred_hid(1e9), 'Hidden states\n22.8% @ 40M', color=c_hid, fontsize=10.0, fontweight='bold', va='center', clip_on=False)
    ax.text(1.12e9, 2.0, 'Weights: +0.5% @ 40M', color='#666666', fontsize=9.5, va='bottom', clip_on=False)

    ax.set_xscale('log')
    ax.set_xlim(1.8e6, 1.05e9)
    ax.set_ylim(0, 111)
    ticks = [2e6, 4e6, 8e6, 16e6, 40e6, 100e6, 200e6, 500e6, 1e9]
    labels = ['2M\n$0.6', '4M\n$1.2', '8M\n$2.4', '16M\n$4.8', '40M\n$12', '100M\n$30', '200M\n$60', '500M\n$150', '1B\n$300']
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.minorticks_off()
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=10)
    ax.grid(axis='y', color='#e6e6e6', lw=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.set_xlabel('Clean Dolma 3 training tokens (and approx. H200 cost at $0.30 / 1M tokens)', fontsize=10.5, labelpad=8, color='#222222')
    ax.set_ylabel('Gap to Base closed (%)', fontsize=10.5, color='#222222')
    ax.set_title('Plain-text behavior nears Base (97% @ $12); KL, activations, and weights stay far',
                 fontsize=12.8, fontweight='bold', loc='left', pad=14, color='#111111')

    fig.subplots_adjust(left=0.08, right=0.80, top=0.89, bottom=0.17)
    assert_no_clip(fig)
    fig.savefig(OUT_MAIN, dpi=180)
    plt.close(fig)

    im = Image.open(OUT_MAIN)
    im.thumbnail((480, 480))
    im.save(SLOP / 'olmo-wsd40m-scaling.thumb.png')
    print(f'Saved {OUT_MAIN} ({Image.open(OUT_MAIN).size})')


def make_social_preview(n, mix_gap, hid_gap, dir_prog, behav_gap, pred_mix, pred_hid):
    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor('white')

    bar = fig.add_axes([0.0, 0.965, 1.0, 0.035])
    bar.set_facecolor('#006d77')
    bar.set_xticks([]); bar.set_yticks([])
    for s in bar.spines.values():
        s.set_visible(False)

    fig.text(0.05, 0.855, 'Recovering a base model from a chat model', fontsize=32, fontweight='bold', color='#111827')
    fig.text(0.05, 0.77, 'Behavior looks like Base (~$12); logprobs, activations & weights stay far', fontsize=20, fontweight='bold', color='#7c2d8f')

    ax = fig.add_axes([0.11, 0.14, 0.65, 0.56])
    ax.set_facecolor('white')

    x_ext = np.geomspace(n[-1], 1e9, 100)
    ax.axhline(100, color='#555555', lw=1.3, ls='--')
    ax.text(2.1e6, 103.0, 'Base (100%)', color='#444444', fontsize=13, va='bottom')

    ax.axvspan(n[-1], 1.05e9, color='#f3f6f7', zorder=0)
    ax.axvline(n[-1], color='#bbbbbb', lw=1.1)

    c_beh = '#7c2d8f'
    c_mix = '#006d77'
    c_hid = '#b84a27'
    mark_idx = [0, 1, 2, 3, 7]

    ax.plot(n, behav_gap, color=c_beh, lw=4.0, marker='D', ms=7.2, markevery=[0, 1, 2, 3, 4, 7], zorder=6)
    ax.plot(n, mix_gap, color=c_mix, lw=3.6, marker='o', ms=7.2, markevery=mark_idx, zorder=5)
    ax.plot(x_ext, pred_mix(x_ext), color=c_mix, lw=2.6, ls='--', alpha=0.85, zorder=4)

    ax.plot(n, hid_gap, color=c_hid, lw=3.4, marker='^', ms=7.2, markevery=mark_idx, zorder=5)
    ax.plot(x_ext, pred_hid(x_ext), color=c_hid, lw=2.5, ls='--', alpha=0.85, zorder=4)
    ax.plot(n, dir_prog, color='#666666', lw=2.4, zorder=4)
    ax.text(4.6e7, 5.0, 'power-law extrapolation', color='#666666', fontsize=12, style='italic')

    ax.annotate('Plain-text behavior\n(blinded judge): 97%', xy=(n[7], behav_gap[7]), xytext=(6.0e7, 82.0),
                color=c_beh, fontsize=13.5, fontweight='bold', va='center',
                arrowprops=dict(arrowstyle='->', color=c_beh, lw=1.6, shrinkA=3, shrinkB=6))

    ax.text(1.12e9, pred_mix(1e9), 'Next-token KL\n56% @ 40M ($12)\n~60% @ 200M ($60)',
            color=c_mix, fontsize=13.5, fontweight='bold', va='center', clip_on=False)
    ax.text(1.12e9, pred_hid(1e9) + 2.0, 'Hidden states\n23% @ 40M',
            color=c_hid, fontsize=13.5, fontweight='bold', va='center', clip_on=False)
    ax.text(1.12e9, 2.0, 'Weights: +0.5%',
            color='#666666', fontsize=12.5, fontweight='bold', va='bottom', clip_on=False)

    ax.set_xscale('log')
    ax.set_xlim(1.8e6, 1.05e9)
    ax.set_ylim(0, 113)
    ax.set_xticks([2e6, 8e6, 40e6, 200e6, 1e9])
    ax.set_xticklabels(['2M', '8M', '40M ($12)', '200M ($60)', '1B'], fontsize=13)
    ax.minorticks_off()
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(['0%', '50%', '100%'], fontsize=13)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel('Clean Dolma 3 tokens (OLMo 3 7B, H200 cost)', fontsize=13.5, labelpad=8, color='#222222')
    ax.set_ylabel('Gap to Base closed', fontsize=13.5, color='#222222')

    assert_no_clip(fig)
    fig.savefig(OUT_SOCIAL, dpi=100)
    plt.close(fig)

    im = Image.open(OUT_SOCIAL)
    assert im.size == (1280, 640), im.size
    im.thumbnail((320, 160))
    im.save(SLOP / 'social_preview.thumb.png')
    print(f'Saved {OUT_SOCIAL} ({Image.open(OUT_SOCIAL).size}, {OUT_SOCIAL.stat().st_size/1024:.1f} KiB)')


if __name__ == '__main__':
    n, mix_kl, mix_gap, wiki_gap, hid_gap, dir_prog, behav_gap, behav_win = load_data()
    pm, pw, ph = fit_curves(n, mix_kl, wiki_gap, hid_gap)
    make_main_figure(n, mix_gap, wiki_gap, hid_gap, dir_prog, behav_gap, pm, pw, ph)
    make_social_preview(n, mix_gap, hid_gap, dir_prog, behav_gap, pm, ph)
