"""Phase 4 - Devanagari Handwriting Studio (Gradio demo for LipiVAE).

    python app.py              # opens http://127.0.0.1:7860 in your browser
    python app.py --share      # also creates a temporary public link

Uses the trained models in checkpoints/ and the latent map in results/details/.
Tabs
    1. Generate   - pick a character, control thickness / slant / size with disentangled sliders
    2. Compare    - same slider on the baseline CVAE vs LipiVAE (entangled vs disentangled)
    3. Augment    - generate a style-diverse synthetic dataset for OCR training (ZIP download)
    4. Recognise  - draw or upload a character: OCR prediction + LipiVAE style read-out
    5. About      - benchmark results from Phase 3
"""
import argparse
import io
import json
import os
import tempfile
import time
import zipfile

import numpy as np
import torch
import gradio as gr
from PIL import Image
from scipy import ndimage

from lipivae.attributes import measure_batch, ATTRIBUTE_NAMES
from lipivae.data import CONSONANTS, DIGITS
from lipivae.utils import load_vae, load_judge

torch.set_grad_enabled(False)      # main thread; Gradio worker threads use @torch.no_grad() below
DEVICE = torch.device('cpu')
CKPT = 'checkpoints'
DETAILS = 'results/details'
SPAN = 3.0                         # slider range in latent units

# ------------------------------------------------------------------ class names (DHCD order)
ROMAN = ['ka', 'kha', 'ga', 'gha', 'nga', 'cha', 'chha', 'ja', 'jha', 'nya', 'Ta (taamatar)', 'Tha', 'Da', 'Dha',
         'Na', 'ta (tabala)', 'tha', 'da', 'dha', 'na', 'pa', 'pha', 'ba', 'bha', 'ma', 'ya', 'ra', 'la', 'va',
         'sha (motosaw)', 'Sha (petchiryakha)', 'sa (patalosaw)', 'ha', 'ksha', 'tra', 'gya']
GLYPHS = CONSONANTS + DIGITS
NAMES = [f'{g}  ({r})' for g, r in zip(CONSONANTS, ROMAN)] + [f'{g}  (digit {i})' for i, g in enumerate(DIGITS)]


def label_index(choice):
    return NAMES.index(choice) if choice in NAMES else 0


# ------------------------------------------------------------------ models
def _load(name):
    path = os.path.join(CKPT, f'{name}.pt')
    if not os.path.exists(path):
        return None, None
    model, ck = load_vae(path, DEVICE)
    lm = None
    det = os.path.join(DETAILS, f'{name}.json')
    if os.path.exists(det):
        lm = json.load(open(det, encoding='utf-8'))['latent_map']
    return model, lm


LIPI, LIPI_MAP = _load('betatcvae_b6')
CVAE, CVAE_MAP = _load('cvae')
if LIPI is None:
    raise SystemExit('checkpoints/betatcvae_b6.pt not found - run the Phase 3 training first (python run_all.py).')
JUDGE = load_judge(os.path.join(CKPT, 'judge.pt'), DEVICE)[0] if os.path.exists(os.path.join(CKPT, 'judge.pt')) else None
D = LIPI.latent_dim

# named style sliders: thickness, slant, size (size and width share a dimension in our model)
DEFAULT_MAP = {'thickness': {'dim': 0, 'sign': 1}, 'slant': {'dim': 2, 'sign': 1}, 'size': {'dim': 9, 'sign': 1}}
LM = LIPI_MAP or DEFAULT_MAP
NAMED = []                         # (label, dim, sign)
for attr, nice in [('thickness', 'Stroke thickness'), ('slant', 'Slant'), ('size', 'Size / width')]:
    d, s = LM[attr]['dim'], LM[attr]['sign']
    if d not in [n[1] for n in NAMED]:
        NAMED.append((f'{nice}  (z{d + 1})', d, s))
OTHER_DIMS = [j for j in range(D) if j not in [n[1] for n in NAMED]]


# ------------------------------------------------------------------ helpers
def to_pil(arr, size=224):
    """32x32 [0,1] ink-bright array -> dark ink on white paper, upscaled."""
    img = Image.fromarray(((1.0 - np.clip(arr, 0, 1)) * 255).astype(np.uint8))
    return img.resize((size, size), Image.BICUBIC)


def strip(imgs, size=96, gap=4):
    w = len(imgs) * (size + gap) - gap
    canvas = Image.new('L', (w, size), 255)
    for i, a in enumerate(imgs):
        canvas.paste(to_pil(a, size), (i * (size + gap), 0))
    return canvas


@torch.no_grad()
def decode(model, z, y):
    zt = torch.as_tensor(np.atleast_2d(z), dtype=torch.float32)
    yt = torch.full((zt.shape[0],), int(y), dtype=torch.long)
    return model.decode(zt, yt).numpy()[:, 0]


@torch.no_grad()
def ocr(arr):
    if JUDGE is None:
        return {}
    logits = JUDGE(torch.as_tensor(arr, dtype=torch.float32)[None, None])
    p = torch.softmax(logits, 1)[0].numpy()
    top = np.argsort(p)[::-1][:3]
    return {NAMES[i]: float(p[i]) for i in top}


def build_z(named_vals, other_vals):
    z = np.zeros(D, dtype=np.float32)
    for (lab, d, s), v in zip(NAMED, named_vals):
        z[d] = s * v
    for d, v in zip(OTHER_DIMS, other_vals):
        z[d] = v
    return z


# ------------------------------------------------------------------ tab 1: generate
def generate(char, *vals):
    named, other = vals[:len(NAMED)], vals[len(NAMED):]
    y = label_index(char)
    z = build_z(named, other)
    t = time.perf_counter()
    img = decode(LIPI, z, y)[0]
    ms = (time.perf_counter() - t) * 1000
    # 8 variations: same named style, random "other" style
    rng = np.random.RandomState(int(abs(z).sum() * 1000) % 2 ** 31)
    zs = np.repeat(z[None], 8, 0)
    zs[:, OTHER_DIMS] = rng.randn(8, len(OTHER_DIMS))
    var = decode(LIPI, zs, y)
    return to_pil(img), strip(list(var), 80), ocr(img), f'Generated in {ms:.1f} ms on CPU'


def random_style():
    return [float(np.clip(np.random.randn(), -SPAN, SPAN)) for _ in range(D)]


def reset_style():
    return [0.0] * D


# ------------------------------------------------------------------ tab 2: compare
def compare(char, attr):
    y = label_index(char)
    key = {'Stroke thickness': 'thickness', 'Slant': 'slant', 'Size': 'size'}[attr]
    vals = np.linspace(-SPAN, SPAN, 7)
    rows, report = [], []
    for name, model, lmap in [('Baseline CVAE', CVAE, CVAE_MAP), ('LipiVAE (β-TCVAE)', LIPI, LIPI_MAP)]:
        if model is None:
            continue
        lmap = lmap or DEFAULT_MAP
        d, s = lmap[key]['dim'], lmap[key]['sign']
        z = np.zeros((len(vals), model.latent_dim), dtype=np.float32)
        z[:, d] = s * vals
        imgs = decode(model, z, y)
        rows.append((name, d, imgs))
        a = measure_batch(imgs)
        change = np.abs(a[-1] - a[0])
        scale = np.array([1.0, 15.0, 0.25, 0.5])      # typical spread of each attribute
        rel = change / scale
        target = ATTRIBUTE_NAMES.index(key)
        side = [ATTRIBUTE_NAMES[k] for k in range(4) if k != target and k != (3 if key == 'size' else -1)]
        side_effect = np.mean([rel[ATTRIBUTE_NAMES.index(n)] for n in side])
        purity = rel[target] / (rel[target] + side_effect + 1e-8)
        report.append(f'| {name} | z{d + 1} | {rel[target]:.2f} | {side_effect:.2f} | {purity:.0%} |')
    out = [strip(list(r[2]), 88) for r in rows]
    while len(out) < 2:
        out.append(None)
    md = ('| Model | Slider | Change in **' + attr.lower() + '** | Change in other styles | Purity |\n'
          '|---|---|---|---|---|\n' + '\n'.join(report) +
          '\n\nPurity = share of the slider\'s effect that goes to the requested style (higher is better).')
    return out[0], out[1], md


# ------------------------------------------------------------------ tab 3: augment
def augment(chars, per_char, diversity, seed):
    if not chars:
        chars = NAMES
    rng = np.random.RandomState(int(seed))
    style_dims = [d for _, d, _ in NAMED]
    tmp = tempfile.mkdtemp()
    zpath = os.path.join(tmp, 'lipivae_synthetic_devanagari.zip')
    preview, t = [], time.perf_counter()
    total = 0
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as zf:
        for ch in chars:
            y = label_index(ch)
            z = rng.randn(int(per_char), D).astype(np.float32)
            z[:, style_dims] = rng.uniform(-diversity, diversity, (int(per_char), len(style_dims)))
            imgs = decode(LIPI, z, y)
            folder = f'class_{y:02d}_{ROMAN[y] if y < 36 else "digit_" + str(y - 36)}'.replace(' ', '_')
            for i, a in enumerate(imgs):
                buf = io.BytesIO()
                Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(buf, 'PNG')
                zf.writestr(f'{folder}/{i:04d}.png', buf.getvalue())
            total += len(imgs)
            if len(preview) < 6:
                preview.append(strip(list(imgs[:10]), 64))
    if preview:
        sheet = Image.new('L', (preview[0].width, len(preview) * 70 - 6), 255)
        for i, p in enumerate(preview):
            sheet.paste(p, (0, i * 70))
        preview = sheet
    else:
        preview = None
    secs = time.perf_counter() - t
    msg = (f'Generated **{total:,} images** for {len(chars)} character(s) in {secs:.1f} s '
           f'({total / max(secs, 1e-6):,.0f} images/s on CPU). Images are 32×32, white ink on black, '
           f'same format as the training data.')
    return zpath, preview, msg


# ------------------------------------------------------------------ tab 4: recognise
def preprocess_drawing(value):
    """Gradio Sketchpad / Image value -> 32x32 [0,1] ink-bright array (DHCD format)."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get('composite') if value.get('composite') is not None else value.get('background')
    arr = np.asarray(value)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[..., 3].astype(np.float32) / 255
        gray = arr[..., :3].mean(2) / 255
        ink = alpha * (1 - gray) if alpha.min() < 0.99 else 1 - gray
    else:
        gray = (arr.mean(2) if arr.ndim == 3 else arr).astype(np.float32) / 255
        # decide which colour is the paper from the CENTRE of the image (where the character is),
        # not the whole image: screenshots often have large dark borders around a white canvas
        h0, w0 = gray.shape
        centre = gray[h0 // 4:3 * h0 // 4, w0 // 4:3 * w0 // 4]
        ink = 1 - gray if np.median(centre) > 0.5 else gray
    mask = ink > 0.2
    # drop anything touching the image edge (canvas borders, screenshot frames, shadows):
    # a real character drawn on the canvas never touches the edge
    lab, n = ndimage.label(mask)
    if n:
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        keep = mask & ~np.isin(lab, edge[edge > 0])
        if keep.sum() >= 10:
            mask = keep
    ink = ink * mask
    if mask.sum() < 10:
        return None
    ys, xs = np.nonzero(mask)
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.float32)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    small = np.asarray(Image.fromarray((sq * 255).astype(np.uint8)).resize((28, 28), Image.LANCZOS)) / 255
    out = np.zeros((32, 32), np.float32)
    out[2:30, 2:30] = small
    return np.clip(out / max(out.max(), 1e-6), 0, 1)


@torch.no_grad()
def recognise(drawing, upload):
    x = preprocess_drawing(upload if upload is not None else drawing)
    if x is None:
        return None, None, {}, 'Draw or upload a single character first.'
    pred = ocr(x)
    y = label_index(max(pred, key=pred.get)) if pred else 0
    mu, _ = LIPI.encode(torch.as_tensor(x)[None, None], torch.tensor([y]))
    mu = mu[0].numpy()
    recon = decode(LIPI, mu, y)[0]
    style = '\n'.join(f'- **{lab.split("  ")[0]}**: {s * mu[d]:+.2f}' for lab, d, s in NAMED)
    msg = (f'LipiVAE read this handwriting\'s style as:\n{style}\n\n'
           f'(0 = average writer; ±2 = very unusual). Copy these values to the Generate tab to write '
           f'*other* characters in the same style.')
    return to_pil(x, 160), to_pil(recon, 160), pred, msg


# ------------------------------------------------------------------ tab 5: about
def about_md():
    parts = ['## LipiVAE: Disentangled Conditional β-TCVAE for Devanagari Handwriting\n'
             'KISHORE K · RA2612052010004 · CAC Assignment, Phase 4 demo\n\n'
             '**Problem.** Indic OCR lacks handwritten training data. A standard VAE can generate characters, '
             'but its latent space is *entangled*: one slider changes thickness, slant and size together.\n\n'
             '**Fix.** β-TCVAE splits the VAE\'s KL term and penalises only the **total correlation** between '
             'latent dimensions, so each slider controls one writing-style factor.\n']
    try:
        import pandas as pd
        m = pd.read_csv('results/metrics.csv')
        cols = {'label': 'Model', 'ssim': 'SSIM ↑', 'tc_gauss': 'Total corr. ↓', 'mig': 'MIG ↑',
                'class_consistency': 'Class consistency ↑', 'imgs_per_s_bs256': 'Images/s ↑'}
        m = m[[c for c in cols if c in m.columns]].rename(columns=cols)
        parts.append('### Phase 3 benchmark (test set)\n' + m.to_markdown(index=False, floatfmt='.3f'))
        o = pd.read_csv('results/ocr_results.csv')
        o = o[['config', 'accuracy_mean', 'f1_mean', 'accuracy_gain_pts']].rename(columns={
            'config': 'OCR training data', 'accuracy_mean': 'Accuracy', 'f1_mean': 'Macro F1',
            'accuracy_gain_pts': 'Gain (pts)'})
        parts.append('\n### Low-resource OCR (10% real data, mean of 3 seeds)\n' + o.to_markdown(index=False, floatfmt='.4f'))
    except Exception as e:      # results not available - demo still works
        parts.append(f'\n*(Benchmark tables unavailable: {e})*')
    return '\n'.join(parts)


# ------------------------------------------------------------------ UI
def build_ui():
    with gr.Blocks(title='LipiVAE – Devanagari Handwriting Studio') as demo:
        gr.Markdown('# ✍️ LipiVAE – Devanagari Handwriting Studio\n'
                    'Controllable synthetic handwriting for low-resource Indic OCR, powered by a '
                    'disentangled conditional β-TCVAE (runs on CPU).')

        with gr.Tab('1 · Generate'):
            with gr.Row():
                with gr.Column(scale=1):
                    char = gr.Dropdown(NAMES, value=NAMES[0], label='Character')
                    named_sl = [gr.Slider(-SPAN, SPAN, 0, step=0.1, label=lab) for lab, _, _ in NAMED]
                    with gr.Accordion('Other style dimensions (less interpretable)', open=False):
                        other_sl = [gr.Slider(-SPAN, SPAN, 0, step=0.1, label=f'z{d + 1}') for d in OTHER_DIMS]
                    with gr.Row():
                        b_rand = gr.Button('🎲 Random style')
                        b_reset = gr.Button('↺ Reset')
                with gr.Column(scale=1):
                    out_img = gr.Image(label='Generated character', type='pil', height=260)
                    out_ocr = gr.Label(label='OCR check (judge CNN)', num_top_classes=3)
                    out_time = gr.Markdown()
            out_var = gr.Image(label='8 variations with the same thickness / slant / size', type='pil')
            sliders = named_sl + other_sl
            inputs = [char] + sliders
            outs = [out_img, out_var, out_ocr, out_time]
            for comp in inputs:
                comp.change(generate, inputs, outs)
            b_rand.click(random_style, None, [named_sl[i] if i < len(named_sl) else other_sl[i - len(named_sl)]
                                              for i in range(D)])
            b_reset.click(reset_style, None, sliders)
            demo.load(generate, inputs, outs)

        with gr.Tab('2 · Compare: CVAE vs LipiVAE'):
            gr.Markdown('Move **one** style factor from −3 to +3 in each model. In the baseline the slider also '
                        'changes other styles (entangled); in LipiVAE it should mostly change only the chosen one.')
            with gr.Row():
                c_char = gr.Dropdown(NAMES, value=NAMES[0], label='Character')
                c_attr = gr.Radio(['Stroke thickness', 'Slant', 'Size'], value='Stroke thickness', label='Style factor')
                c_btn = gr.Button('Compare', variant='primary')
            c_cvae = gr.Image(label='Baseline CVAE (−3 → +3)', type='pil')
            c_lipi = gr.Image(label='LipiVAE β-TCVAE (−3 → +3)', type='pil')
            c_md = gr.Markdown()
            c_btn.click(compare, [c_char, c_attr], [c_cvae, c_lipi, c_md])

        with gr.Tab('3 · Augment OCR dataset'):
            gr.Markdown('Generate a labelled, style-diverse synthetic dataset to add to your OCR training data. '
                        'In Phase 3, adding LipiVAE samples raised low-resource OCR accuracy from 95.78% to 96.47%.')
            with gr.Row():
                a_chars = gr.Dropdown(NAMES, multiselect=True, label='Characters (leave empty for all 46)')
                a_n = gr.Slider(10, 500, 100, step=10, label='Images per character')
                a_div = gr.Slider(0.5, 3.0, 2.5, step=0.1, label='Style diversity (thickness / slant / size spread)')
                a_seed = gr.Number(0, label='Seed', precision=0)
            a_btn = gr.Button('Generate dataset', variant='primary')
            a_msg = gr.Markdown()
            a_file = gr.File(label='Download ZIP (one folder per character)')
            a_prev = gr.Image(label='Preview (first 10 samples of up to 6 characters)', type='pil')
            a_btn.click(augment, [a_chars, a_n, a_div, a_seed], [a_file, a_prev, a_msg])

        with gr.Tab('4 · Recognise & read style'):
            gr.Markdown('Draw one Devanagari character (or upload a photo of one). The OCR model recognises it and '
                        'LipiVAE reads its writing style and rebuilds it.')
            with gr.Row():
                r_draw = gr.Sketchpad(label='Draw here', type='numpy', height=320, width=320)
                r_up = gr.Image(label='…or upload an image', type='numpy', height=320)
            r_btn = gr.Button('Recognise', variant='primary')
            with gr.Row():
                r_in = gr.Image(label='Model input (32×32)', type='pil', height=180)
                r_rec = gr.Image(label='LipiVAE reconstruction', type='pil', height=180)
                r_lab = gr.Label(label='OCR prediction', num_top_classes=3)
            r_md = gr.Markdown()
            r_btn.click(recognise, [r_draw, r_up], [r_in, r_rec, r_lab, r_md])

        with gr.Tab('5 · About & results'):
            gr.Markdown(about_md())
    return demo


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--share', action='store_true', help='create a temporary public link')
    p.add_argument('--port', type=int, default=7860)
    args = p.parse_args()
    build_ui().launch(share=args.share, server_port=args.port, inbrowser=True)
