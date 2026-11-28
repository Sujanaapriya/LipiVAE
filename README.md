---
title: LipiVAE Devanagari Handwriting Studio
emoji: ✍️
colorFrom: gray
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# LipiVAE: Disentangled Conditional β-TCVAE for Controllable Devanagari Handwriting Generation to Augment Low-Resource Indic OCR

**KISHORE K · RA2612052010004 · CAC Assignment: Generative AI Architectures**

🔗 **Live demo:** https://huggingface.co/spaces/YOUR-HF-USERNAME/LipiVAE
📄 **Full report (Phases 1–4):** [`docs/LipiVAE_Complete_Report_Phases_1-4.docx`](docs/LipiVAE_Complete_Report_Phases_1-4.docx)

---

## 1. The assignment in one paragraph

*Pick one of the architectures (Transformer, GAN, VAE, Diffusion), study its working, assess its advantages and disadvantages, overcome one disadvantage, and use it in a real-world use case.*

**Use case:** OCR for handwritten Devanagari (Hindi and related languages) lacks labelled training data in varied writing styles.
**Architecture chosen:** the conditional **VAE**. It trains stably, generates fast on a CPU, and is the only one of the four with an encoder and a compact latent space.
**Disadvantage overcome:** an **entangled latent space**, where one latent dimension changes stroke thickness, slant and size together, so styles cannot be controlled.
**Fix:** a **conditional β-TCVAE**, which splits the KL term of the ELBO and up-weights only the **total correlation** between latent dimensions (β = 6), so that individual dimensions control individual writing styles.
**Result:** a CPU-friendly generator with sliders for **thickness (z1), slant (z3) and size (z10)**, whose synthetic data improves low-resource OCR accuracy. It is deployed as a web app.

## 2. The four phases

| Phase | Deliverable | Where |
|---|---|---|
| 1 · Comparative study | Transformer vs GAN vs VAE vs Diffusion on stability, quality, speed and latent interpretability | [`docs/Phase1_Comparative_Study_LipiVAE.docx`](docs/Phase1_Comparative_Study_LipiVAE.docx) |
| 2 · Bottleneck selection (proposal) | VAE chosen; 10 disadvantages analysed; entanglement → β-TCVAE | [`docs/Phase2_Proposal_LipiVAE.docx`](docs/Phase2_Proposal_LipiVAE.docx) |
| 3 · Implementation & benchmarking | Code in this repository, plus trained models, metrics and figures | `lipivae/`, `train.py`, `evaluate.py`, `ocr_experiment.py`, `results/`, [`docs/Phase3_Implementation_Benchmarking_LipiVAE.docx`](docs/Phase3_Implementation_Benchmarking_LipiVAE.docx) |
| 4 · Real-world deployment | Gradio app "Devanagari Handwriting Studio" | `app.py`, the live demo link above, [`docs/Phase4_User_Guide_LipiVAE.docx`](docs/Phase4_User_Guide_LipiVAE.docx) |

## 3. Key results (DHCD test set, 13,800 images; CPU training, 20 epochs, β = 6)

| Model | SSIM ↑ | Total corr. ↓ | MIG ↑ | Class consistency ↑ | OCR accuracy with its synthetic data ↑ | Images/s (CPU) ↑ |
|---|---|---|---|---|---|---|
| CVAE (baseline) | **0.810** | 0.098 | 0.043 | 73.3% | 95.72% | 5,126 |
| β-VAE | 0.743 | **0.027** | **0.089** | 87.3% | 96.46% | 7,668 |
| **β-TCVAE / LipiVAE** | 0.745 | 0.035 | 0.069 | **88.3%** | **96.47%** | **7,836** |

Low-resource OCR uses 10% of the real data (170 images per class) and averages 3 seeds. Real data alone gives **95.78%**.

* **Against the baseline**, LipiVAE has 65% lower total correlation and 58% higher MIG, 88% of its samples are recognisable (vs 73%), and its data raises OCR accuracy by +0.68 points, where the baseline's data does not help. Inference cost is unchanged.
* **Controllability in the app:** moving the thickness slider changes other styles 34% less than in the baseline (purity 72% → 78%).
* **Trade-offs, reported honestly:** slightly softer reconstructions (SSIM 0.745 vs 0.810); at β = 6 a plain β-VAE performs about as well.

<p align="center">
  <img src="results/figures/traversal_betatcvae_b6.png" width="48%" alt="LipiVAE latent traversals">
  <img src="results/figures/traversal_cvae.png" width="48%" alt="CVAE latent traversals"><br>
  <em>Latent traversals for क: LipiVAE (left) and the baseline CVAE (right). Each row moves one latent dimension from −3 to +3.</em>
</p>

Full tables: [`results/metrics.md`](results/metrics.md), [`results/ocr_results.md`](results/ocr_results.md). All figures are in [`results/figures/`](results/figures/).

## 4. Run the demo locally

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/LipiVAE.git
cd LipiVAE
pip install -r requirements.txt gradio
python app.py            # opens http://127.0.0.1:7860
```

The trained models are included in `checkpoints/`, so **no dataset or training is needed** to run the app.

| Tab | What it does |
|---|---|
| 1 · Generate | Pick any of the 46 characters; disentangled sliders for stroke thickness, slant and size; OCR check of the output |
| 2 · Compare | The same style slider on the baseline CVAE vs LipiVAE, with a measured purity score |
| 3 · Augment OCR dataset | Generates a labelled, style-diverse synthetic dataset and downloads it as a ZIP |
| 4 · Recognise & read style | Draw or upload a character: the OCR model recognises it, and LipiVAE reads its writing style |
| 5 · About & results | The benchmark tables |

## 5. Reproduce the experiments (Phase 3)

1. Download the [Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset) and unzip it to `data/DevanagariHandwrittenCharacterDataset/` (with `Train/` and `Test/` folders inside).
2. Run:

```bash
pip install -r requirements.txt gradio
python run_all.py          # judge CNN, CVAE, β-VAE, β-TCVAE, evaluation, OCR experiment
python run_all.py --sweep  # optional β sweep (β = 2, 4, 10)
```

On a laptop CPU this takes about 1 hour for training (3 models × 20 epochs) plus 2–10 hours for the OCR experiment (3 seeds); `python ocr_experiment.py --seeds 0` is a faster OCR-only run.

## 6. Repository structure

```
LipiVAE/
├── app.py               # Phase 4: Gradio "Devanagari Handwriting Studio"
├── lipivae/
│   ├── data.py          # DHCD loader and cache, Devanagari glyph names, low-resource subsets
│   ├── models.py        # ConditionalVAE (same network for all 3 models) and SmallCNN (OCR / judge)
│   ├── losses.py        # CVAE, β-VAE and β-TCVAE losses; MWS / MSS total-correlation estimator
│   ├── attributes.py    # measured style attributes: thickness, slant, size, width ratio
│   ├── metrics.py       # SSIM, PSNR, FID, TC, active units, MIG, correlation gap, latency
│   └── utils.py
├── train_judge.py       # judge CNN (FID features and class consistency)
├── train.py             # train one VAE: --model cvae | betavae | betatcvae
├── evaluate.py          # all metrics and figures
├── ocr_experiment.py    # low-resource OCR augmentation experiment
├── run_all.py           # full pipeline
├── checkpoints/         # trained models (CVAE, β-VAE, β-TCVAE, judge CNN)
├── results/             # metrics tables, OCR results, latent maps, figures, training histories
├── docs/                # Phase 1–4 reports and the complete report
└── requirements.txt
```

## 7. Method in brief

The KL term of the VAE objective decomposes as (Chen et al., 2018):

`E[KL(q(z|x) ‖ p(z))] = I(x; z) + KL(q(z) ‖ ∏ q(z_j)) + Σ_j KL(q(z_j) ‖ p(z_j))`

The three terms are the index-code mutual information, the **total correlation** and the dimension-wise KL. LipiVAE minimises
`BCE + I(x; z) + β · TC + Σ_j KL_j` with β = 6, where TC is estimated per minibatch with minibatch weighted sampling. Conditioning on the character label leaves the latent code free to describe **style only**.

## References

* R. T. Q. Chen et al., "Isolating Sources of Disentanglement in Variational Autoencoders," NeurIPS 2018.
* I. Higgins et al., "β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework," ICLR 2017.
* D. P. Kingma and M. Welling, "Auto-Encoding Variational Bayes," ICLR 2014.
* S. Acharya, A. K. Pant and P. K. Gyawali, "Deep Learning Based Large Scale Handwritten Devanagari Character Recognition," SKIMA 2015 (DHCD dataset).
