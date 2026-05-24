# Two-Stage Fine-Tuning for Class-Imbalanced Text

Reproduction **and medical extension** of a *Neurocomputing* 2024 method for class-imbalanced text classification. Modernized to current PyTorch/Transformers and made **free** by swapping the paper's paid ChatGPT augmentation for an open LLM (Llama 3.1 via Groq).

**Key finding:** Two-stage fine-tuning with LLM augmentation beats reweighting and vanilla fine-tuning on minority-class F1. On medical adverse-drug-event detection it more than **doubled** recall vs vanilla (0.72 vs 0.32).

## Method
Compare three regimes on imbalanced data: **Vanilla** (plain fine-tune), **Reweighting** (LDAM + class weights), and **Two-stage + Augmentation** (warm up the head on an LLM-balanced set, then fine-tune).

## Results (mean of 5 seeds)

**SST-2 sentiment** (reproduction):

| Regime | Minority F1 | Micro F1 |
|---|---|---|
| Vanilla | 0.000 | 0.508 |
| Reweighting | 0.684 | 0.756 |
| **Two-stage + Aug** | **0.764** | **0.803** |

**Adverse Drug Event detection** (ADE Corpus v2, original extension):

| Regime | Minority F1 | Recall | Macro F1 |
|---|---|---|---|
| Vanilla | 0.409 | 0.321 | 0.643 |
| Reweighting | 0.740 | 0.639 | 0.829 |
| **Two-stage + Aug** | **0.777** | **0.717** | **0.851** |

## Run
1. Free Groq key → https://console.groq.com
2. Open a notebook in [Colab](https://colab.research.google.com): `colab_medical_ade_two_stage.ipynb` (medical) or `colab_two_stage_finetuning.ipynb` (SST-2)
3. **Runtime → GPU**, paste your key in the Config cell, **Run all**.

## Credit
ValizadehAslani et al., *Two-stage fine-tuning with ChatGPT data augmentation for learning class-imbalanced data*, Neurocomputing 592 (2024). ADE Corpus: Gurulingappa et al. (2012). Independent reproduction for learning purposes.
