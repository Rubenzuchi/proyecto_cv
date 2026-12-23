# Paragraph-level Czech handwriting recognition: LoRA fine-tuning of Qwen3.5-0.8B

Computer vision course project. We fine-tune a compact vision-language model (**Qwen3.5-0.8B**) with **LoRA**
to transcribe whole **paragraphs of modern Czech handwriting**, and we measure the effect of the fine-tuning
(CER / WER, before vs. after) under four levels of synthetic image degradation.

**Authors:** Rubén Granados Ramírez, Pablo Bertos Mateos

## Task

Input: a photo of a handwritten paragraph (several lines of Czech text).
Output: the transcription as plain text. No line segmentation step is needed because the model reads the
whole paragraph.

Our original proposal used TrOCR on printed text lines. Following the instructor's feedback we switched to a
\~1B vision-language model fine-tuned with LoRA, at paragraph level, on handwriting.
The TrOCR attempt is kept in `legacy\_trocr/` for reference only.

## Main result

Held-out pages (36 paragraphs the model never saw in training), capped CER / WER in %, lower is better:

|Image quality|Capped CER before → after|WER before → after|
|-|-|-|
|Original|42.0 → 30.4|156.8 → 59.5|
|Easy|41.3 → 29.7|123.5 → 59.0|
|Medium|54.4 → 40.6|190.0 → 71.3|
|Hard|66.6 → 61.0|198.3 → 209.6|

Fine-tuning reduces the capped CER by about 11–14 points for original, easy and medium quality, but gives
little robustness at the hardest degradation level (the model then often invents or repeats text, hence the
WER above 100 %). With only 36 evaluation paragraphs, small differences are not conclusive.
**These numbers are not comparable with the instructor's benchmark table** (see *Limitations*).
Full details: [`report/report.pdf`](report/report.pdf) and [`results/summary.md`](results/summary.md).

## Repository layout

```
.
├── README.md
├── requirements.txt
├── src/                      # all code of the final solution
│   ├── data\_utils.py         # reads PAGE XML files and the manifest, builds the image-degradation levels
│   ├── split\_dataset.py      # splits the 161 paragraphs by page into train / val / heldout
│   ├── qwen.py               # loads the model, transcribes an image, computes CER / WER
│   ├── train.py              # LoRA training (keeps the best epoch on validation)
│   ├── evaluate\_model.py     # evaluation at four image-quality levels
│   ├── check\_testset.py      # checks the test files against the manifest checksums
│   ├── check\_data.py         # prints a few prepared samples
│   ├── transcribe\_one.py     # transcribes a single paragraph (original or fine-tuned model)
│   ├── demo.py               # small Gradio web demo
│   ├── prepare\_data.py       # builds paragraphs from other PAGE XML files or line lists (not used for the reported results)
│   └── experiments.py        # runs several training configurations (not used for the reported results)
├── data\_manifest/
│   └── test\_paragraphs.json  # list of the 161 test paragraphs with checksums (no images)
├── splits/                   # ids of the paragraphs in train / val / heldout
├── model/                    # the trained LoRA adapter is attached to the Releases page (qwen1_lora.zip); unzip it into model/qwen1_lora/
├── results/
│   ├── summary.md            # all result tables
│   ├── training\_log.txt      # console output of the training run
│   └── \*\_metrics.json        # raw metrics of the evaluation runs
├── report/                   # project report (LaTeX source and PDF)
└── legacy\_trocr/             # initial TrOCR attempt (unchanged), not used for the results
```

## Method in short

* **Model:** `Qwen/Qwen3.5-0.8B` (about 860 M parameters), prompted with: *"Transcribe the handwritten Czech
text in the image. Keep the line breaks. Output only the text."* Greedy decoding.
* **Fine-tuning:** LoRA (rank 8, alpha 16, dropout 0.05) on all linear layers, 6.67 M trainable parameters (0.78 %).
Loss only on the answer tokens. AdamW, learning rate 1e-4, batch size 1 with gradient accumulation of 8,
5 epochs, fp16 autocast, gradient checkpointing. In 50 % of the cases the training image is degraded
(easy or medium level). The epoch with the lowest validation capped CER is kept (epoch 3).
* **Data:** 161 paragraph crops of the Brno HWR test split prepared for the instructor's benchmark. No separate
training data was available to us, so we split these paragraphs **by page**: 109 train, 13 validation,
36 held-out paragraphs (158 usable paragraphs; 3 with empty reference lines or the character U+FFFD were
discarded). A page never appears in two groups.
* **Metrics:** CER and WER (computed with `jiwer`, line breaks treated as spaces), *capped CER* (errors of each
paragraph limited to the reference length) and median per-paragraph CER.
* **Degradation levels:** Gaussian blur (σ = 0 / 0.6 / 1.2 / 2.0 px), contrast factor (1 / 0.85 / 0.65 / 0.45)
and Gaussian noise (std 0 / 5 / 12 / 22) for original / easy / medium / hard.

## How to reproduce (Google Colab, T4 GPU)

The dataset images and XML files are **not included** in this repository (the licence of the data has not been
verified). You need the dataset folder with the `test/` folder (161 `.jpg` + `.xml` files) next to the manifest
`test\_paragraphs.json` (a copy of the manifest is in `data\_manifest/`).

```bash
git clone https://github.com/Rubenzuchi/proyecto\_cv.git
cd czech-htr-qwen-lora/src
pip install -r ../requirements.txt

# 1. (optional) check the test set against the manifest checksums -> "Correct: 161/161"
python check\_testset.py /path/to/test\_paragraphs.json

# 2. split the paragraphs by page -> data/train.jsonl, data/val.jsonl, data/heldout.jsonl
python split\_dataset.py /path/to/test\_paragraphs.json

# 3. evaluate the original model on the held-out pages (4 image-quality levels)
python evaluate\_model.py --data data/heldout.jsonl --output eval\_output/before\_heldout

# 4. fine-tune with LoRA (about 3 minutes per epoch on a T4)
python train.py --epochs 5 --output lora\_qwen

# 5. evaluate the fine-tuned model
python evaluate\_model.py --data data/heldout.jsonl --lora lora\_qwen --output eval\_output/after\_heldout
```

To skip the training and use the adapter included in the repository, replace `lora\_qwen` by `../model/qwen1\_lora`.
To try a single paragraph, or the web demo:

```bash
python transcribe\_one.py image.jpg paragraph.xml ../model/qwen1\_lora   # shows the correct text, the model output and the errors
python demo.py ../model/qwen1\_lora                                      # opens a web page where you can upload a photo
```

Each evaluation writes `metrics.json` and one `.txt` transcription per paragraph and quality level.
Evaluating 36 paragraphs at four quality levels took about 27 minutes on a T4 (use `--levels original` for a
quick test of about 5 minutes). The hardest level is slower because the model sometimes generates very long
outputs. Without the optional `flash-linear-attention` / `causal-conv1d` packages the library falls back to slower
reference kernels (this is only a warning).

Console messages and file names of the final scripts are in English. The training log in `results/` was produced
by an earlier version of the scripts with Spanish messages and the same logic (see `results/summary.md`).

## Limitations

* **Training data:** we had no independent training set, so we trained on part of the benchmark's test paragraphs
and evaluated on other pages of the same set. We do not know the writers, so the same writer may appear in
train and held-out pages.
* **Small evaluation set:** 36 held-out and 13 validation paragraphs; differences of one or two points are noise.
* **Not comparable with the instructor's benchmark:** our metrics are our own implementation (they approximate,
but are not identical to, the benchmark's fCER/fWER) and we evaluate on a subset.
* **Reference quality:** the reference transcriptions sometimes omit handwritten lines or contain fragments of
neighbouring lines, which affects every model.
* **Degradation levels** are synthetic and were defined by us without calibration; the blur is specified in
pixels, so it is relatively stronger on small crops. The hard level is almost illegible for humans.
* Only one training configuration was run (no hyper-parameter search).

## Use of AI tools

Parts of the code, of this README and of the report were written with the help of an AI assistant
(Claude, Anthropic). The experiments were launched and inspected by the
authors in Google Colab, and the reported numbers come from the logs of those runs.

## Acknowledgements and sources

* Dataset, paragraph test set and benchmark tool provided by the course instructor
([ocr\_benchmarking](https://github.com/michal-hradis/ocr_benchmarking)). The Brno HWR data are not
redistributed here.
* Model: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Libraries: Hugging Face Transformers,
PEFT, PyTorch, jiwer.
* E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.

