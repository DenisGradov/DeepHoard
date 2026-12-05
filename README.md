**English** | [Українська](README.uk.md)

# DeepHoard

DeepHoard finds given surnames in scanned Russian Orthodox parish registers (metrical books, 1780s–1920s,
pre-reform cursive, ruled tables, many scribes). You give it a list of surnames and a folder of microfilm frames;
it returns, for every surname, the frames ranked by how likely the surname is written there, with a crop of the
line and the place on it.

It is a search tool, not a transcription tool. Its output is a list of candidates to be checked by eye on the
image. It runs locally on one consumer GPU.

Repository: https://github.com/DenisGradov/DeepHoard

## Pipeline

1. **Line detection.** Whole frames (two pages side by side) are cut into two half-page panels (CLAHE, 4.5 %
   overlap, 1600 px wide). Text lines are found by the RF-DETR text-line model of the National Archives of Finland
   (`Kansallisarkisto/rfdetr-textline-textregion-detection-2xl`) through their `nafrec` package. Line boxes from
   any other segmenter can be given instead (`--boxes`).
2. **Keyword pass with a small CTC reader.** Every line is read once by `achimrabus/crnn-ctc-russian`
   (CRNN, about 11 M parameters, zero-shot). A keyword Viterbi pass over its per-frame posteriors scores every case
   form of every queried surname on every line (е/ѣ, и/і/ї, ф/ѳ folded, final ъ optional) and points at the best
   span. This pass is cheap, so many surnames can be searched at once.
3. **Verification by a large recogniser.** Only the best span is scored by "e10", a fine-tune of
   `Kansallisarkisto/cyrillic-large-handwritten` (a TrOCR-style vision encoder-decoder; DINOv2-large encoder,
   ruRoberta-large decoder): the log-likelihood of the surname's tokens at that place, with the small reader's own
   text left of the span as context.
4. **Hyphen-split words.** A surname begun at the end of one line and finished at the start of the next
   ("Симен-|ко") is searched by joining adjacent lines of the same cell; the split candidate competes with the
   single-line candidates and is verified on a stitched image.
5. **Page score.** A logistic over five features (CTC score of the best span, LLR of the recogniser, CTC score of
   that span, margin to the second-best line, surname length) gives the page score. Two thresholds are shipped:
   the score at which 5 % and 2 % of negative pairs fire on the test films.
6. **(v4) Record binding.** For films whose FamilySearch index is available on disk, the index records of each
   frame are bound to bands of lines: anchors are the stems of the given names, patronymics and surnames of the
   record and its date; a dynamic programme places the records in date order down the page. For a surname that a
   record of the frame carries, alternative written forms (other gender, more case endings, feminine to
   masculine) are scored only inside that record's band, on single lines and split over two lines. The page score
   becomes `max(v3 score, g(alt) - margin)` with margin 2. A second list ("list B") holds the hits whose span lies
   in the band of a record carrying the surname and whose given name / patronymic is found there. On two-page
   spreads a hit on the right page is labelled as the godparent / surety side.

Optional per-surname profiles add spellings and known false alarms ("traps": a candidate that a trap word fits
better is demoted).

## Results

Recall of true (page, surname) pairs at 2 % / 5 % false alarms on three held-out test films:
A = a familiar hand, 1890s; B = an early unseen hand, 1801–1810; D = an unseen village film, 1884.

| Method | A | B | D |
|---|---|---|---|
| Base open model, text match on a full transcription | 44 / 56 | 34 / 44 | not measured |
| e10 fine-tune, text match | 54 / 73 | 45 / 53 | 47 / 67 |
| v2: CTC reader locates, e10 verifies | 59 / 75 | 65 / 74 | 61 / 75 |
| v3: + hyphen-split words | ≈65 / 82.0 | ≈75 / 84.3 | 71.6 / 83.5 |
| v4: + record binding and in-band forms | ≈65 / 82.0 | ≈75 / 85.3 | 72.5 / 86.9 |

- The v4 gain on D, paired with v3: +0.9 [−0.6, +3.4] at 2 % and +3.4 [+1.5, +5.3] at 5 % (95 % intervals,
  frame bootstrap).
- D against negatives that are surnames absent from the parish (no namesake possible): v3 83.2 / 85.9,
  v4 86.6 / 89.4.
- On an independent, easier film not used for any choice the v4 gain is +1.1 at 5 % and −2.6 at 2 % (both
  intervals touch 0). `--alt-margin 3` is the conservative setting: on that film it loses nothing at 2 % and gains
  +0.3 at 5 %; on D it gains +0.5 / +1.8.
- The base-model row was measured earlier, with the first version of the test pairs; it is given for orientation.
- The logistic weights were fitted on test A, so A's numbers from v2 on are partly in-sample. The shipped
  thresholds are the means of the per-test thresholds of A, B and D.

## Speed

On one RTX 5080: about 0.7 s per frame for 18 surnames at once, i.e. about 12 minutes for a 1,000-frame film,
plus about 0.24 s per frame for line detection (0.12 s per half-page). For comparison, the earlier approach of
transcribing every line with the large recogniser took about 3.5 s per frame for the transcription alone.

The search is resumable per frame and surname: a stopped run continues where it stopped.

## Requirements

- An NVIDIA GPU with CUDA. The search refuses to start with less than about 4.5 GB of free video memory and caps
  its own share (`--max-frac`, default 0.45). The models in memory take about 8–12 GB during a scan.
- Apple Silicon (M1 or later) works too, through PyTorch's MPS backend: the device is a setting,
  `DEEPHOARD_DEVICE=gpu|cuda|mps|cpu` (see `deephoard/config.py`). The default `gpu` takes CUDA, else MPS, and stops
  with a message when there is neither: the CPU is used only when asked for (`DEEPHOARD_DEVICE=cpu`, slow).
  Install the plain PyPI torch wheels (no CUDA index). There is no free-memory guard and `--max-frac` is ignored on MPS: the models share system
  memory, so 16 GB of RAM or more is advised. On MPS the keyword Viterbi runs on the CPU (faster there: many tiny
  steps). Measured on an M1 Pro without the e10 recogniser: line detection about 0.55 s per half-page, CTC reader
  plus keyword pass about 1.6 s per frame for 4 surnames; e10 time comes on top.
- Python 3.12 (development was on Windows 11; the code has no Windows-only parts except the default venv paths).
- Two virtual environments:
  - the main one (`requirements.txt`): torch 2.11.0, torchvision 0.26.0 (CUDA 12.8 builds), transformers 5.23.0,
    tokenizers 0.23.3, safetensors 0.8.0, numpy 2.4.6, pillow 13.0.0, opencv-python 5.0.0.93;
  - the RF-DETR one (`requirements-rfdetr.txt`), only for line detection: nafrec 0.3.0, rfdetr 1.12.1,
    torch 2.11.0+cu128, torchvision 0.26.0+cu128. It is separate because nafrec and rfdetr pin their own
    dependency versions.

```
python -m venv .venv-htr
.venv-htr\Scripts\pip install torch==2.11.0 torchvision==0.26.0 --index-url <PyTorch CUDA 12.8 wheel index>
.venv-htr\Scripts\pip install -r requirements.txt

python -m venv .venv-rfdetr
.venv-rfdetr\Scripts\pip install torch==2.11.0 torchvision==0.26.0 --index-url <PyTorch CUDA 12.8 wheel index>
.venv-rfdetr\Scripts\pip install -r requirements-rfdetr.txt
```

(On Linux use `bin/` instead of `Scripts\`.) The search finds the RF-DETR python at `.venv-rfdetr` in the
repository, or at `DEEPHOARD_RFDETR_PYTHON`.

### Models

Model weights are not in this repository (the e10 recogniser alone is 2.4 GB, more than GitHub accepts). The CTC reader and the RF-DETR model are public (links in Credits). The e10 weights can be shared on request: the author sends them via Telegram; open an issue in this repository to get in touch. Expected places (each
can be changed by an environment variable, see `deephoard/config.py`):

| Model | Expected at | Size |
|---|---|---|
| CTC reader `achimrabus/crnn-ctc-russian` (`best_model.pt`, with its `idx2char` table) | `models/crnn_ctc_russian/best_model.pt` (`DEEPHOARD_CRNN`) | 43 MB |
| e10 recogniser, merged Hugging Face folder (`config.json`, `generation_config.json`, `model.safetensors`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`) | `models/e10/` (`DEEPHOARD_E10`) | 2.4 GB |
| RF-DETR text-line model (`checkpoint_best_total.pth`) | the Hugging Face cache, `models--Kansallisarkisto--rfdetr-textline-textregion-detection-2xl` (`DEEPHOARD_RFDETR_CKPT`) | 155 MB |

### Data shipped in the repository

- `data/weights_v3.json`: logistic weights, thresholds and the recall they gave on the test films.
- `data/bind_params.json`: record-binding parameters (tuned on a separate tuning film).
- `examples/`: a queries file, a scope file, a surname profile and a `books.json`, with neutral surnames.

## How to run

**With make (macOS, Linux).** `make` lists the targets. Typical use:

```
make setup models                                        # both environments, public models (e10 on request)
make search Q="Иванов Петров" PAGES=~/films/004001234/frames
make search QUERIES=my_surnames.txt PAGES=<panels> BOXES=<boxes.jsonl> NAME="My film" ARGS="--alt-margin 3"
make report Q=Иванов PAGES=~/films/004001234/frames     # rebuild reports only
make scan-list; make scan; make panel; make power LEVEL=half
```

Without `BOXES` the search runs line detection first. The film name is `NAME`, else the folder above `frames/`.
For CUDA on Linux, pass the PyTorch wheel index to setup: `make setup TORCH_INDEX=https://download.pytorch.org/whl/cu128`.

All commands are run from the repository folder with the main environment's python
(`.venv-htr\Scripts\python.exe -X utf8 ...`). `-X utf8` matters on Windows: surnames are in Cyrillic.

**One surname, a folder of whole frames** (cuts panels, runs RF-DETR, searches):

```
python -X utf8 -m deephoard.search --q Иванов --pages D:\films\004001234\frames --segmenter rfdetr --name 004001234
```

**A list of surnames**, panels and line boxes already made:

```
python -X utf8 -m deephoard.search --queries examples\queries.txt --pages <panels folder> --boxes <boxes.jsonl> --name "My film"
```

Line boxes format (one row per panel image): `{"image": "<frame>_L.jpg", "lines": [{"bbox": [x0, y0, x1, y1]}]}`.
Panels are named `<frame>_L.jpg` / `<frame>_R.jpg`; the frame name is the file stem of the film frame.

Other useful options: `--tag <name>` keeps a run in its own folder (use a new tag when you change options),
`--report-only` rebuilds the reports from saved runs, `--alt-margin 3` is the conservative v4 setting,
`--no-bind` gives v3 behaviour, `--no-split` turns off the hyphen-split search, `--books all` searches every film
listed in `books.json` (`DEEPHOARD_BOOKS`; see `examples/books.json`).

Output (in `output/`, or `DEEPHOARD_OUT` / `--out`): `<surname>.html` (line crops, best first), `<surname>.jsonl`
(ranked pages), `<surname>.listB.jsonl` (v4 list B), `summary.txt`, `index.html`, `runs/<film>.jsonl` (per-frame
results). The HTML reports are in Russian.

**FamilySearch index (v4).** DeepHoard does not download anything. If you have the index of a film, put it in
`fs_index/` (`DEEPHOARD_FS_INDEX`) as `<film number>.jsonl` (one record per line:
`{"date": [day, month, year], "persons": [[full name, role], ...], "ark": ...}`) plus `<film number>_arks.json`
(`{ark: frame name}`), or give each record a `"frame"` field instead. The film key must be the 9-digit film
number (`--name 004001234`). The file formats are described in `deephoard/fs_index.py`. Without an index the
search runs as v3.

**Profiles.** `profiles/<surname>.json` (`DEEPHOARD_PROFILES`), see `examples/profiles/Иванов.json`. After each run
`<surname>.suggested.json` lists frequent machine readings at the top hits that are not forms of the query: trap
candidates for a person to confirm.

**Whole-library scan.** A library folder (`DEEPHOARD_LIBRARY` or `--library`) holds `films/<film>/frames/*.jpg`,
`films/<film>/status.json` (`{"frames": {"done": n, "total": n}}`) and optionally `films.json`
(`[{"dgs": film number, "title": ..., "priority": ...}]`). Put the surnames in `scan_queries.txt` and, if a
surname should be searched only on some films, a `scan_scope.json` (see `examples/scan_scope.json`). Then:

```
python -X utf8 -m deephoard.scan_all --list    # what is done and what waits
python -X utf8 -m deephoard.scan_all           # scan film after film, highest priority first; waits for new films
python -X utf8 -m deephoard.scope <film>       # which surnames a film gets
```

**Panel and power regulator.** `python -X utf8 -m deephoard.scan_panel` writes `panel.html` into the library
folder and serves it at http://localhost:8768/ (127.0.0.1 only). It shows progress, speed and fresh hits; its
buttons (pause / quiet / half / maximum) set the power level that the running scan obeys after every frame:
`half` waits as long as each frame took, `low` four times as long, `pause` holds the scan without losing work
(the models stay in video memory). The level can also be set from the command line:
`python -m deephoard.power half`. The panel text is in Russian.

## How it was trained and evaluated

- **Labels.** No line was transcribed by hand. The training lines of e10 were machine readings in which the name
  words were corrected from the FamilySearch volunteer index of the same frame where a run of words matched an
  indexed person (11,527 lines from 16 films).
- **e10.** LoRA fine-tune of `Kansallisarkisto/cyrillic-large-handwritten` (first adapted on the
  YeniseiGovReports-HWR line dataset, which also made up a quarter of the batches), 6,000 steps, merged into full
  weights; character error rate 8.9 % on held-out lines of the same material.
- **Evaluation.** Frozen (page, surname) pairs on three test films that were not used for training: positives
  are the surnames the index gives for that frame; negatives are surnames of other records of the same film
  (ten per positive) and, as a second set, surnames from other parishes that do not occur in the film. Recall is
  read at the score thresholds where 2 % and 5 % of negatives fire; differences between methods are paired and
  their intervals come from a bootstrap over frames.
- **Later fine-tunes.** Full fine-tunes on 19 and then 46 more films (one per parish and decade) gave +4–5 points
  for plain text match but nothing inside the CTC-locate / e10-verify pipeline, so e10 is still used.
- The binding parameters were tuned on a separate film; the reading-order rule was chosen after looking at four
  films including the tests; the v4 margin was set, not tuned.

## What did not work

All measured on the same tests:

- beam search;
- column masks (restricting the search to table columns);
- a CTC head on the large recogniser's encoder;
- fine-tuning the small CTC reader (better alone, no gain after verification);
- training a separate verifier;
- LoRA variants (several in a row did not differ);
- extra surname forms on the whole page (other gender, more cases): recall at 2 % false alarms drops by 5–20
  points, because the same word is written for other people (namesakes, fathers, given names, patronymics);
- cohort or per-film score normalisation (at most +0.8);
- automatically mined trap words;
- exemplar matching against verified crops of the target word.

## Limitations

- All metrics are for people present in the FamilySearch index (principals and parents). Recall for godparents,
  sureties and witnesses, who are not indexed, is not measured.
- The v4 gain exists only on pages whose index lists the surname; it does not find pages beyond the index.
- Three test films and one tuning film are a small sample of hands, parishes and decades.
- A word identical to the surname but used as a given name or patronymic is a common false alarm.
- The output is candidates, not facts: every find has to be checked on the image.

## Credits

- National Archives of Finland (Kansallisarkisto): the base recogniser
  [cyrillic-large-handwritten](https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten), the text-line
  model [rfdetr-textline-textregion-detection-2xl](https://huggingface.co/Kansallisarkisto/rfdetr-textline-textregion-detection-2xl)
  and the [nafrec](https://github.com/Kansallisarkisto-AI/nafrec) pipeline (Apache-2.0).
- Achim Rabus: [crnn-ctc-russian](https://huggingface.co/achimrabus/crnn-ctc-russian) (Apache-2.0) and
  [polyscriptor](https://github.com/achimrabus/polyscriptor) (MIT), whose CRNN definition `deephoard/crnn_model.py`
  copies; the architecture is that of Puigcerver (2017).
- [RF-DETR](https://github.com/roboflow/rf-detr) by Roboflow (Apache 2.0).
- [Kraken](https://kraken.re) (Apache-2.0), the line segmenter of the earlier stages of the project.
- The YeniseiGovReports-HWR line dataset, used in fine-tuning.
- The [FamilySearch](https://www.familysearch.org) volunteer index, the source of all training labels and of the
  test truth.
- Myroslav Holyak ([vbhjckfd](https://github.com/vbhjckfd)): the Apple Silicon (MPS) port and the Makefile.
- Ideas were reviewed with several AI assistants during development.

## Licence

The code in this repository is released under the [Apache License 2.0](LICENSE); third-party notices are in
[NOTICE](NOTICE). Model weights are not part of the repository and keep their own licences; check each model card
before redistributing weights.
