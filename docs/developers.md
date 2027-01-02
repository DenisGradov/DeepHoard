**English** | [Українська](developers.uk.md) · [back to the README](../README.en.md)

# DeepHoard for developers

How the search works, what it scored on the tests, how to run it from the command line and how it was trained.
Search in Polish and Latin records (`--lang pl`): [languages.md](languages.md).

## Pipeline

1. **Line detection.** Whole frames (two pages side by side) are cut into two half-page panels (CLAHE, 4.5 %
   overlap, 1600 px wide). Text lines are found by the RF-DETR text-line model of the National Archives of Finland
   (`Kansallisarkisto/rfdetr-textline-textregion-detection-2xl`) through their `nafrec` package. Line boxes from
   any other segmenter can be given instead (`--boxes`).
2. **Keyword pass with a small CTC reader.** Every line is read once by `achimrabus/crnn-ctc-russian`
   (CRNN, about 11 M parameters, zero-shot). A keyword Viterbi pass over its per-frame posteriors scores every case
   form of every queried surname on every line (е/ѣ/є, и/і/ї, г/ґ, ф/ѳ folded, final ъ optional) and points at the best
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
   the score at which 5 % and 2 % of negative pairs fire on the test films. Every other place of the frame
   whose CTC score is at least -12, on another line or further along the same one (a line box often runs over two
   columns; the found frames are closed and the line is asked again, `repeats`), is verified and scored the same way (the margin is taken to the best line that
   is not a find) and kept as a find of its own: `more` in the run file, rows with `nth` and `mid` in
   `<surname>.jsonl`. A surname split over a line end can be one more find too. On a frame with four or more such
   lines and no find at the 2 % threshold they are left out: chance likenesses on a badly read page look like that.
   One kind stays (`thin_more`): a place on the line of the first find, at the 5 % threshold as the first find is,
   that the small reader reads within 1.0 of it. That is a short surname written in both columns of one line box.
   Check: `tools/check_same_line.py`. `--no-more` switches all of this off. Russian books only.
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
A = a familiar hand, 1890s; B = an early unseen hand, 1801-1810; D = an unseen village film, 1884.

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
  its own share (`--max-frac`, default 0.45). The models in memory take about 8-12 GB during a scan.
  A card with less than 5.5 GB needs 3 GB free: line detection then runs in half precision. If the memory of such
  a card still runs out, the program starts the book once more on the CPU, from the last saved page (`tools/check_small_card.py`).
  On CUDA one step of the keyword Viterbi is recorded as a CUDA graph and replayed for every frame of the line;
  `DEEPHOARD_NO_CUDA_GRAPH=1` turns this off (step by step, as before, slower).
- Apple Silicon (M1 or later) works too, through PyTorch's MPS backend (Intel Macs do not: PyTorch is no longer built for them): the device is a setting,
  `DEEPHOARD_DEVICE=gpu|cuda|mps|xpu|cpu` (see `deephoard/config.py`). The default `gpu` takes CUDA, else MPS, else Intel Arc, and stops
  with a message when there is none: the CPU is used only when asked for (`DEEPHOARD_DEVICE=cpu`, slow).
  On a CPU without bfloat16 instructions the e10 recogniser runs in float32 (about 5 times faster there, 1.2 GB more RAM);
  `python -m tools.check_model_dtype --time` shows the choice and times both formats.
  Install the plain PyPI torch wheels (no CUDA index). There is no free-memory guard and `--max-frac` is ignored on MPS: the models share system
  memory, so 16 GB of RAM or more is advised. On MPS the keyword Viterbi runs on the CPU (faster there: many tiny
  steps). Measured on an M1 Pro without the e10 recogniser: line detection about 0.55 s per half-page, CTC reader
  plus keyword pass about 1.6 s per frame for 4 surnames; e10 time comes on top.
- Intel Arc on Windows works through PyTorch's `xpu` device and its own wheels (index `https://download.pytorch.org/whl/xpu`).
  The program builds those environments beside the usual ones and tests them before they take over; `python -m
  tools.check_intel_arc` checks these rules without a card. Measured on one card only (Arc 140V, Core Ultra 7 258V):
  2.56 s per frame for 8 surnames against 42.3 s on the processor, before version 2.6.
- With the program's window the device is recommended by a speed test after the install (`deephoard/speed_test.py`: two
  encoder layers on made-up numbers, card against processor). The person's choice in the settings and
  `DEEPHOARD_DEVICE` go before it. The command line does not run the test.
- Python 3.12 (development was on Windows 11; the code runs on Windows, Linux and macOS alike).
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

Model weights are not in this repository (the e10 recogniser alone is 2.4 GB, more than GitHub accepts). The CTC reader and the RF-DETR model are public (links in Credits). The e10 weights are in the [`models-v1` release](https://github.com/DenisGradov/DeepHoard/releases/tag/models-v1): the app downloads them by itself on the first run.
To put them in place by hand instead: download every file of that release into `models/e10/`, drop the `e10-` prefix
from the names, and join the two parts of the big file: `copy /b model.safetensors.001+model.safetensors.002 model.safetensors`
(Windows) or `cat model.safetensors.00* > model.safetensors` (macOS, Linux). Expected places (each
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

How to install the application with a window is in the [README](../README.en.md#install). Here: how it works inside and how to use the command line.

The program opens in its own window: through Edge, Chrome or Chromium on Windows and Linux (when there is none,
as a page in the default browser, http://localhost:8770/, this machine only), through the system's WebKit on macOS.
Closing the window stops the program. On a machine without a screen (a server) it prints the address and how to
reach it through an SSH tunnel. The page answers only to the window the program opened (a key kept in the program's
folder), so another user of the same computer cannot use it. Tested on Windows 11, macOS (Apple Silicon) and Ubuntu 26.04. Inside:

- **first run:** one button creates both environments (Python 3.12 is fetched by `uv`), installs torch for the
  machine (CUDA wheels with an NVIDIA card, Intel's with an Arc on Windows, plain wheels on macOS, CPU wheels otherwise) and downloads the public
  models and the e10 recogniser: about 8 GB together. The e10 files are listed in `data/downloads.json` (made by
  `python -m deephoard.pack_model`, which also cuts the 2.4 GB file into parts under 2 GB that a GitHub release
  accepts); the app downloads the parts, joins them and checks the sha256;
- **uv is pinned:** to bump it, set the new version in `install.sh`, `install.ps1`, `tools/make_release.py` (`UV_VERSION`) and `deephoard/app.py` (`UV_PIP`), and copy the sha256 of each archive from the `.sha256` files of that uv release;
- **getting a book:** by the link of a file or category on Wikimedia Commons or Wikisource (a PDF is laid out
  into pages by the program), or a FamilySearch film by its address or number, with a choice of frames. For
  FamilySearch the person signs in in their own browser and copies the session value into the program (it never sees the password), frames
  come one by one with pauses. Closed frames of a film are skipped and listed under the book. When the site asks to wait
  (429), the whole FamilySearch queue is silent for at least as long as it asks and then goes on by itself, with longer
  pauses; after five waits in a row without a single frame it stops until the person presses Resume. The answer of the site
  is kept word for word in `output/app/fs_answers.jsonl`. When the session has expired, the films wait
  for a new one; a film closed whole stops. FamilySearch's terms do not allow
  automated downloading: the program warns about the risk to the account and does not start without consent.
  Books are kept in `output/books/`;
- **one list of books:** the surnames are typed once and apply to every book. A book is added with "Add books":
  a folder on the computer (images or PDFs; pages scanned one per frame are read whole), a Wikimedia link or a
  FamilySearch film. A downloaded book joins the search queue by itself. The queue can be dragged into another
  order, books stopped and resumed; a new surname is searched in finished books without repeating line detection.
  The page shows the stage, the time left and has the power buttons. The finds show while a book is still
  being read (`search.py --live`: `live.json`, `<surname>.live.jsonl`, `<surname>_live_crops/`, removed when the final
  report is written). All finds are written to `output/finds.csv`, with the marks and notes;
- **agent:** the Agent tab switches on an MCP server (HTTP, this machine only, the address carries a key). An
  agent sees the state, changes the surnames and the order, finds and adds books, removes them, reads the finds with
  their image files and marks a checked find as confirmed or false, with a note (`set_mark`).
  The interface language (Ukrainian, English or Dutch) is changed in the settings;
- **finds:** per surname, the ranked line crops with the place marked, and a link to the half-page image.

Everything a search writes is in `output/jobs/<id>/` (panels, line boxes, runs, reports, `log.txt`); the scans are
only read. Without a usable GPU the page says so and runs the search on the CPU (slow).
Code: `deephoard/app.py` (standard library only).

**Install everything from the command line, without the page.** `./start.sh --install` (Windows: `start.bat --install`)
creates both environments and downloads all models, printing the progress to the terminal. After that the search is
started with the commands below.

**Without a window, for an agent.** `./start.sh --no-browser --mcp` (Windows: `start.bat --no-browser --mcp`; with
make: `make mcp`) starts the program without a window, switches agent access on, as the button on the Agent tab does,
and prints the MCP address with the command that connects Claude Code:

```
claude mcp add --scope user --transport http deephoard http://localhost:8770/mcp/<key>
```

While it runs, every tool call of the agent is printed as one line: the time, the tool, its arguments and the error
if the call failed. Ctrl+C stops the program. If DeepHoard already runs, the command only prints the address of that
copy (access must be on in its Agent tab). Access stays on at later starts until it is switched off on the Agent
tab. The address is the key: whoever has it controls the program, so do not publish it.

**In Docker.** The same image as for the application (see the README) also runs the search itself:

```
docker build -t deephoard https://github.com/DenisGradov/DeepHoard.git
docker run --rm -v deephoard:/deephoard -v /path/to/scans:/scans -v /path/for/results:/out deephoard \
    search --q Иванов --pages /scans --segmenter rfdetr --name my_book --out /out
```

The first run installs the environments and the models into the volume `deephoard` (about 8 GB); later runs start at
once. Without an NVIDIA card in the container the search runs on the CPU; with one add `--gpus all`.
`docker run ... deephoard install` only installs.

**With make (macOS, Linux).** `make` lists the targets. Typical use:

```
make setup models                                        # both environments, public models (e10 is downloaded by the app)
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
`--no-bind` gives v3 behaviour, `--key <ascii>` names the run, panel and boxes files when the film name is not
plain ASCII, `--no-split` turns off the hyphen-split search, `--books all` searches every film
listed in `books.json` (`DEEPHOARD_BOOKS`; see `examples/books.json`).

Output (in `output/`, or `DEEPHOARD_OUT` / `--out`): `<surname>.html` (line crops, best first), `<surname>.jsonl`
(ranked pages), `<surname>.listB.jsonl` (v4 list B), `summary.txt`, `index.html`, `runs/<film>.jsonl` (per-frame
results). The HTML reports are in English.

**FamilySearch index (v4).** The program does not download indexes. If you have the index of a film, put it in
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
`python -m deephoard.power half`. The panel text is in English.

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
- **Later fine-tunes.** Full fine-tunes on 19 and then 46 more films (one per parish and decade) gave +4-5 points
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
- extra surname forms on the whole page (other gender, more cases): recall at 2 % false alarms drops by 5-20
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
