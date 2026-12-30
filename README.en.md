[Українська](README.md) | **English**

<h1 align="center"><img src="deephoard/logo.png" alt="DeepHoard" width="460"></h1>

**DeepHoard finds the surnames of your ancestors in scans of handwritten parish registers.** You type the surnames and
add the books; the program reads thousands of pages by itself and shows the lines where a surname is probably
written. Everything runs on your own computer, free of charge, with no cloud and no sign-up.

<table align="center"><tr>
<td align="center" width="50%"><a href="https://youtu.be/8ldnQvNm3Kw"><img src="docs/video1.uk.png" alt="Video: how I search for my family" width="300"></a><br>
<b><a href="https://youtu.be/8ldnQvNm3Kw">Why: how I search for my family</a></b><br>3 min 44 s, in Ukrainian</td>
<td align="center" width="50%"><a href="https://youtu.be/xLGW7Pam_GU"><img src="docs/video2.uk.png" alt="Video: how to install DeepHoard 2.0" width="300"></a><br>
<b><a href="https://youtu.be/xLGW7Pam_GU">How to install and use it</a></b><br>6 min 37 s, in Ukrainian, Windows and Mac</td>
</tr></table>

<p align="center"><img src="docs/home.en.png" alt="The main screen of DeepHoard" width="49%"> <img src="docs/finds.en.png" alt="Finds" width="49%"></p>

No programming is needed: the program installs with one line or one archive and opens as an ordinary window. And if
you have an AI agent (Claude, Codex and others), you can hand the whole job to it.

**New: the web version.** You can try the search without installing anything, right in the browser:
**[deephoard.org](https://deephoard.org/en/)**. More: [Web version](#web-version).

## Contents

**For everyone**

- [What it can do](#what-it-can-do)
- [Web version](#web-version)
- [Install](#install)
  - [Windows](#windows)
  - [Mac with an Apple chip](#mac-with-an-apple-chip)
  - [Linux](#linux)
  - [Docker](#docker)
  - [What the computer needs](#what-the-computer-needs)
- [How to use it](#how-to-use-it)
- [With an AI agent](#with-an-ai-agent)
- [How far to trust it](#how-far-to-trust-it)
- [Safety and privacy](#safety-and-privacy)

**For developers**

- [How the search works](#how-the-search-works)
- [Test results](#test-results)
- [Speed](#speed)
- [Command line](#command-line)
- [Polish and Latin records](#polish-and-latin-records)
- [Full documentation](docs/developers.md)

## What it can do

- Reads pre-reform cursive in parish registers of the 1780s-1920s (Russian-language records of Orthodox parishes).
- Reads Polish and Latin books in [a tab of their own](#polish-and-latin-records).
- Looks for many surnames at once, in every grammatical case and in the feminine form.
- Takes books from a folder on the computer (images or PDF), from Wikimedia Commons by a link, or from a FamilySearch film.
- Shows the crop of the line with the place marked, opens the whole page and the original on its site. It shows
  every find of a surname on a page, also two on one line.
- A find can be confirmed or marked false, with a note.
- Remembers where it stopped: you can switch the computer off and go on later.
- Keeps all finds in a table that opens in Excel, with your marks and notes.
- Surnames can be changed at any time: a new surname is looked for in the books already read too, or only in new
  ones, as you choose; a surname can be switched off for a single book. "New search" saves the current surnames with their
  books in the left menu and opens a clean Home page: you can return to every search, the finds stay.
- "Check folders" finds new books in the folders you added before and reads only those.
- Shows its version, tells you about a new one and updates with one button.
- Languages: Ukrainian, English, Dutch.

It is a search, not a transcription: a find is a candidate that has to be checked by eye on the image.

## Web version

On **[deephoard.org](https://deephoard.org/en/)** the same search runs in a browser tab: nothing to install. Type
the surnames, choose a folder of scans and press "Start the search".

- It needs a recent Chrome or Edge on a computer with a graphics card (WebGPU). It does not work on a phone.
- Before the first search the browser downloads the models once: 2.0 GB in the exact set or 0.8 GB in the compact one.
- The scans, the surnames and the finds stay on your computer: the site does not receive them.
- The finds can be saved as a table.

The web version is simplified. It reads only a folder of images (JPEG, PNG, WebP) and is slower than the program.
PDF files, books by link from Wikimedia Commons, FamilySearch films and a queue of many books are in the program only.

## Install

Nothing has to be installed beforehand: no Python, no git. On the first start the program downloads everything it
needs by itself, about 8 GB: this usually takes 15-50 minutes.

### Windows

Windows 10 or 11.

1. Download the archive: **[DeepHoard-windows.zip](https://github.com/DenisGradov/DeepHoard/releases/latest/download/DeepHoard-windows.zip)**.
2. Unpack it: right-click the file, "Extract All". Put the folder where there are 12 GB of free space.
3. In the unpacked folder double-click **DeepHoard**.
4. If Windows shows a blue "Windows protected your PC" window, press "More info", then "Run anyway".
5. In the program's window press "Install" and wait until it ends.

From then on the **DeepHoard** icon on the desktop opens the program. To update: in the program,
Settings → Check for updates → Update (nothing updates by itself; what changed is in
[CHANGELOG.md](CHANGELOG.md)). If your version has no such button yet (2.0): download
[update.bat](https://github.com/DenisGradov/DeepHoard/raw/main/update.bat) and double-click it. It finds the
program folder and updates it; your books, finds and models stay.

### Mac with an Apple chip

A Mac with an M1 chip or newer (Apple menu, "About This Mac": the "Chip" line says Apple). For a Mac with an Intel
chip see [Docker](#docker).

1. Open the Terminal app: press Cmd+Space, type `Terminal` and press Enter.
2. Copy this line, paste it into Terminal (Cmd+V) and press Enter:

   ```
   curl -fsSL https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/install.sh | sh
   ```

3. The program is downloaded into the `DeepHoard` folder in your home folder and opens by itself.
4. In the program's window press "Install" and wait until it ends.

From then on **DeepHoard** in Launchpad or in the Applications folder opens the program. To update: the same line
again; the downloaded models and your searches stay. Or in the program: Settings → Update.

### Linux

Tested on Ubuntu. `curl` is needed (on Ubuntu: `sudo apt install curl`).

1. Open a terminal (Ctrl+Alt+T).
2. Copy this line, paste it (Ctrl+Shift+V) and press Enter:

   ```
   curl -fsSL https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/install.sh | sh
   ```

3. The program is downloaded into `~/DeepHoard` and opens by itself. Press "Install" in its window.

From then on **DeepHoard** in the applications menu, or the command `~/DeepHoard/start.sh`, opens the program. To
update: the same line again. On a server without a screen the program prints an address with a key and explains how
to open it from your own computer. How to rent a server with a graphics card and work on it, step by step:
[docs/server.md](docs/server.md).

### Docker

For a Mac with an Intel chip, for servers, and for those who prefer it.

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (on Linux: the `docker.io` package) and
   start it.
2. Open a terminal and run two commands. In the second one replace `/path/to/your/scans` with the folder of your scans:

   ```
   docker build -t deephoard https://github.com/DenisGradov/DeepHoard.git
   ```

   ```
   docker run --rm -it -p 127.0.0.1:8770:8770 -v deephoard:/deephoard -v /path/to/your/scans:/scans deephoard
   ```

3. The program prints an address that begins with `http://localhost:8770/`. Open it in your browser.
4. Press "Install" on the page. Add your scans as the folder `/scans`.

To stop: Ctrl+C in the terminal. To start again: the second command. The models and the results live in the volume
`deephoard` and survive an update. In a container the search runs on the processor; with an NVIDIA card on Linux add
`--gpus all`.

### What the computer needs

- 12 GB of free disk space and an internet connection for the first start.
- 8 GB of RAM or more.
- Best: an NVIDIA graphics card (8 GB of memory or more; 4 GB can be enough too) or a Mac with an Apple chip and 16 GB of memory. A page is
  read in about a second.
- An Intel Arc graphics card on Windows makes the search faster too: 1-2 seconds per page. Tested on one laptop (Arc 140V,
  32 GB of RAM). If the version for this card does not work, the program installs the normal one.
- Without such a card the program works too, on the processor, but slowly: 10-20 seconds per page.

You do not have to choose. After the install the program checks which is faster on your computer, the graphics card or
the processor, and searches on the faster one. The choice can be changed in the settings ("Search runs on"). If an
NVIDIA card has less than 4 GB of memory, or a 4 GB card runs out of it, the program switches to the processor by itself.

## How to use it

1. Type the surnames into "Who are we looking for?" (in Cyrillic, in the masculine form). Polish and
   Latin books have [a tab of their own](#polish-and-latin-records).
2. Press "Add books" and choose the source: a folder on the computer, a Wikimedia Commons link or a FamilySearch film.
3. Wait: the program shows the stage and the time left. You can pause it or lower the load.
4. Open "Finds" and check every one of them on the image. They appear while the handwriting is being read, there is no
   need to wait for the end of the book.
5. The "⋯" button in the line of a book: which surnames it is searched for, when it was read, deleting its scans.

About FamilySearch: its terms forbid automated downloading. The program warns about the risk for the account and
does not start without your consent; it never sees your password.

## With an AI agent

An agent (Claude Code, Codex and others) can do everything for you: find books on Wikimedia Commons, add them, change
the surnames, watch the search and go through the finds.

1. Open the "Agent" tab in the program and switch the access on.
2. Copy the ready text and paste it to the agent.
3. Tell the agent whom to look for and where.

Technically it is an MCP server that answers only on this computer, at an address that holds a key.

## How far to trust it

On the test books the program finds about three quarters of the surnames that are really there, while being wrong on
every twentieth page where the surname is absent. The most frequent mistake is a word spelled the same but used as a
given name or a patronymic. So the result is a list of places worth looking at, not a finished family tree. Exact
numbers, the method and the limitations: [the page for developers](docs/developers.md#results).

## Safety and privacy

- The scans, the surnames and the finds never leave your computer. The internet is needed only to download the models
  and the books.
- Once a day the program asks GitHub whether a new version is out (one request, none of your data). To switch it
  off: the environment variable `DEEPHOARD_NO_UPDATE_CHECK=1`. It installs nothing by itself.
- The page of the program answers only to the window the program itself opened.
- The code is open; the models are checked against their checksums.

## For developers

Everything below is about the search itself: it can be run without the window, built into your own scripts and
verified. The full version with every option: [docs/developers.md](docs/developers.md).

### How the search works

The program does not transcribe the whole page: it scores how likely it is that a given surname is written at a
particular place of a particular line.

1. **Lines.** A spread is cut into two pages; the lines are found by the RF-DETR model of the National Archives of
   Finland.
2. **The fast reader.** Every line is read once by a small model (a CRNN with CTC, 11M parameters). A Viterbi pass
   over its per-frame posteriors scores every case form of every surname on every line (е/ѣ/є, и/і/ї, г/ґ, ф/ѳ are
   treated as one) and points at the best span. This is cheap, so there can be many surnames.
3. **Verification by the large model.** Only the best span is scored by "e10", a fine-tuned version of
   `Kansallisarkisto/cyrillic-large-handwritten` (DINOv2-large encoder, ruRoberta-large decoder): the log-likelihood
   of the letters of the surname at exactly that place.
4. **Hyphenation.** A surname broken between two lines ("Симен-|ко") is looked for on neighbouring lines joined
   together.
5. **The page score.** A logistic regression over five features (the fast reader's score, the large model's score,
   the margin over the second-best line, the length of the surname) gives one number. Two thresholds are shipped:
   "sure" is the score at which 2 % of false pairs fire on the tests, "maybe" is 5 %. Other lines of the same page
   where the fast reader also sees the surname (up to four) are scored by the large model in the same way, and each
   becomes a find of its own.

### Test results

Recall of true (page, surname) pairs at 2 % / 5 % false alarms on three held-out test films:
A = a familiar hand, 1890s; B = an early unseen hand, 1801-1810; D = an unseen village film, 1884.

| Method | A | B | D |
|---|---|---|---|
| Base open model, text match on a full transcription | 44 / 56 | 34 / 44 | not measured |
| e10 fine-tune, text match | 54 / 73 | 45 / 53 | 47 / 67 |
| v2: CTC reader locates, e10 verifies | 59 / 75 | 65 / 74 | 61 / 75 |
| v3: + hyphen-split words | ≈65 / 82.0 | ≈75 / 84.3 | 71.6 / 83.5 |
| v4: + record binding and in-band forms | ≈65 / 82.0 | ≈75 / 85.3 | 72.5 / 86.9 |

How it was measured, the confidence intervals and the caveats: [docs/developers.md](docs/developers.md#results).

### Speed

On one RTX 5080: about 0.7 s per frame for 18 surnames at once plus 0.24 s for finding the lines, that is about
15 minutes for a film of 1000 frames. On an Apple M1 Pro: a few seconds per frame. On an Intel Arc 140V: about
2.6 s per frame for 8 surnames. On a CPU: 20-40 seconds per frame (a frame is two pages). The search resumes from where it stopped.

### Command line

Install everything without the window and look for one surname in a folder of scans:

```
git clone https://github.com/DenisGradov/DeepHoard.git
cd DeepHoard
./start.sh --install
.venv-htr/bin/python -X utf8 -m deephoard.search --q Иванов --pages /path/to/scans --segmenter rfdetr --name my_book
```

To search for other surnames in the same scans (`--lang ru`), add
`--scan-index output/index --out output/first` to the command above. On the next run keep the
same `--scan-index`, change `--q` and give a fresh directory, e.g. `--out output/second`.
The index reuses RF-DETR boxes and CRNN scores. The e10 verifier still runs for each query.
Use a trusted local directory. The index can be large and contain manuscript data.
You can delete it after use. This option does not support `--tag` or `--report-only`.

On Windows: `start.bat --install` and `.venv-htr\Scripts\python.exe`. Without an NVIDIA or Intel Arc card or an Apple chip the
command-line search does not start by itself: set the variable `DEEPHOARD_DEVICE=cpu` first (slow; in Windows: `set DEEPHOARD_DEVICE=cpu`, on Mac and Linux: `export DEEPHOARD_DEVICE=cpu`). The same in Docker, with nothing installed on
the computer:

```
docker run --rm -v deephoard:/deephoard -v /path/to/scans:/scans -v /path/for/results:/out deephoard search --q Иванов --pages /scans --segmenter rfdetr --name my_book --out /out
```

The output: `<surname>.html` (line crops, best first), `<surname>.jsonl` (ranked pages), `summary.txt`. A list of
surnames from a file, your own line segmenter, `make`, scanning a whole library, the model weights and where to get
them by hand, how it was trained and what did not work: [docs/developers.md](docs/developers.md).

### Polish and Latin records

Parish books and documents of Galicia, Bukovina and the rest of Austria-Hungary are often written in Polish or
Latin. For them there is `--lang pl` (Polish and Latin cursive): the same search, with another small reader and a
Polish large recogniser. In the program it is a tab of its own, "Polish and Latin". It is made for Windows, Linux
and a Mac with an Apple chip, without Docker; this version is tested on Windows only. What runs where, setup,
models and test results: [docs/languages.md](docs/languages.md).

## Author

Denys Gradov, [Telegram](https://t.me/Stenford). Questions, bugs, wishes: there or in
[Issues](https://github.com/DenisGradov/DeepHoard/issues). If something does not work, press "Log" in the program and
send that text.

## Credits

- National Archives of Finland (Kansallisarkisto): the base recogniser
  [cyrillic-large-handwritten](https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten), the text-line
  model [rfdetr-textline-textregion-detection-2xl](https://huggingface.co/Kansallisarkisto/rfdetr-textline-textregion-detection-2xl)
  and the [nafrec](https://github.com/Kansallisarkisto-AI/nafrec) pipeline (Apache-2.0).
- Achim Rabus: [crnn-ctc-russian](https://huggingface.co/achimrabus/crnn-ctc-russian) (Apache-2.0) and
  [polyscriptor](https://github.com/achimrabus/polyscriptor) (MIT), whose CRNN definition `deephoard/crnn_model.py`
  copies; the architecture is that of Puigcerver (2017).
- [RF-DETR](https://github.com/roboflow/rf-detr) by Roboflow (Apache 2.0).
- [Kraken](https://kraken.re) (Apache-2.0), the line segmenter of the earlier stages of the project;
  `deephoard/latin_net.py` rebuilds its recognition network for `--lang pl`.
- Alix Chagué: the Kraken model [McCATMuS](https://doi.org/10.5281/zenodo.13788177) for Latin-script writing of the
  16th-21st century (CC BY 4.0).
- [meldynamics](https://huggingface.co/meldynamics/polish-metrical-htr-experimental): the Polish parish-register
  reading model (Apache-2.0).
- [slawa188](https://huggingface.co/slawa188/trocr-polish-latin-cursive-galicia-lora): the fine-tuning of that model on
  Galician documents (Apache-2.0).
- The YeniseiGovReports-HWR line dataset, used in fine-tuning.
- The [FamilySearch](https://www.familysearch.org) volunteer index, the source of all training labels and of the
  test truth.
- Myroslav Holyak ([vbhjckfd](https://github.com/vbhjckfd)): the Apple Silicon (MPS) port, the Makefile, the start
  without a window for an agent.
- Kostiantyn Shchypanov ([sh_kostya_v](https://www.threads.com/@sh_kostya_v)): the saved searches in the left
  menu, marks and notes on finds, paging through sheets, names for searches (ideas and code); the ideas of New
  search and of the Check folders button.
- [petro-kiuppier](https://github.com/petro-kiuppier): found and fixed the FamilySearch download failure (error 302);
  a faster search on the graphics card, fast All finds and table of finds, protection from running out of card memory and
  disk space; skipping closed FamilySearch frames, downloads from FamilySearch and Wikimedia Commons at the same time,
  the box around a find on the page, marks for AI agents.
- Vladyslav Zakharchenko ([vzakh](https://github.com/vzakh)): NVIDIA cards with 4 GB of memory, a faster search on the
  processor, the search on Intel Arc graphics cards.
- Dariia Vozna ([dariia_vozna](https://www.threads.com/@dariia_vozna)): the patch that the surnames for a single
  book grew from.
- Oleksandr Datsko ([asdat](https://github.com/asdat)): searching the same scans for new surnames without reading the
  lines again (`--scan-index`).
- [kshchuk](https://github.com/kshchuk): search in Polish and Latin books (the idea and the code).
- Sergii Tsymbal ([sergiy-tsymbal](https://github.com/sergiy-tsymbal)): fixed the growth of memory on a Mac during the
  search of a long book.
- Olexandr Volha ([alex-volga](https://github.com/alex-volga)): found the cause of the search stopping on graphics
  cards with 8 GB of memory.
- The full list is in the program too, on the Thanks tab.
- Ideas were reviewed with several AI assistants during development.

## Licence

The code in this repository is released under the [Apache License 2.0](LICENSE); third-party notices are in
[NOTICE](NOTICE). Model weights are not part of the repository and keep their own licences; check each model card
before redistributing weights.
