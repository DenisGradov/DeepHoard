# DeepHoard: notes for an AI assistant working on this repository

DeepHoard is a desktop program that searches surnames in scanned handwritten parish registers. Users are
non-programmers. Full developer docs: [docs/developers.md](docs/developers.md).

## Layout

- `deephoard/app.py`: the whole program behind the window. Standard library only (an HTTP server on 127.0.0.1,
  cookie key, POST needs the header `X-DeepHoard: 1`). Also the MCP server for agents.
- `deephoard/page.html`: the single page. Plain JS. Every text lives in the `L` dictionary as
  `[Ukrainian, English, Dutch]`; a new text needs all three. Server errors are written in Ukrainian and translated
  on the page by the `ERR_EN` list: a new error message needs a line there.
- `deephoard/search.py` and the model code: the search itself, run as a child process in its own environment.
- `deephoard/credits.json`: the Thanks tab. People first, most important first; then projects.
- `CHANGELOG.md`: read by the program. `install.ps1`, `install.sh`, `start.*`, `update.bat`: installers and launchers.
- Results and settings: `<out>/app/` (`settings.json`, `jobs.json`), `<out>` is `output/` or `DEEPHOARD_OUT`.
- `<out>/app/marks.json`: the person's verdict on a find (`yes` / `no`) and a note, key `job|surname|page image`;
  one more find of the same surname on the same page has the key `job|surname|page image#x,y`, and a further one on the same line `page image#x,y,place` (`mid` in the rows).
  (`set_mark`). A confirmed find counts as sure everywhere (page, table of finds, agents); a deleted book drops its marks.
  Agents read marks in `get_finds` (`image`, `mark`, `note`) and set them with the MCP tool `set_mark` (only for a line
  that exists). Marks rewrite `finds.csv` a minute after the last one, at most two minutes after the first
  (`export_soon`), and at start when they are newer than the table (`export_if_stale`). Only `yes` / `no`:
  "unreadable" or "entered in the tree" go in the note.

## Surnames: how the pieces fit

- Searches: Home (`SETTINGS["home_queries"]`, `["home_books"]`) and the saved ones (`SETTINGS["searches"]`:
  `[{id, title, queries, books, created}]`; `title` is the person's own name for it, empty = the first surname, shown in the left menu). `books` holds job ids and download ids; a book may be in
  several searches. `SETTINGS["active_search"]` is only the search SHOWN ('' = Home): `surnames()`, `found()`,
  `/api/state` `queue` are of that search. The queue itself is one for all searches: switching the view or pressing
  "New search" must never stop or pause a book. Home turns into a saved search only by "New search".
- The tab of Polish and Latin books is a fixed search with the id `latin` (`LATIN`): `SETTINGS["latin_queries"]`,
  `["latin_books"]`, `["latin_folders"]`. Its jobs carry `lang: "pl"` (`--lang pl`, thresholds of `weights_pl.json`) and wait
  until `LATIN_SETUP.ready()`. Its small reader is a Kraken model run by
  `deephoard/latin_net.py` with plain torch: do not add kraken (it has no Windows build).
- `SETTINGS["queries"]`: all surnames of all searches (`all_surnames()`), kept for older code and agents.
- Deleting a saved search deletes the books that are in no other search (`search_own`); a book in no search at all
  is put back on Home at start (`migrate_search_books`).
- `SETTINGS["skip"]`: `{book_key: [surnames]}`, surnames taken off for one book. `book_key` is the FamilySearch film
  (shared by all its parts), else the downloaded book, else the job id.
- `SETTINGS["hold"]`: only in copies that used "New search" of 2.1 (it put the whole list here): their finds stay,
  books never read for them are not searched for them. Still honoured; nothing writes it any more except the ▶ button.
- `wanted(j)` = (surnames of the searches the book is in + `searched`/`tried`) − skip − (hold not in `searched`/`tried`). `j["queries"]` is always `wanted(j)`; `j["searched"]`
  is what a finished run covered; `j["tried"]` what any run was started for. A book is "read" when `searched` is not
  empty, not when its status is `done`.
- Any change goes through `set_surnames` / `set_skip` / `set_hold`, which call `JOBS.requery()`. Do not write
  `j["queries"]` anywhere else.
- `j["runs"]`: the history of a book (last 30 runs).

## Versions and updates

- The version is `__version__` in `deephoard/__init__.py`. Users see an update offer only when that number grows on
  the `main` branch. So a release is: raise `__version__`, add a `## <version>` section at the top of `CHANGELOG.md`.
- `CHANGELOG.md` format is fixed: one short line per point; Ukrainian points first, then `### English` and the
  English ones. The first four points are shown in the update offer.
- The program checks once a day and only offers; it installs on the user's click (`Updater.apply`: the zip of `main`
  is laid over the program files, old files go to `<out>/app/update/backup-<version>/`, a failure rolls back).
  Never make it install by itself.
- Files that must survive an update are in `KEEP_OUT` (and `.venv*`, `.git`). `start.bat` and `install.ps1` are
  replaced after the restart (`LATE`), because Windows is running them.
- A copy made with git or Docker is not updated by the button (the page says `git pull` / `docker pull`).
- `update.bat` is for version 2.0, which has no button: it finds the program folder and runs `install.ps1` over it.
  Mac and Linux update by running the install line again.
- A new contributor goes into `deephoard/credits.json` and into the Thanks section of both READMEs.

## Rules

- `README.md` (Ukrainian) and `README.en.md` say the same thing; change both. The same for `docs/*.md` / `*.uk.md`.
- Keep the redirect guard in `deephoard/fetch.py` (no following redirects outside FamilySearch).
- Wikimedia Commons: one connection, the DeepHoard User-Agent, obey Retry-After. No ways around limits.
- The working copy uses CRLF for most files; keep each file's line endings when editing with a script.
- Commit only when the owner asks; push only on his explicit word.

## Writing texts (program and site)

Before writing or changing any text a person reads (`L` and `ERR_EN` in `page.html`, error messages in `app.py`,
`web/content/*.json`, READMEs, `CHANGELOG.md`), read these three:

- the skill Human Text Generator: `.agents/skills/human-text-generator/SKILL.md` and its `references/style.md`
  (installed by its `install.py`; update with `install.py --update`, do not edit the copy by hand);
- the project profile: `.human-text-generator.json` (Ukrainian, address «ви», voice, preferred words);
- the writing guide: [docs/writing-style.md](docs/writing-style.md) (decisions, word list, good examples, open
  inconsistencies).

Check finished strings locally from the repository root, with the batch file kept outside the repository:

```
python .agents/skills/human-text-generator/scripts/check_copy.py <strings.json>
```

Exit 0 still needs a reading in context with the heading and buttons. A dash is only the ASCII hyphen `-`.
A review or a draft goes to the chat; texts in the program and on the site change only when the owner asks.

## Testing without the GPU

Run a scratch copy on another port; it does not touch the real results:

```
DEEPHOARD_OUT=<scratch dir> DEEPHOARD_PYTHON=<any python> python start.py --port 8791 --no-browser
```

`DEEPHOARD_UPDATE_SOURCE=<zip of the repository>` makes the updater use a local archive instead of GitHub (test an
update on a copy of the program without `.git`). `DEEPHOARD_NO_UPDATE_CHECK=1` switches the daily check off.
Syntax checks: `python -c "import ast; ast.parse(open('deephoard/app.py', encoding='utf-8').read())"` and
`node --check` on the script cut out of `page.html`.
