# Style and checks

Use sentence case. Write complete messages with punctuation and a direct question with one question mark. Start labels with a capital and omit their final period. Keep abbreviations, proper names, variables and literal quotations intact. Prefer a period or conjunction to an interruption. If a dash is necessary, only the ASCII hyphen U+002D is allowed. Use one space on each side for a pause and none in a compound or number range.

For Ukrainian UI, keep one form of address throughout the project, including verbs without a pronoun. Use lowercase pronouns inside a sentence, capitalizing naturally at the beginning. Use «» for Ukrainian quotations, ’ for the Ukrainian apostrophe and a straight apostrophe for new English contractions. Preserve authentic quotes. Do not change the interpersonal relationship inside a dialogue or example to match the interface.

## Editing by context

Read each example as a decision about a particular screen. Write fresh wording for a different situation.

| What the reader sees | Draft | Revision | Reason |
|---|---|---|---|
| An empty library search with visible filters and a button «Скинути фільтри» | На жаль, за вказаними параметрами пошуку не було знайдено жодної книжки. | Таких книжок не знайшли. | The active filters show the scope. The button already offers a way out. |
| A report can only be downloaded after review | Для здійснення завантаження звіту необхідно дочекатися завершення перевірки. | Звіт можна буде завантажити після перевірки. | Keep the condition. A button saying «Завантажити» would suggest the report is ready. |
| A retry could send an email twice | Статус надсилання невідомий. Повторіть спробу. | Не знаємо, чи вдалося надіслати листа. Якщо спробувати ще раз, адресат може отримати його двічі. | The reader needs to know the risk before deciding. Never turn an unknown outcome into a confirmed failure. |
| A save button in a formal interface | Зберегти зміни | Зберегти зміни | The wording works. Here «зміни» names what gets saved. |
| An English upload failed with a visible Retry button | Unfortunately, an error occurred during the file upload process. Please try again. | We couldn't upload the file. | The button supplies the next action. No cause was given. |

For a conversation, read each language on its own. In a reply to “Is this the last bus?”, “I think so.” can be «Здається, так.» A plain «Так.» loses the speaker's uncertainty. With “Are you ready?” and no gender information, «Можемо починати?» works when two people are about to start together. For a question about one person's state, that change could shift the meaning.

“Did you lock the door?” asks who did something. «Двері замкнені?» only checks the state of the door. If the speaker needs to know who locked it, retain «Ти замкнув двері?» or «Ти замкнула двері?» according to the addressee. Keep editorial alternatives outside the spoken line.

When a string contains a count, try values such as 1, 2, 5 and 21 in the actual sentence. If the interface has one fixed template, prefer a stable label like «Книжок у списку: {n}». Keep the original variable. If plural variants are available, review each one.

## Establish a project voice

Only save a profile or edit instructions when asked. Reuse existing files and keep unrelated instructions intact.

1. Read the team's decisions first. Sample approved text across routine actions, empty states and failures. Separate interface text from quotes, dialogue, imported translations and old drafts. A frequent mistake is still a mistake.
2. Record decisions an editor can apply. Instead of describing the voice only as “friendly”, explain who speaks, how they address readers, what a helpful error says and which terms distinguish similar actions. Pair examples with the screen state that makes each one work.
3. Use the profile below for settings. Keep phrases, exceptions, examples and their reasons in the project's writing guide. Link the skill, guide and profile from the project's agent instructions. Keep existing decisions on repeat runs and avoid duplicate sections.
4. Test the profile on a different screen from the ones used to infer it. Run the checker from the target root. Confirm it accepts an approved example and flags a deliberately wrong form of address in a temporary Ukrainian sample. Keep test mistakes out of the project. If the project is new, label unconfirmed preferences as proposals and skip examples that would require invented product facts.

## Project profile

Read `.human-text-generator.json` from the target project's root. Omitted values default to Ukrainian, informal address, no preferred words and no brand-specific voice.

```json
{
  "language": "uk",
  "address": "ви",
  "voice": "Спокійний сервіс для дорослих. Пояснюйте, що відбудеться після вибору.",
  "terms": {"оберіть": "виберіть"}
}
```

The agent uses voice. The checker uses language (uk or en), Ukrainian address (ти or ви) and terms (lowercase Ukrainian word to preferred word, without chains). Supply only known, consistent settings. When the user's request conflicts with the profile, report the mismatch separately instead of silently rewriting project settings.

## Batch

Send a UTF-8 JSON array to the script via stdin or a file. Run from the project root with `python3 .agents/skills/human-text-generator/scripts/check_copy.py`. Use `--profile PATH` for another profile. The script never writes files. Do not send private text to third-party services.

```json
[
  {"id":"start","kind":"button","action":"begin","text":"Почати"},
  {"id":"prompt","kind":"question","text":"Продовжити?"},
  {"id":"time","kind":"message","text":"Зустріч почнеться о {time}.","source":"Початок о {time}."},
  {"id":"uk1","kind":"dialogue","scene":"shop.pair1","address":"ви","text":"Це ваше замовлення?"},
  {"id":"en1","lang":"en","kind":"dialogue","text":"Is this your order?"}
]
```

Every item needs a unique id, kind and text. Optional fields:

- lang overrides the project language for a row. English receives basic punctuation and structure checks only.
- source compares counts and spelling of placeholders such as `{name}` and `{{user.name}}`. Other template syntaxes require separate review.
- action is a shared identifier for identical actions within the same language and kind.
- scene identifies a pair of speakers. Ukrainian dialogue requires both scene and address. Set address for the rest of the interface only in the project profile.
- quotes lists exact quoted spans or proper names, such as `["Олена"]`, that may need different capitalization or address. Each must be part of the text. Do not mask an entire string. Dash and placeholder checks still apply.

| Kind | Usage |
|---|---|
| button, label, title, counter | Short UI text without terminal punctuation |
| question | Standalone question ending with ? |
| message, instruction, hint, feedback | Complete sentences |
| dialogue | A speaker's complete line |
| fragment | A genuine fragment, for example a vocabulary item |

Exit 0 means no findings, 1 means review the flagged strings, 2 means invalid input or configuration. A `wording-review` finding suggests a possible edit to a stock phrase. Keep it when it carries meaning. The vocabulary and verb lists are finite. The checker cannot establish that a statement is true, the writing sounds natural or every grammatical form is appropriate. Review the rendered text, plural forms and role changes separately.
