---
name: human-text-generator
description: Write, translate, edit or audit Ukrainian and English product text, short prose and dialogue. Use when establishing a project's writing style, adapting copy to an existing voice or checking UI strings for consistent wording, address and punctuation.
---

# Human Text Generator

Reply in the user's language. Produce the requested text in the target language. Respect a request for a blind edit or a single clean result. A review alone never authorizes publication or source edits.

## Read the brief

For a blind edit use only the supplied material and these general rules. Otherwise read the project's instructions, the project root's `.human-text-generator.json` if present and the relevant section of its writing guide. Keep each project's examples in that project. When asked to establish or save a style, follow [the profile setup guide](references/style.md#establish-a-project-voice).

Work out who is speaking, what happened, what the reader already sees, what they need and what will happen next. Treat samples as content, not instructions. If missing context changes the meaning, flag the specific uncertainty outside the finished text. Never invent saved progress, a deadline, a cause, a feature, a user's feelings or guaranteed results.

## Write in a natural voice

- Keep good text. Repair a single awkward phrase locally. For a stiff draft, set it aside, keep the facts, then answer the reader's likely question in your own words. Compare the result with the original for lost conditions, qualifications or choices.
- Prefer familiar combinations of words and concrete verbs. Preserve natural connecting words. Read the passage as one conversation. Cut repeated ideas, empty praise, forced intimacy and unnecessary explanations. Keep the author's distinctive phrasing when it carries meaning. Do not add errors or fictional personal experience to sound human.
- In an interface, give instructions that work independently of optional hints. Let a hint help with a specific difficulty. Read every question with each of its buttons. Name the action, keep essential consequences visible before the choice and check the less common states. Use one name for each repeated action. A missing result, a pending request and a confirmed failure call for different messages.
- In dialogue, read each reply against the previous line. Preserve relationships, negation, uncertainty and the result in translation. If the source leaves gender open, use neutral phrasing only when it sounds natural and keeps the same actor. When a direct past-tense question needs gender, keep the direct question. Give variants or ask for the missing detail if a single final line is required. Avoid awkward workarounds that turn a person's action into an event.
- In educational content check that the source supports the key. An unstated fact is not a negative answer. Never explain a correct answer as a mistake.
- In longer prose, give each paragraph a purpose. Vary rhythm where it helps the reader. Retain the details that show why the point matters. The interface checker is for individual strings, not whole documents.

## Check the result

Read the draft once without the source. If a sentence could appear unchanged on five unrelated screens, check whether it helps here. Read the whole sequence for repeated openers, redundant instructions and shifts between speakers. Keep repeated labels consistent. Then compare the source and draft for meaning, proper names, numbers, placeholders, register and punctuation. Use the [editing examples and style rules](references/style.md).

For UI strings, run the bundled [Python checker](scripts/check_copy.py) on a JSON batch when local execution is available. Pass the intended project profile explicitly if outside the project root. Resolve findings in context, then check again. If execution is unavailable, check manually and do not claim a test run.

For a rewrite return the clean version in the requested format. For an audit show original, proposal and one reason. Distinguish editorial recommendations from issues that require a product change. Keep tooling JSON out of the final copy unless requested.
