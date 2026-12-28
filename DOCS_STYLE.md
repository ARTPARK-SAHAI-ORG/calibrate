# Docs writing guidelines

These rules apply to every page under `docs/`.

Two checks enforce them, on the lines a change adds:

- `scripts/check_docs_style.py` runs in under a second and blocks the commit. It
  carries only the rules a regular expression settles with no false positives:
  rule 8, and the banned list in rule 3.
- A Claude review reads this file and judges every rule, including the ones a
  regular expression cannot. It prints what it finds at commit time without
  blocking, and fails the check on a pull request. A pull request that edits
  `.github/workflows/docs-style.yml` gets no review: the action runs a workflow
  file only when it matches the one on `main`.

Generated pages are exempt, since their wording comes from the backend spec, the
cloud CLI, or the MCP server: `docs/api-reference/`, `docs/sdk/`, `docs/mcp/`,
`docs/cli/calibrate/`, `docs/reference/api-keys.mdx`, and
`docs/reference/github-actions.mdx`.

A reader lands on a page cold, from a search result, and is not an engineer.
Write for that person.

## 1. Show the shape, never describe it

When a page says what Calibrate sends, or what an endpoint returns, print the
body. A sentence that characterises a shape in words says nothing the reader can
act on.

Wrong:

> A `general` agent takes one instruction per call, so it receives only the
> latest user text.

Right:

> ```json
> { "input": "Check order ORD-12345" }
> ```

## 2. Name the setting value beside every shape

A reader seeing two bodies must be able to tell which setting produces which. A
JSON block with no setting value named beside it is a violation. When there is
more than one shape, use a table with one row per value.

Right:

> | `agent_type`             | Request body                                                 |
> | ------------------------ | ------------------------------------------------------------ |
> | `conversation` (default) | `{"messages": [{"role": "user", "content": "<the input>"}]}` |
> | `general`                | `{"input": "<the input>"}`                                    |

## 3. No invented phrases

Use the name the codebase, the product, or the tool already uses. Never coin a
label for an idea and then reuse it as if the reader knows it. Never put quotes
or capitals around a phrase to turn it into a term.

These phrases have no reading the rules allow, so the script fails the commit on
them:

- "one instruction per call"
- "plain instruction"
- "under the hood"
- "out of the box"
- "as requested"
- "previously"

Words that are filler in one sentence and correct in the next are left to the
review, which reads the sentence around them: "simply", "just", "on its own",
"per call", "now", "still", "no longer", "instead of", "note that".

## 4. Plain words

No technical term the page can do without. Say what happens, and who does it to
what, in the order it happens. If a sentence would sound strange read aloud,
rewrite it.

## 5. One idea per sentence

A sentence carrying a "which was" or a "rather than" is doing two jobs. Split it
or cut it.

## 6. Write standalone

State what the feature is. Never what it changed from, what it is not, or what
someone asked for. The script fails on these words, which only make sense next
to an older version:

- now, previously, no longer, still, as requested, instead of, note that

## 7. Sentence case headings

Capitalise the first word only: `## Next steps`, not `## Next Steps`. Acronyms
(API, LLM, STT, TTS, URL, HTML, PR, WER, TTFB) and proper nouns (Calibrate,
GitHub, Mintlify, Markdown) keep their capitals.

## 8. No em-dashes

Use a comma, a period, or a colon.

## 9. No step that assumes earlier setup

Every instruction works for a reader who arrived at this page and nowhere else.
A command that only runs after an `export` on another page needs that step
repeated here, or a link placed before it.

## 10. Write only what the reader must do

Cut every sentence about something the reader does not have to do or know.
"There is nothing to configure", "this does not affect you", "no setup needed".
If nothing is needed from them, the sentence is not needed either.

## 11. Say what the reader can do, not what the screen looks like

Never walk the reader through the screen. No button, tab or menu names in steps,
no "click", and no words for parts of the screen: card, table, panel, window,
row, column, circle. The screenshot shows where things are; the sentence says
what the reader gets. Name a part of the app only when the reader has to find a
setting by its name, and then in bold.

Wrong:

> The play button at the start of a row opens its transcript. Each turn can be
> played, or the whole call with **Hear the full conversation**.

Right:

> You can listen to any turn of the conversation or to the whole audio call.

## 12. One line, then its screenshot

Each step is one short line, followed straight away by the screenshot of that
step. Never a block of steps followed by a block of pictures. When the thing to
use is small on the screen, take a picture of just that part and mark it with a
pink box and arrow, as on the Learning resources page.

## 13. One page, one job

A page covers its main job. A side feature (sharing, deleting, filtering,
stopping) gets one line at most, or none. An overview stays high level: what the
thing is and how its parts fit, with each part linked. Caveats such as limits
belong on the page about them, such as Rate limits, not repeated everywhere.

## 14. Do not repeat another page

When another page already says something, link to it. A "Before you start" list
that restates the overview, or the same score explanation on three pages, is a
violation.

## 15. Examples explain themselves

A worked example's own names, such as the math tutor's "Explains step by step",
appear only on a page that introduces them and says what they check. Everywhere
else use names that explain themselves, such as "Accuracy", "Empathy" or
"Concise", or the in-built "Goal Completion" and "Empathy & Tone". A sentence
that only makes sense after reading another page is a violation.

## 16. Links say where they go

A link to a page uses that page's sidebar name. When a bullet's bold lead names
the page, the lead is the link: never the lead and then a separate "See ...".

Wrong:

> - **Build it in Calibrate.** Write its prompt and evaluate it. See
>   [Build an agent in Calibrate](/add-agent/build).

Right:

> - [**Build it in Calibrate**](/add-agent/build): write its prompt and evaluate
>   it.

A developer section links once to the reference section it needs, such as the
Datasets section of the API reference, not to each method page.

## 17. Settings go in tables

List settings in a table with **Setting**, **What it does** and **Default**,
grouped under the same headings the app's own page uses. Never a run of bullets.

## 18. Use the standard term

Use the term the field already uses: LLM (never "AI model"), LLM judge,
evaluator, binary evaluator, rating evaluator, reference transcript, WER. A
simulated user is "an LLM acting as a user", never "an AI plays". When a page
names a metric, say exactly what it measures in a few words: "LLM: time until
the first word of the reply", not "time to first output".

## 19. Headings and titles

A heading says what the reader gets: "View agent performance", "Review
conversations", "Start a simulation run". A page's title matches its sidebar
name. A one-line description has no full stop. A name the reader types goes in
code style: a simulation named `Tutor practice sessions`.

## 20. Every page stands alone

A reader lands on one page from a search. Nothing on it may lean on another
page: no example agent, evaluator or name that this page does not introduce, no
"the tutor", no label that only exists in the app ("Kind in the app"), no
in-built evaluator named as if the reader knows it. When an example is needed,
describe it on the spot, such as "a math tutor agent for class 6 students".

## 21. Say the broad thing

State what the reader can do, not the narrow list of calls or fields that do
it today: "You can also manage evaluators using the API, the Python SDK or the
CLI", not "You can create evaluators and list them". A line about one parameter
of one call belongs beside that call, never above a section that covers all of
them.

## 22. The exact word, once

Use the plain, exact word and do not repeat one verb line after line: an
evaluator evaluates; a simulated user chats with your agent over text; a metric
is "time until the first word of the reply", not "time to first output". No
vague nouns such as output, thing, item of work, when a precise one exists.

## 23. Introduce before use

Say a thing exists before the page relies on it: the types of evaluator come
before where each type lives; what an evaluator is comes before its scales.

## 24. Apply a correction everywhere

When one line is corrected, find every other line on the page, and on every
other page, that breaks the same rule, and fix them in the same change.
