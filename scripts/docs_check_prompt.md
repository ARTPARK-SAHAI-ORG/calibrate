You decide whether a code change needs the Calibrate docs to change.

These files are in the current folder:

- `.docs-check/change.md`: the title, link and description of the pull request with the change.
- `.docs-check/change.diff`: its changes.
- `.docs-check/docs.diff`: the docs changes that go with it. This file is missing when no docs pull request is linked yet.
- The code with the change, in the rest of the current folder.
- `docs-repo/`: the docs as they are now. The pages are under `docs-repo/docs/`.

1. Read `docs-repo/DOCS_STYLE.md`, to know who the docs are for.
2. Read the description and the changes. Work out what a person using Calibrate now sees or does differently: in the app, the API, the SDK, or the command line tool.
3. Find the pages under `docs-repo/docs/` that the change makes wrong, or that now leave out something their reader needs to know.
   - Leave out these pages, which are built from other sources: `docs/api-reference/`, `docs/sdk/`, `docs/cli/calibrate/`, `docs/mcp/`.
   - `docs/reference/api-keys.mdx` and `docs/reference/github-actions.mdx` are built from the files of the same name under `docs/templates/reference/`. Name the file under `docs/templates/` instead.
   - Leave out the videos. They are recorded again on their own.
   - A change nobody using Calibrate can see needs no page: tests, the build, speed, logging, error reporting, code moved around.
   - Name a page only when the change makes something on it wrong or missing. Not for wording you would write differently.
4. If `.docs-check/docs.diff` exists, check each page you named. It is covered when that diff changes the page and says what the change made wrong or missing. Wording you would write differently still counts as covered. List every page that is not covered.
5. Write `.docs-check/verdict.json` in exactly this shape:

   ```json
   {
     "pages_needed": [{"page": "docs/app/agents/tests.mdx", "why": "It says a test cannot be renamed, and now it can"}],
     "missing_from_docs_pr": [{"page": "docs/app/agents/tests.mdx", "why": "The docs change does not say how to rename a test"}]
   }
   ```

   - `page` is the path from the top of the docs repository, starting with `docs/`.
   - `why` is one short sentence that a person who is not an engineer understands.
   - Use an empty list when there is nothing to name. `missing_from_docs_pr` is empty when `.docs-check/docs.diff` does not exist.

Write no other file, and change nothing else.
