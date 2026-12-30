# Research interface

React and TypeScript interface for MARI. It asks questions, follows a run, lets a person review the answer, and opens every citation in the original PDF.

## Look at it without the backend

Needs [Node.js](https://nodejs.org) 22.13 or newer. The commands are the same in PowerShell, Command Prompt and on Linux.

```
cd frontend
npm install
npm run sample
```

The browser opens with **invented** papers, answers and numbers. Sample mode cannot be mistaken for the real system: a banner, a striped frame and a watermark are on every page, the sample PDFs are stamped, and saved files start with `SAMPLE-`. Production builds contain no sample data.

## Use it with the backend

`uv run mari start` serves the finished interface from `dist` at http://127.0.0.1:8000. This repository does not store `dist`, so run `npm ci` and `npm run build` once before starting MARI. Node.js is also needed to change the interface.

To change the interface with live reload, start the API first, then:

```
npm run dev
```

Open http://127.0.0.1:5173. Requests go to `http://127.0.0.1:8000`. For another address, set `MARI_API_URL` before starting:

```
$env:MARI_API_URL = "http://127.0.0.1:9000"
```

If the API has a `MARI_API_TOKEN`, the page asks for it once. The Dockerfile serves it with nginx.

## Pages

| Address | What it shows |
|---|---|
| `/` | Ask a question; choose the configuration, the papers, and whether to review the answer |
| `/runs/<id>` | Answer, comparison tables, sources, and how it was made. `?ev=<evidence id>` opens a source |
| `/papers/<id>` | Original PDF with figures and tables. `?ev=`, `?el=<element id>` or `?page=` choose the place |
| `/graph?q=<name>` | Search the knowledge graph by name |
| `/graph?entity=<id>` | Verified relationships of one entity, each with its passage |
| `/compare?a=<run>&b=<run>` | Two runs next to each other |
| `/experiments` | Results of E0 to E6 and S1 with confidence intervals, and paired differences |

## How it is built

- `src/api/schema.d.ts` is generated from `contracts/openapi.json`. After a contract change run `npm run types`, then `npm run check`; the compiler lists what no longer fits.
- Two typefaces carry meaning. Text printed in a paper is in a serif, text written by the system is in a sans serif. Yellow marks cited places and nothing else.
- A citation first outlines the cited region from the stored box, then marks the quoted words by searching the PDF's own text. If the words cannot be found, the outline remains.
- `sample/build_samples.py` builds the sample data through `mari.contracts`, so it fails when a contract changes: `uv run python frontend/sample/build_samples.py`.

## Tests

```
npm run check
npm run e2e
```

`check` runs the compiler, the linter and the unit tests. `e2e` uses a real browser (Edge; set `E2E_BROWSER=chrome` for Chrome) and tests sample mode, then the production build against the real API with scripted agents.
