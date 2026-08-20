# Courseware QA Report — v19.0

Course: **AI Vibe Coding for Data Analytics**
Course code: **TGS-2019504643**
Audit date: **20 August 2026**

## A. PPT quality — PASS

- 116-slide concept-led deck rendered and visually inspected page by page through three contact sheets.
- Independent visual re-audit passed after repair; no clipping, overlap, blank slide or broken-image defect remains.
- AI-generated cover hero has clean editable title space and no generated text/logo/watermark.
- General trainer template and named Dr. Alfred Ang profile are separate visual cards.
- Visual LMS download guide is on slide 7.
- Five editable native PowerPoint charts are present; Open XML validation passes.
- Assessment Briefing → Assessment → Assessment Flow → Digital Attendance → Thank You appears on slides 112–116.
- Detailed step-by-step procedures are absent from the PPT and retained in the Learner Guide/labs.
- Practice-exam item: not applicable. The current exams portal is for external certification practice and no matching exam exists for this WSQ course; an unrelated generic exam was not inserted.

## B. Assessment quality — PASS

- Instrument types and counts preserved: WA 6 questions, Case Study 10 tasks, OQ 2 questions.
- Timings preserved: WA 50 minutes, Case Study 80 minutes, OQ 20 minutes.
- All questions are open-ended.
- Candidate papers render with cover-only page 1, candidate information/instructions/grading on page 2, and content from page 3.
- Answer keys contain a suggestive-answer block for every item.
- Case Study tasks cite their source lab(s).
- Structural PDF verifier: all six documents pass.

### Knowledge and Ability coverage

| Code | Assessment item | Aligned courseware |
|---|---|---|
| K1 | WA Q1 | Topic 1, slides 22–38; Labs 1–2 |
| K2 | WA Q2 | Topics 2–3, slides 39–72; Labs 3–6 |
| K3 | OQ Q1–Q2 | Classification/regression, slides 39–72; Labs 3–6 |
| K4 | WA Q3 | Topic 1, slides 22–38; Labs 1–2 |
| K5 | WA Q4 | Topic 5, slides 90–106; Lab 9 |
| K6 | WA Q5 | Topic 2, slides 39–55; Labs 3–4 |
| K7 | WA Q6 | Topic 4, slides 73–89; Labs 7–8 |
| A1 | CS Task 1 | Labs 1–2, slides 30–37 |
| A2 | CS Task 2 | Labs 1–2, slides 30–37 |
| A3 | CS Task 3 | Lab 3, slides 47–50 |
| A4 | CS Task 4 | Lab 4, slides 51–54 |
| A5 | CS Task 5 | Lab 5, slides 64–67 |
| A6 | CS Task 6 | Lab 6, slides 68–71 |
| A7 | CS Task 7 | Lab 7, slides 81–84 |
| A8 | CS Task 8 | Lab 8, slides 85–88 |
| A9 | CS Task 9 | Lab 9, slides 98–101 |
| A10 | CS Task 10 | Lab 10, slides 102–105 |

## C. Lesson Plan — PASS

- WSQ cover, version-control record, TOC field, Arial body and numbered copyright footer present.
- Current slide ranges are generated from `slide_map.json` after the final deck build.
- Day 1 and Day 2 each total exactly 480 instructional minutes, excluding lunch.
- Visual inspection of all seven rendered pages found no clipping or broken tables.

## D. Learner Guide — PASS

- WSQ cover, version-control record, TOC field and numbered copyright footer present.
- 32 rendered pages visually inspected at the cover, control record, TOC and body/lab transition points.
- Every lab includes scenario, full prompt contract, detailed numbered procedure, commands, acceptance criteria, evidence and troubleshooting.
- Markdown mirror and DOCX/PDF are generated from the same course and lab source objects.

## E. Labs and alignment — PASS

- Ten individual lab folders, each with scripts, dataset(s), dependencies, detailed README/PDF, evidence template and automated test.
- All ten tests pass.
- All 19 learner-facing Markdown files under `labs/` have a same-basename PDF.
- Assessment tasks and deck lab briefings align to the same ten lab definitions.

## F. Files, versions and distribution — PASS (local gate)

- One current deck version: v19.0, with current PDF.
- LG and LP have current DOCX and PDF outputs.
- Assessment and answer keys are excluded from GitHub by `.gitignore`.
- Reference files, build tooling, `.env`, scratch renders and secrets are excluded from the public release.
- Drive permissions and LMS current-link readback are verified in the publication stages after upload.

## Overall verdict

**PASS — local artifacts are ready for controlled Drive, LMS-TMS and GitHub publication.**
