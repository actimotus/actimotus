# Decisions

What was settled while refining the docs. The words are in `GLOSSARY.md`, the style rules in `AGENTS.md`.

## Front page, beat 1 (2026-12-21)

- "Open-source Python package", not "free".
- "Detects what people do across the 24-hour day": the code labels every second. The Validation page must say that the studies covered the daytime only.
- The Detects list ends with "and more": the plot shows more activities than the list names.
- "Needs: one accelerometer on the thigh", with no placement; "Your own data" says where.
- "Works with: raw data from different sensors. We tested ActiMotus with SENS and Axivity."
- "A trunk sensor improves the detection of lying and sitting": lying is backed by Heidler 2026, sitting by the thesis. The Validation page gives the numbers.
- "Validated: against observed activity": the reference was coded video in the field and a noted protocol in the lab, so "video" alone is wrong.
- "Successor to Acti4", "sister project of ActiPASS" (the same word as on the history page).
- All five bullet labels end in a colon.

## To do on other pages

- Validation page: daytime only; the lying and sitting results with the trunk sensor; the versions tested (1.1.0, 2.3.0).

## Front page, beat 2 (2026-12-21)

- The code stays without `tz_convert`: it draws the same days in UTC time. The full Quick start shows `tz_convert`.
- The plot's label stays "Four days of activities, one row for each day and one color for each activity".
- The link names the page by its title: "The full Quick start explains each step."
- Hours before the recording starts and after it ends stay blank in the plot; no "No data" fill for now.

## To do on other pages (2)

- Quick start: "The device records in UTC" uses "device" (glossary: sensor). Done 2026-12-21.
