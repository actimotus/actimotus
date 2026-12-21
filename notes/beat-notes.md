# Beat notes

## Front page (docs/index.md)

### Beat 1: what ActiMotus is

Job: tells a new reader in a few seconds what ActiMotus detects, what it needs, and where to read more.

Sources: the code (2.4.1 and feat/features-full), Heidler 2026 (10.1123/jmpb.2025-0067), Ludvigsen 2025, Lund Rasmussen 2024, the Acti4 and ActiPASS READMEs, and the thesis (unpublished: checked against, not quoted). Rows in `notes/ledger.csv`.

Left out on purpose:

- Which placement on the thigh: "Your own data" says where.
- Numbers for the trunk sensor and for validation: they go on the Validation page.
- Rowing in the Detects list: not validated; "and more" covers it.

Checked: db38ae5e7e68, academic-style 0.1.0, 2026-12-21

### Beat 2: quick start and plot

Job: shows how little code it takes, and what comes out.

Sources: the code on the page, run on `test_data/thigh.bin` with 2.4.1; `docs/assets/plots/activities.json`; `docs/learn/quick-start.md`.

Left out on purpose:

- `tz_convert`: the page's code draws the same days in UTC; the full Quick start adds it.
- The legend at the bottom: set only for the web plot (`configure_legend`); `Exposures().plot()` puts it on the right.

Checked: 4ba0e109d300, academic-style 0.1.0, 2026-12-21
