# tools/decay_heat — public decay-heat data from ENDF/B-VIII.0

Generates `data/decay_heat/` (T4 format, `docs/theory/T4-point-kinetics.md` §3.2) by a summation calculation over
the ENDF/B-VIII.0 decay and fission-yield sublibraries. No ENDF file and no ANSI/ANS-5.1 data are committed.

```sh
python3 -m venv /tmp/dhvenv && /tmp/dhvenv/bin/pip install -r requirements.txt
cd tools/decay_heat
/tmp/dhvenv/bin/python -I fetch.py /tmp/dhdata/endfb80            # NNDC zips (--mirror: pinned GitHub mirror) + SHA-256
/tmp/dhvenv/bin/python -I selftest.py /tmp/dhdata/endfb80         # solver checks
/tmp/dhvenv/bin/python -I generate.py /tmp/dhdata/endfb80 ../../data/decay_heat
/tmp/dhvenv/bin/python -I validate.py ../../data/decay_heat /tmp/dhdata/conderc   # IAEA CoNDERC files, SHA-256 verified
python3 -I test_t4format.py                                        # parse all committed files (stdlib only)
```

| File | Purpose |
|---|---|
| `endf.py` | ENDF-6 readers: MF8/MT457 (decay), MF8/MT454/459 (yields), MF1/MT458 (fission energy) |
| `summation.py` | Chain construction and the fission-pulse Bateman solution (method and justification in the docstring) |
| `fit.py` | Non-negative exponential fits (NNLS on a fixed λ set) and error by decade |
| `fetch.py` | Downloads the inputs from the official NNDC distribution (or, with `--mirror`, a pinned public mirror) and checks the SHA-256 digests |
| `generate.py` | Writes the data files, `fit_report.txt` and `endfb80_pulse_summation.csv` |
| `selftest.py` | Checks the solver against a closed form, BDF, a second squaring path and quadrature |
| `validate.py` | C/E against the IAEA CoNDERC fission decay-heat measurements (fetched and SHA-256 verified; not stored here) and a power-law sanity check |
| `t4format.py` | Reader/validator written from the T4 §3.2 specification (standard library only) |
| `test_t4format.py` | Parses every committed data file with `t4format.py`, plus negative tests |

`generate.py` refuses to run with uncommitted changes in this directory, so the tool commit written into every
data file identifies the code that produced it. The run takes a few minutes and about 0.5 GB of memory.
