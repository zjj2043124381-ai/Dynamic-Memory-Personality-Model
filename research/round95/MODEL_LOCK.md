# R95 · Executable lock before external outcome projection

**PARTIAL / BLOCKED.** [Registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/06418a49f1d3798a8e12ace3ef95113ea2ee33ef) · [Controls and eligibility](MODEL.md) · [Gates](PROTOCOL.md)

| Object | SHA256 |
|---|---|
| R75 projection, no trailing LF | 0295dceb64f3081256ef8ebc5459d988d3f911f3850bc14210ba2bed88de76e0 |
| Nine model payloads, no trailing LF | 7189fd7091384f5252efb582e3d337db1e790f341ccb61ffc5ec67b0e8f19981 |
| Registration-bound lock, with LF | 5eff3d4909201efccd39d02427a18524ca991fd0e4ee34ff142b5875a83d4170 |

CPython 3.12.15 on Windows, NumPy 2.5.4, pandas 3.1.1, openpyxl 3.1.5, psutil 7.2.2.
Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1.
The secondary solve on development has 215 fits, 645 heads, 3,440 flags,
maximum absolute coefficient discrepancy 2.10e-13. Metadata readers agree on
91 electronic and 92 paper columns. The primary selection uses the entire
school roster. The scored-only roster is a diagnostic and never feeds a gate.

Use the private R75 folder plus the two new files in the parent directory
of the repository. The public projection routine in [source.py](source.py)
needs the official metadata specified by [R75](../round75/PROTOCOL.md).
The [runner](run.py) makes one exclusive measurement in a fresh output
directory. It does not replace archived timings. Use
`python -B -m research.round95.run .. <new-private-directory>`
to collect a separate measurement. Actual worker time and peak memory can
differ by platform. Published results will use the original archived
measurements. A failed cost comparison remains a failure.

Loss per person is the mean over held targets, with fees charged at the
affected slot. The .008 ceiling is checked on the **sum**, at every
prefix, independently of any end-of-sequence gain. The accompanying
target-mask check requires exact signs and exact predictions under changed
labels. Shortening the prediction matrix can change floating-point reduction
order, with fixed tolerance 1e-13 and exact signs. The scored panel remains
conditional on observed targets. No fee is a real invoice.
