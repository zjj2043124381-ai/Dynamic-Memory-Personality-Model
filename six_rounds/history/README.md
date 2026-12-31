# Superseded design archive

This commit preserves the research prototypes for provenance only. Do not use it for inference or as the runnable release. Use the final six_rounds package on main. R1–R6 are six iterations on related simulations, not six independent replications. The separate prior_pilot directory predates those iterations. Neither archive contains original observations, generated transcripts, machine scans or runtime logs.

The code retains known failures including latent-state leakage, unmatched draws, overlapping tune/test generators and incorrect risk direction. Absolute workspace prefixes have been removed or replaced by inputs/. The prototypes are not portable entry points. Some need unavailable inputs and some write large outputs. Do not execute in a working project. Line numbers are retained to trace the design corrections in the release notes.
