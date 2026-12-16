# Contributing

GarudaScope is offered under two licences, so RudraStream needs the right to license every
contribution both ways. Before a first contribution is merged, its author (and the
author's employer, where the employer owns the work) signs a contributor agreement.

- Do not copy code from other projects, whatever their licence. Cite papers and standards.
- Keep the kernels independent of encoder projects such as x264 and x265: no shared tables, kernel
  structure or assembly.
- Commit with an address that belongs to you, not to an unrelated employer.
- Run `ctest` before opening a pull request. Add a test for every bug fix.
- For the Python package run `pip install . pytest && pytest`. `python/garudascope/_library.py` repeats the
  structures of the C header, so change both together.
- Results must stay identical across thread counts, instruction sets, and CPU and GPU; the tests check
  this. After a change to the block arithmetic, change `src/kernels_body.h`,
  `src/block_math.h` and `src/opencl_kernels.h`.
- Write SIMD code through `src/vec8.h` and `src/samples.h`, so that every target gets it.
- Run the `cuda` test on a real GPU before merging a change to `src/cuda_backend.cu`.
- Describe visible changes in `CHANGELOG.md`.
