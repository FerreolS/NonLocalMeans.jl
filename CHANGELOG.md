# Changelog

Notable changes to NonLocalMeans.jl are documented here.

## [Unreleased]

### Added

- Support for KernelAbstractions 0.10.
- `kernel` accepts any callable taking an offset tuple, such as a callable
  struct, not only `Function`s.

### Fixed

- With `channel_dim` and no `precision`, denoising failed on GPUs.
- A `neighborhood` given as a vector of offsets failed on GPUs and on the
  KernelAbstractions 0.10 CPU backend.
- With `channel_dim`, a wrongly sized `output_precision` or offset-indexed
  arrays were not caught at the call.
- A faster path for rectangular patch and search windows was never taken; the
  default case is about 1.5× faster.

### Changed

- `h` must be positive; `h = 0` used to produce `NaN`s and now throws an
  `ArgumentError`.
- LinearAlgebra is no longer a dependency.
- On Julia 1.10, `gaussian_kernel` and `skip_central_pixel_kernel` are no
  longer exported; call them as `NonLocalMeans.gaussian_kernel` and
  `NonLocalMeans.skip_central_pixel_kernel`. On Julia 1.11 and later they
  remain `public`, as before.

## [0.3.0] - 2026-10-14

### Added

- Optional spatial weighting of patch comparisons through the `kernel`
  keyword, including the public `gaussian_kernel` and
  `skip_central_pixel_kernel` helpers.
- Support for supplying custom patch-weight arrays as `OffsetArray`s.

### Changed

- Supplying a precision array now returns `(output, output_precision)`.
  `nonlocalmeans` without an explicit precision array continues to return only
  the denoised output.

### Removed

- The `store_precision` keyword; output precision is returned automatically
  when an explicit precision array is supplied.
