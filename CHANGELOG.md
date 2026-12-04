# Changelog

## [1.3.2] - 2026-12-04
### Fixed
- Replaced the deprecated constructor `Truncated(d, l, u)` with `truncated(d, l, u)` in the
  update of ϕ and in its log prior for grouped data. Results are unchanged, but with
  deprecation warnings enabled (as in `Pkg.test`) each call to the deprecated constructor
  took about 60 ms on Julia 1.11, which made the Gibbs sampler roughly 200 times slower.
- Added the missing compat entry `Utils = "1.1"` (`slice_sample_bounded` needs Utils 1.1).
- The Codecov patch check is switched off (the setting in `codecov.yml` was at the wrong level).

## [1.0.5] - 2026-03-29
### Changed
- Added an offset (Ganna's shoulder) to the Polya-Gamma variable in the sampling of h
- Created the CHANGELOG.md (this file)
- Added a .JuliaFormatter.toml for formatting the code.

[1.0.5]: https://github.com/compbayes/TVGLMShrink.jl/compare/v1.0.4...v1.0.5