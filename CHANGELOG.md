# Changelog

All notable changes to mimicnow-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-31

### Fixed

- `test_input_record` now skips when the upstream tree is absent; it failed there in v0.1.0's CI.

## [0.1.0] - 2026-12-30

### Added

- Initial release: the released MimicNow policy and, with stand-in weights, the world-model network on one p150a.
- Accuracy check: `accurate` PASS on all scored rows, `fast` FAIL on all policy rows, the trained-world-model rows
  NO-DATA.
