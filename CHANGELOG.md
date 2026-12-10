# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0](https://github.com/jayhemnani9910/fifa-soccer-ds/compare/v0.2.0...v0.3.0) (2026-12-10)


### Features

* **api:** support several API keys, scoped per key ([e0d40bc](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/e0d40bccfa7cab4b6aa7b3b1f1a28ab4b45d55e6))
* ball tracking and team possession for CLI, batch API and live ([029b1c1](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/029b1c1206d2cdc13073a744bb538717c65e06e4))
* ball tracking and team possession for CLI, batch API and live ([89d93dd](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/89d93dd5f439723827119e7963c975ae7ddce80c))
* **calib:** follow a first-frame calibration through camera motion ([678c738](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/678c73816ece26a2e01d2389f691883146dc2ff9))
* **pipeline:** report track fragmentation in the run summary ([b41505e](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/b41505e279c92761a0b7f370bf93d51a7f266c33))


### Bug Fixes

* **api:** honour frame_rate when extracting frames ([0d0c6a5](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/0d0c6a5ad01d4ae392e45fecb4a6b392c8395c84))
* **api:** identify API keys by position instead of a SHA-256 of the key ([a1daa40](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/a1daa40d186fae9e300330ed055cac916e6163ca))
* **api:** use the CLI's 0.4 detection confidence by default ([5613693](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/561369399de4843a0cc1c4d1449916fa967baf9f))
* **calib:** load files written by HomographyCalibrator in the pitch transformer ([4783c04](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/4783c0459b376dccbea606e65d17080e8f026270))
* **cli:** exit 130 when a YouTube run is interrupted ([deec12c](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/deec12c0b15773c80f08e6d408a4c782ec4eecc6))
* **deps:** bump mlflow to 3.18.0 for CVE-2026-53995 ([1dcf542](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/1dcf542edc47ae75a838bbeb79f4d5703b4b68c3))
* **deps:** pin filelock 4.3.3 past the advisories in 4.2.4 ([2c6a65b](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/2c6a65b18aaf30e7fe16619e0cba0be7a82bf837))
* **eval:** compare class ids first and treat player as person ([d602f8f](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/d602f8f77ef953527c3e7954981158ebb8148c8b))
* **eval:** never match boxes of different labelled classes ([0723d0d](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/0723d0d88f069891932ad1f27cff633b5ad75869))
* **gnn:** train the position classifier the pipeline loads ([922937c](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/922937cf7921df77436f576d8b8175feae4f42ec))
* live API auth, track ID reuse, honest interrupts, calibration loading and dependency updates ([69e8eac](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/69e8eac21e800798079a8c8f4c9e43c408c0f725))
* **live:** require the API key on the live stream API ([0a4f19e](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/0a4f19efe6571617a53b937f0d4267e647067cc9))
* **mlflow:** create experiments at MLFLOW_ARTIFACT_LOCATION ([53e3777](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/53e3777ce7fc210c4bf69306452feeb0f49809e3))
* **pipeline:** report an interrupted run as incomplete ([217a377](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/217a377245ebae6f396896fbb9d8f798acdb2c38))
* read the package version from installed metadata ([9ff53a1](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/9ff53a1909b74c581dc2cfc9c77f7caef36997f8))
* **tactical:** skip players projected off the pitch instead of clipping them ([9f9966c](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/9f9966c49ffa7d772c2dde4e3ad60cd2fc4eb24f))
* **track:** stop recycling track IDs by default ([f7ead72](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/f7ead72ee81635d2053c95bf9bd450d12f2e439f))


### Documentation

* log the 2026-12-08 session ([a15465a](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/a15465ae976e0e9a247129ff0da3e9665f690052))
* re-run the README demo with the fixed tracker ([b223e10](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/b223e109572cb8002619e0c8d8ca151959072eae))
* score yolov8n, yolo11n and yolo26n on 50 checked frames ([bd09165](https://github.com/jayhemnani9910/fifa-soccer-ds/commit/bd09165d340c46ddd77ece03ca41bf50b6b83ccc))

## [Unreleased]

### Added

- SSRF-checked target validation and output-path containment.
- GNN inference, and a GitHub Pages site built from `docs/`.
- Regression tests for calibration, metrics, ONNX export, GNN training, metadata, safe model loading,
  tactical validation, team classification, YOLO fine-tuning and download limits.
- Tests that stop YouTube result assembly from reporting made-up fields.
- `docs/demo.gif`, this changelog, and a shorter contributing guide.

### Changed

- `pyproject.toml` is now the single source of dependency versions, and the ML stack is pinned
  together.
- Moved to Python 3.12.
- CI pins actions by digest, scopes permissions and installs all extras.
- Readiness reports the real state, and the API requires an explicit checkpoint.
- Kaggle authentication no longer runs at import time.
- Rewrote the README and corrected claims about features, including LoRA fine-tuning.

### Fixed

- Removed false-success paths and hardened artifact handling in `src`.
- Every documented `make` target works from a clean checkout.
- Fixed 19 findings from the October 2026 audit and dropped dead helpers.

### Removed

- Misleading one-off scripts and unused config.

### Security

- Bumped aiohttp, Pillow, cryptography, mlflow, pip and setuptools to clear `pip-audit` advisories.
- Stopped tracking `.env*` files other than `.env.example`.

## [0.1.0] - 2026-04-11

### Added

- First tagged version of the detection, tracking and graph pipeline.
- GitHub Pages deployment workflow.
- CI workflow, community files and repo metadata.

[Unreleased]: https://github.com/jayhemnani9910/fifa-soccer-ds/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jayhemnani9910/fifa-soccer-ds/releases/tag/v0.1.0
