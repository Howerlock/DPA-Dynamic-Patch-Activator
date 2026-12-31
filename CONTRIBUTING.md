# Contributing

Start with [the architecture](docs/ARCHITECTURE.md) and [build instructions](docs/BUILD.md).
Small changes with a reproducible case are easiest to review.

1. Describe the host, build, model profile and observed result. Use synthetic inputs and compare with an unmodified host.
2. Preserve per-request selection, host arguments and user configuration. Reject unsupported combinations explicitly.
3. Run `bash tools/test.sh` and the checks relevant to the adapter. Report what remains untested, especially GPU paths.
4. Keep private prompts, datasets, checkpoints, customer artifacts, compiled files and bank weights out of Git. Add a minimal generator when a fixture is necessary.
5. Preserve notices. Submit only code and documentation you have the right to contribute under MPL-2.0.

See [security reporting](SECURITY.md) for sensitive issues and [bank requests](docs/BANKS.md) for custom training.
