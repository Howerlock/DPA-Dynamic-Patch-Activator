# Build and verify

## Prebuilt release

Download a matching archive and `SHA256SUMS` from the project's GitHub Releases page. Verify the exact selected file. A digest checks integrity. Obtain it through a trusted channel.

```bash
file=dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
grep -F "  $file" SHA256SUMS | sha256sum -c -
tar -xzf "$file"
cd dpa-0.5.0-host
./install.sh --check
./dpa demo
./dpa license
```

The self-test reports 0 → 16 → 0 and works offline without a model. Installation is optional. `./install.sh` installs for the current user. Use the matching kit's `./install.sh --uninstall` to remove an unchanged installation. If an older candidate occupies the same location, uninstall that candidate first or use another `--prefix`.

## Build only the trainer

From the root of this checkout, with CMake 3.20+, a C++20 compiler, GNU coreutils, Bash, Python 3.11+ and OpenSSL development files, select a new directory outside the checkout.

```bash
bash trainer/build.sh ../dpa-trainer-local
cd ../dpa-trainer-local
./dpa-trainer --help
```

No llama.cpp source or running server is needed. Follow the [trainer guide](../trainer/README.md) for CPU setup and training.

## Rebuild host and trainer archives

The reference environment used Debian 12 with GCC 12.2, OpenSSL 3, CMake, GNU tar, gzip, Python 3.11, Bash and GNU coreutils. Obtain clean llama.cpp source trees from the upstream commits below. Place them side by side in the indicated directories under `HEADER_ROOT`.

| Subdirectory | Upstream commit |
|---|---|
| b13368-src | [7b923e60af99239b876f33c192b736623ab573cf](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf) |
| b13815-src | [68ce80193ffd7c679953756ccc2c1d6486b7ad9d](https://github.com/ggml-org/llama.cpp/tree/68ce80193ffd7c679953756ccc2c1d6486b7ad9d) |

From this repository's root run the following using your absolute header path.

```bash
bash tools/package.sh "$HEADER_ROOT" ../dpa-dist
(cd ../dpa-dist && sha256sum -c SHA256SUMS)
```

The build verifies the upstream header checksums and builds only DPA components. The two archives contain sources and internal manifests. Changes to the toolchain can change the binaries. A prebuilt RU Smoke bank is optional. From the checkout, use
`bash tools/package-ru.sh /path/to/extracted/trainer ../dpa-smoke` after trainer setup.
This generates the example on CPU, checks the three activations and packages
only the bank, its inputs, results, client and notices. The temporary
model stays out of the archive.

## Test a change

For the ABI test on a local compiler use `bash tools/test.sh`. For the full HTTP round trip, see [RU Smoke](RU_SMOKE.md). For a new host build, qualify the exact version with a control run and tests for cancellation, domain isolation, cache reuse and revision changes before adding it to the table.
