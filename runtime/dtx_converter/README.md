# DTX converter bundle

`convert.mjs` runs on Node.js 18 or later using only Node built-ins. The worker
sends a JSON request on stdin with `midi_path`, `title`, `bpm`, `decoded_frames`,
and `sample_rate`. The bridge returns the serialized chart, effective BPM,
conversion diagnostics, and final measure as JSON on stdout. Failures go to
stderr and return a nonzero exit status.

## Upstream notice

The bundle incorporates source from cwchanap/DTXWeb at revision
`2e5c132890c0196eec9ab45ce17d0f24baeb3f5e`. `UPSTREAM.sha256` lists the original
source digests relative to `packages/common/src/lib`, staged under `upstream/`.
The revision does not provide a separate license or notice file. [Pinned DTXWeb source](https://github.com/cwchanap/DTXWeb/tree/2e5c132890c0196eec9ab45ce17d0f24baeb3f5e/packages/common/src/lib)

`convert.ts` calls upstream `parseMidi`, `midiToDtx`, and `DTXFile.toDtxText`.
It supplies the package's WAV definitions and BGM trigger, extends the chart
through the last bar covered by decoded audio, and normalizes line endings to LF.

## Regenerate

Run from the Crux repository root on Linux x86-64 with Bash, curl, tar, and
`sha256sum`.

```sh
bash runtime/dtx_converter/regenerate.sh
git diff -- runtime/dtx_converter/convert.mjs
```

The script verifies the upstream source digests and downloads the npm
`@esbuild/linux-x64` version `0.25.12` tarball by exact URL and SHA-256 digest.
It extracts the build-time binary and bundles the sources as Node ESM. [esbuild MIT license](https://github.com/evanw/esbuild/blob/v0.25.12/LICENSE.md)
