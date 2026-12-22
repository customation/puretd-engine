# puretd-engine

PureTD spoken as a [Backgammon Engine Protocol](https://github.com/customation/bep)
engine: JSON-RPC 2.0 over stdin/stdout, no Python at runtime.

The whole engine is one binary and one weights file — around **3.2 MB**
together (measured: a 0.93 MB Windows executable and a 2.25 MB `puretd.bin`).
PureTD trains in Python and exports a framework-independent `.bin`;
from there the move generator and the network forward pass are C, and PyTorch
never leaves the build machine. That matters because the desktop packs are
downloaded per user: a bundled Python runtime with PyTorch would be two orders
of magnitude larger than the thing it runs.

## Provenance and licence

The engine is Alexander Strehl's [PureTD](https://github.com/alexstrehl/puretd),
which moved there from `alexstrehl/backgammon-ai-engine` with rewritten history.
We keep a fork, [customation/backgammon-ai-engine](https://github.com/customation/backgammon-ai-engine),
and build from its `customation/parity-gate-puretd` branch: upstream's commit
8761df7 (2026-12-03) plus our parity gate, which only adds files. Its
`puretd-upstream` branch is an unmodified mirror of that upstream commit. Its C
sources are compiled in unmodified.

Upstream's `LICENSE` is the MIT License, copyright 2026 Alex Strehl, with
exceptions that name only files under `third_party_opponents/` (GPL-3.0-or-later
and MPL-2.0), which this engine does not compile. The licence text does not
single out the trained networks; read it at
<https://github.com/alexstrehl/puretd/blob/main/LICENSE>. Upstream's
`requirements.txt` lists `gnubg-nn` and `bgsage` as optional, benchmark-only
dependencies; neither is used to build or run this.

This wrapper is MIT too.

## What it answers

`describe` reports one level, `1ply` — a single forward pass with no lookahead,
which is what gnubg calls 0-ply and XG calls 1-ply. BEP declares the XG
convention.

The network gives five numbers for a position: the chances of winning, and of
winning or losing a gammon or a backgammon, when the game is played out without
the doubling cube. Everything about the cube is computed from those five by the
[`janowski-cube`](https://github.com/customation/backgammon-engine-protocol/tree/main/janowski-cube)
crate — Janowski's model for money play, and the same interpolation over the
Kazaross-XG2 match equity table for match play:

- `evaluateCube` answers with no-double, double/take and double/pass equities
  and the cube action, at any score up to 25-away;
- `evaluatePosition` reports the cubeful equity alongside the cubeless one;
- `evaluateMoves` and `analyzeMove` rank plays by what they are worth under
  the cube and the score in the match id, so gammons count for what they are
  worth at that score.

These are **PureTD's probabilities with Janowski cube mathematics**. PureTD's
own cubeful model, which learns doubling as actions inside the reinforcement
learner, is not consulted: it emits one equity scalar and no cube decision a
host could show.

A **prob5** model is required. The cubeful network emits one equity
scalar, which cannot populate the protocol's win/gammon/backgammon fields; the
engine refuses an equity-mode file with an explanation rather than reporting
zeros.

## Building

Needs the fork checked out beside this repository (or `PURETD_SRC` pointing at
it), a C compiler, and a Rust toolchain.

```
git clone https://github.com/customation/backgammon-ai-engine
git clone https://github.com/customation/puretd-engine
cd puretd-engine
cargo build --release
```

Then export a weights file and put it beside the binary as `puretd.bin`, or
point `PURETD_WEIGHTS` at one:

```
python ../backgammon-ai-engine/export_weights.py \
    ../backgammon-ai-engine/best_models/cubeless_prob5_512_512_256_256.pt \
    target/release/puretd.bin
```

## Correctness

Two things are asserted rather than assumed, because both failure modes are
silent — a wrong board or a wrong network produces confident evaluations of a
game nobody is playing.

- **The forward pass matches PyTorch.** `parity_check` in the fork runs the same
  four real positions through both and fails outside 1e-4. Measured on
  `cubeless_prob5_512_512_256_256.pt` (PyTorch 2.4.1, CPU): the largest
  difference is 2.0e-06, on the "blots everywhere" position (PyTorch
  0.41208744, C 0.41208947).
- **The Rust declarations match the C structs.** `build.rs` compiles
  `c_check/layout.c`, which reports `sizeof`, `offsetof` and the constants as the
  C compiler sees them in PureTD's headers. The engine compares that table with
  `src/ffi.rs` before it loads any weights and refuses to start on a difference,
  naming it. `cargo test` runs the same comparison. This checks shapes and
  constants; it cannot tell whether upstream has changed what a field means.
- **The network is the one the encoder was written for.** A weights file made by
  current upstream names its feature encoder, and the engine refuses anything but
  `perspective196`. A legacy format-1 file names nothing; it is accepted only at
  input width 196, which is how upstream's own C API resolves it, and the engine
  says so on stderr.
- **The board conversion matches PureTD's own.** `cargo test` decodes the
  opening Position ID and asserts the result is point-for-point identical to
  what `board_init` builds. A mirrored or shifted board is a legal position, so
  nothing else would catch it.

As an end-to-end check, the engine's best opening 3-1 is `8/5 6/5` — making the
five point, the most agreed-upon play in the game. The opening position's
equity from the daemon (0.07946753) agrees with PyTorch's (0.07946682) to
7.1e-07.
