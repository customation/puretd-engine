//! Compiles PureTD's C move generator and network forward pass into this binary.
//!
//! The engine is Alexander Strehl's C, unmodified — `bg_engine.c` generates the
//! legal plays and encodes the network's inputs, `nn_eval.c` runs the forward
//! pass over weights exported by `export_weights.py`. PyTorch produces those
//! weights on a build machine and never ships.
//!
//! The sources come from our fork rather than being vendored, so upstream fixes
//! arrive by pulling the fork instead of by hand-copying files that then drift.
//! PURETD_SRC overrides the location for CI, where the checkout is elsewhere.
//!
//! Besides upstream's two files this compiles `c_check/layout.c`, which is ours:
//! it reports the C compiler's own struct sizes and field offsets so the engine
//! can prove at startup that `src/ffi.rs` mirrors them.

use std::path::PathBuf;

/// Our own C, living in this repository rather than in upstream's tree.
const LAYOUT_SOURCE: &str = "c_check/layout.c";

/// What `cc::Build::std` maps to `/std:c11` for cl.exe.
const MSVC_C_STANDARD: &str = "c11";

fn main() {
    let src = std::env::var("PURETD_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../backgammon-ai-engine"));

    let engine = src.join("c_engine");
    let inference = src.join("c_inference");

    for file in ["c_engine/bg_engine.c", "c_inference/nn_eval.c"] {
        let path = src.join(file);
        assert!(
            path.exists(),
            "PureTD source not found at {}. Clone customation/backgammon-ai-engine \
             beside this repository, or set PURETD_SRC to its checkout.",
            path.display()
        );
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let layout = PathBuf::from(LAYOUT_SOURCE);
    println!("cargo:rerun-if-changed={}", layout.display());

    let mut build = cc::Build::new();
    build
        .file(engine.join("bg_engine.c"))
        .file(inference.join("nn_eval.c"))
        .file(&layout)
        .include(&engine)
        .include(&inference)
        .opt_level(2)
        // Upstream's own warnings are upstream's business; we compile their
        // code as they wrote it and do not patch it to silence anything.
        .warnings(false);

    // bg_engine.c keeps its move-generation table in a C11 `_Thread_local`.
    // MSVC compiles C as C89-plus-extensions unless asked for C11, and without
    // the flag it rejects the keyword. gcc and clang already default to a
    // standard that has it, and forcing a strict `-std=c11` on them would hide
    // POSIX declarations upstream may rely on, so the flag is MSVC's alone.
    if build.get_compiler().is_like_msvc() {
        build.std(MSVC_C_STANDARD);
    }

    build.compile("puretd");

    println!("cargo:rerun-if-env-changed=PURETD_SRC");
}
