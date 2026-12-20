//! The C surface, declared once.
//!
//! Mirrors `c_engine/bg_engine.h` and `c_inference/nn_eval.h` from the PureTD
//! fork. Every one of these declarations has to match the header exactly — a
//! wrong field order here does not crash, it silently evaluates the wrong
//! board, which is the failure mode this whole engine exists to avoid.
//!
//! [`verify_layout`] compares this file's sizes, field offsets and constants
//! with the ones the C compiler produced for the same headers (`c_check/layout.c`,
//! compiled by build.rs) and the engine refuses to start on any difference. What
//! it proves is the shape of the structs and the values of the constants. It
//! cannot prove that a field keeps its meaning when upstream changes what it
//! stores in it; the parity gate and the board-conversion tests cover that.

use std::ffi::CStr;
use std::mem::{offset_of, size_of};
use std::os::raw::{c_char, c_float, c_int};

pub const NUM_POINTS: usize = 24;
pub const NUM_FEATURES: usize = 196;
pub const MAX_MOVES_PER_PLAY: usize = 4;
pub const MAX_PLAYS: usize = 4096;
pub const NN_MAX_LAYERS: usize = 8;
pub const NN_PROB5_OUTPUTS: usize = 5;
/// `nn_eval.h`: the header's encoder-name field, NUL padding included.
pub const NN_ENCODER_NAME_MAX: usize = 64;

/// `nn_eval.h`: `NNModel::format_version` of a legacy "BGNN" file (no encoder
/// name) and of the "BGNV" format that carries one.
pub const NN_FORMAT_LEGACY: c_int = 1;
pub const NN_FORMAT_VERSION: c_int = 2;

/// `nn_eval.h`: `NNModel::output_mode` of a five-output probability network.
pub const NN_OUTPUT_PROB5: c_int = 2;

/// `bg_engine.h`: WHITE is the positive side.
pub const WHITE: c_int = 0;
pub const BLACK: c_int = 1;

pub const BAR_SENTINEL: c_int = -1;
pub const OFF_SENTINEL: c_int = -2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BoardState {
    /// `>0` = WHITE checkers on the point, `<0` = BLACK.
    pub points: [c_int; NUM_POINTS],
    /// Indexed by `WHITE` / `BLACK`.
    pub bar: [c_int; 2],
    pub off: [c_int; 2],
    pub turn: c_int,
}

impl Default for BoardState {
    fn default() -> Self {
        Self { points: [0; NUM_POINTS], bar: [0; 2], off: [0; 2], turn: WHITE }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Move {
    /// Point index 0-23, or [`BAR_SENTINEL`].
    pub src: c_int,
    /// Point index 0-23, or [`OFF_SENTINEL`].
    pub dst: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Play {
    pub moves: [Move; MAX_MOVES_PER_PLAY],
    pub num_moves: c_int,
    pub resulting_state: BoardState,
}

impl Default for Play {
    fn default() -> Self {
        Self {
            moves: [Move { src: 0, dst: 0 }; MAX_MOVES_PER_PLAY],
            num_moves: 0,
            resulting_state: BoardState::default(),
        }
    }
}

#[repr(C)]
pub struct NNModel {
    /// [`NN_FORMAT_LEGACY`] or [`NN_FORMAT_VERSION`].
    pub format_version: c_int,
    /// NUL-terminated name of the feature encoder the network was trained on;
    /// empty in a legacy file.
    pub encoder_name: [c_char; NN_ENCODER_NAME_MAX],
    pub num_hidden: c_int,
    pub input_size: c_int,
    pub activation: c_int,
    pub output_mode: c_int,
    pub hidden_sizes: [c_int; NN_MAX_LAYERS],
    pub weight: [*mut c_float; NN_MAX_LAYERS + 1],
    pub bias: [*mut c_float; NN_MAX_LAYERS + 1],
    pub layer_in: [c_int; NN_MAX_LAYERS + 1],
    pub layer_out: [c_int; NN_MAX_LAYERS + 1],
    pub buf_a: *mut c_float,
    pub buf_b: *mut c_float,
}

impl Default for NNModel {
    fn default() -> Self {
        Self {
            format_version: 0,
            encoder_name: [0; NN_ENCODER_NAME_MAX],
            num_hidden: 0,
            input_size: 0,
            activation: 0,
            output_mode: 0,
            hidden_sizes: [0; NN_MAX_LAYERS],
            weight: [std::ptr::null_mut(); NN_MAX_LAYERS + 1],
            bias: [std::ptr::null_mut(); NN_MAX_LAYERS + 1],
            layer_in: [0; NN_MAX_LAYERS + 1],
            layer_out: [0; NN_MAX_LAYERS + 1],
            buf_a: std::ptr::null_mut(),
            buf_b: std::ptr::null_mut(),
        }
    }
}

impl NNModel {
    /// The encoder name `nn_load` read, as text. A name that is not valid UTF-8
    /// is returned lossily, because the only use is to compare it with a known
    /// name and to show it in a refusal.
    pub fn encoder_name(&self) -> String {
        // SAFETY: nn_load leaves the field NUL-terminated (it rejects a name
        // without a terminator), and `Default` zero-fills it.
        let name = unsafe { CStr::from_ptr(self.encoder_name.as_ptr()) };
        name.to_string_lossy().into_owned()
    }
}

extern "C" {
    pub fn board_init(state: *mut BoardState);
    pub fn board_is_game_over(state: *const BoardState) -> c_int;
    pub fn board_winner(state: *const BoardState) -> c_int;
    pub fn board_switch_turn(state: *mut BoardState);
    pub fn encode_state(state: *const BoardState, features: *mut c_float);

    pub fn get_legal_plays_encoded(
        state: *const BoardState,
        d1: c_int,
        d2: c_int,
        plays: *mut Play,
        max_plays: c_int,
        encoded_features: *mut c_float,
    ) -> c_int;

    pub fn nn_load(model: *mut NNModel, path: *const c_char) -> c_int;
    pub fn nn_free(model: *mut NNModel);
    pub fn nn_forward(model: *const NNModel, input: *const c_float) -> c_float;
    pub fn nn_forward_prob5(
        model: *const NNModel,
        input: *const c_float,
        probs: *mut c_float,
    ) -> c_float;
}

extern "C" {
    // c_check/layout.c: the C compiler's view of the structs and constants
    // above, as a table of named numbers.
    fn puretd_layout_count() -> usize;
    fn puretd_layout_name(index: usize) -> *const c_char;
    fn puretd_layout_value(index: usize) -> usize;
}

macro_rules! constant_entry {
    ($name:ident) => {
        (stringify!($name), $name as isize as usize)
    };
}

macro_rules! size_entry {
    ($type:ty) => {
        (concat!("sizeof(", stringify!($type), ")"), size_of::<$type>())
    };
}

macro_rules! offset_entry {
    ($type:ty, $field:ident) => {
        (
            concat!("offsetof(", stringify!($type), ".", stringify!($field), ")"),
            offset_of!($type, $field),
        )
    };
}

/// Every number this file claims about the C side, named exactly as
/// `c_check/layout.c` names them.
fn rust_layout() -> Vec<(&'static str, usize)> {
    vec![
        constant_entry!(NUM_POINTS),
        constant_entry!(NUM_FEATURES),
        constant_entry!(MAX_MOVES_PER_PLAY),
        constant_entry!(MAX_PLAYS),
        constant_entry!(WHITE),
        constant_entry!(BLACK),
        constant_entry!(BAR_SENTINEL),
        constant_entry!(OFF_SENTINEL),
        constant_entry!(NN_MAX_LAYERS),
        constant_entry!(NN_PROB5_OUTPUTS),
        constant_entry!(NN_ENCODER_NAME_MAX),
        constant_entry!(NN_FORMAT_LEGACY),
        constant_entry!(NN_FORMAT_VERSION),
        constant_entry!(NN_OUTPUT_PROB5),
        size_entry!(BoardState),
        offset_entry!(BoardState, points),
        offset_entry!(BoardState, bar),
        offset_entry!(BoardState, off),
        offset_entry!(BoardState, turn),
        size_entry!(Move),
        offset_entry!(Move, src),
        offset_entry!(Move, dst),
        size_entry!(Play),
        offset_entry!(Play, moves),
        offset_entry!(Play, num_moves),
        offset_entry!(Play, resulting_state),
        size_entry!(NNModel),
        offset_entry!(NNModel, format_version),
        offset_entry!(NNModel, encoder_name),
        offset_entry!(NNModel, num_hidden),
        offset_entry!(NNModel, input_size),
        offset_entry!(NNModel, activation),
        offset_entry!(NNModel, output_mode),
        offset_entry!(NNModel, hidden_sizes),
        offset_entry!(NNModel, weight),
        offset_entry!(NNModel, bias),
        offset_entry!(NNModel, layer_in),
        offset_entry!(NNModel, layer_out),
        offset_entry!(NNModel, buf_a),
        offset_entry!(NNModel, buf_b),
    ]
}

/// The C side's table, in its own order.
fn c_layout() -> Result<Vec<(String, usize)>, String> {
    // SAFETY: the three functions are pure lookups into a static table; a name
    // pointer is either NULL (index out of range) or a NUL-terminated literal.
    let count = unsafe { puretd_layout_count() };
    let mut entries = Vec::with_capacity(count);
    for index in 0..count {
        let name = unsafe { puretd_layout_name(index) };
        if name.is_null() {
            return Err(format!("the C layout table has no name at index {index} of {count}"));
        }
        let name = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
        entries.push((name, unsafe { puretd_layout_value(index) }));
    }
    Ok(entries)
}

/// Compare the Rust mirror with the C compiler's layout. Run before any weights
/// are loaded, so a mismatch is reported as itself and not as a model that
/// evaluates nonsense. Every disagreement is listed, not only the first.
pub fn verify_layout() -> Result<(), String> {
    compare_layouts(&rust_layout(), &c_layout()?)
}

fn compare_layouts(
    rust_entries: &[(&str, usize)],
    c_entries: &[(String, usize)],
) -> Result<(), String> {
    let mut problems = Vec::new();

    for (name, rust_value) in rust_entries {
        match c_entries.iter().find(|(c_name, _)| c_name == name) {
            None => problems.push(format!("{name}: declared in Rust, absent from the C table")),
            Some((_, c_value)) if c_value != rust_value => {
                problems.push(format!("{name}: Rust has {rust_value}, C has {c_value}"));
            }
            Some(_) => {}
        }
    }
    for (c_name, _) in c_entries {
        if !rust_entries.iter().any(|(name, _)| name == c_name) {
            problems.push(format!("{c_name}: in the C table, not mirrored in Rust"));
        }
    }

    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "src/ffi.rs no longer matches PureTD's C headers ({} difference{}): {}",
            problems.len(),
            if problems.len() == 1 { "" } else { "s" },
            problems.join("; ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_mirror_matches_the_c_layout() {
        if let Err(message) = verify_layout() {
            panic!("{message}");
        }
    }

    #[test]
    fn the_c_table_is_not_empty() {
        // A table that came back empty would make the check above vacuous.
        let entries = c_layout().expect("the C layout table must be readable");
        assert!(entries.len() >= rust_layout().len());
    }

    #[test]
    fn a_wrong_offset_is_reported_by_name() {
        // The comparison has to be able to fail: hand it a C table in which one
        // offset differs and expect exactly that entry in the message.
        let rust = rust_layout();
        let mut c = c_layout().expect("the C layout table must be readable");
        let tampered = c
            .iter_mut()
            .find(|(name, _)| name == "offsetof(NNModel.input_size)")
            .expect("the C table lists NNModel.input_size");
        tampered.1 += size_of::<c_int>();

        let message = compare_layouts(&rust, &c).expect_err("a tampered table must be refused");
        assert!(message.contains("1 difference"), "{message}");
        assert!(message.contains("offsetof(NNModel.input_size)"), "{message}");
    }

    #[test]
    fn a_field_missing_on_either_side_is_reported() {
        let rust = rust_layout();
        let mut c = c_layout().expect("the C layout table must be readable");
        c.retain(|(name, _)| name != "offsetof(NNModel.encoder_name)");
        let message = compare_layouts(&rust, &c).expect_err("a missing entry must be refused");
        assert!(message.contains("absent from the C table"), "{message}");

        let c = c_layout().expect("the C layout table must be readable");
        let short: Vec<_> = rust.into_iter().filter(|(name, _)| *name != "sizeof(Play)").collect();
        let message = compare_layouts(&short, &c).expect_err("an unmirrored entry must be refused");
        assert!(message.contains("not mirrored in Rust"), "{message}");
    }
}
