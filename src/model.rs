//! Loading PureTD's weights and asking them questions.
//!
//! The network answers one question: how does this position end when it is
//! played out without the doubling cube. Everything about the cube — the
//! cubeful equity of a position, the no-double / take / pass equities of a
//! cube decision, and the equity a play is ranked by under a cube and a match
//! score — is the `janowski-cube` crate's mathematics applied to those five
//! probabilities. Results are therefore "PureTD's probabilities with Janowski
//! cube mathematics": PureTD's own cubeful model, which learns doubling as
//! actions inside the RL, is not what is consulted here.
//!
//! One thing is deliberately NOT done here: lookahead. One forward pass per
//! candidate, which is gnubg's 0-ply and XG's 1-ply. PureTD ships an n-ply
//! search in `c_engine/bg_nply.c`; wiring it up is its own piece of work with
//! its own parity gate, not something to slip in.

use std::ffi::CString;
use std::path::{Path, PathBuf};

use bep_protocol::contract::{
    CubeEvaluation, MoveAnalysis, MoveHint, MovesEvaluation, PositionEvaluation,
};
use bep_protocol::gnubg_ids::{position_id_storage_base64, Board, MatchContext};
use bep_protocol::notation;
use janowski_cube::bep as cube;

use crate::board::{opponents_view, to_puretd};
use crate::ffi::{self, BoardState, Play, BAR_SENTINEL, MAX_PLAYS, NN_FORMAT_LEGACY,
    NN_FORMAT_VERSION, NN_OUTPUT_PROB5, NN_PROB5_OUTPUTS, NUM_FEATURES, OFF_SENTINEL};

/// Where the weights are, when nothing says otherwise: beside the executable,
/// which is how the installed pack lays an engine out.
const DEFAULT_WEIGHTS: &str = "puretd.bin";
const WEIGHTS_ENV: &str = "PURETD_WEIGHTS";

/// The one feature encoder this engine implements: `encode_state` in
/// `bg_engine.c`, the 196-float view from the side on roll. A network trained on
/// any other encoder would be fed the wrong features and answer confidently.
const SUPPORTED_ENCODER: &str = "perspective196";

/// How a loaded file was found to match [`SUPPORTED_ENCODER`].
#[derive(Debug, PartialEq, Eq)]
enum EncoderMatch {
    /// A format-2 file that names the encoder.
    Named,
    /// A format-1 file, which names nothing; accepted by input width alone.
    LegacyByWidth,
}

/// `nn_forward_prob5` returns these five, already sigmoid'd and clamped so the
/// nested events cannot contradict each other.
struct Probabilities {
    win: f64,
    win_gammon: f64,
    win_backgammon: f64,
    lose_gammon: f64,
    lose_backgammon: f64,
}

impl Probabilities {
    /// The same five numbers as the cube mathematics takes them. PureTD clamps
    /// its outputs into range, so a refusal here means the weights or the
    /// forward pass are broken, and it is reported rather than patched over.
    fn for_cube(&self) -> Result<janowski_cube::Probabilities, String> {
        janowski_cube::Probabilities::new(
            self.win,
            self.win_gammon,
            self.win_backgammon,
            self.lose_gammon,
            self.lose_backgammon,
        )
        .map_err(|e| format!("the network's output is not usable: {e}"))
    }
}

pub struct Engine {
    model: ffi::NNModel,
    input: Vec<f32>,
}

impl Engine {
    pub fn from_env() -> Result<Self, String> {
        let path = match std::env::var(WEIGHTS_ENV) {
            Ok(value) if !value.is_empty() => PathBuf::from(value),
            _ => beside_executable(DEFAULT_WEIGHTS)?,
        };
        Self::load(&path)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!(
                "weights not found at {}. Point {WEIGHTS_ENV} at a .bin exported by \
                 export_weights.py, or place {DEFAULT_WEIGHTS} beside the executable.",
                path.display()
            ));
        }
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| format!("weights path {} is not usable as a C string", path.display()))?;

        // Before any model exists: if the Rust mirror of the C structs is wrong,
        // nothing read through it can be believed.
        ffi::verify_layout()?;

        let mut model = ffi::NNModel::default();
        // SAFETY: `model` is owned and correctly shaped; `c_path` is a valid
        // NUL-terminated string that outlives the call.
        let rc = unsafe { ffi::nn_load(&mut model, c_path.as_ptr()) };
        if rc != 0 {
            return Err(format!("{} is not a BGNN model file", path.display()));
        }
        match check_model(&model, path) {
            Ok(EncoderMatch::Named) => {}
            Ok(EncoderMatch::LegacyByWidth) => eprintln!(
                "puretd-engine: {} is a legacy format-{NN_FORMAT_LEGACY} file with no encoder \
                 name; accepted as {SUPPORTED_ENCODER} because its input width is {NUM_FEATURES}",
                path.display()
            ),
            Err(message) => {
                // SAFETY: nn_load succeeded, so the model owns allocations to release.
                unsafe { ffi::nn_free(&mut model) };
                return Err(message);
            }
        }
        let input_size = model.input_size as usize;

        Ok(Self { model, input: vec![0.0; input_size] })
    }

    fn probabilities(&mut self, state: &BoardState) -> Probabilities {
        // SAFETY: the buffer is at least the model's input size, checked at load.
        unsafe { ffi::encode_state(state, self.input.as_mut_ptr()) };
        self.forward()
    }

    fn forward(&mut self) -> Probabilities {
        let mut probs = [0.0f32; NN_PROB5_OUTPUTS];
        // SAFETY: model is loaded, input is input_size long, probs is 5 long.
        unsafe {
            ffi::nn_forward_prob5(&self.model, self.input.as_ptr(), probs.as_mut_ptr());
        }
        Probabilities {
            win: probs[0] as f64,
            win_gammon: probs[1] as f64,
            win_backgammon: probs[2] as f64,
            lose_gammon: probs[3] as f64,
            lose_backgammon: probs[4] as f64,
        }
    }

    pub fn evaluate_position(
        &mut self,
        board: &Board,
        context: &MatchContext,
    ) -> Result<PositionEvaluation, String> {
        let state = to_puretd(board);
        let p = self.probabilities(&state).for_cube()?;
        cube::position_evaluation(&p, board, context).map_err(|e| e.to_string())
    }

    pub fn evaluate_cube(
        &mut self,
        board: &Board,
        context: &MatchContext,
    ) -> Result<CubeEvaluation, String> {
        let state = to_puretd(board);
        let p = self.probabilities(&state).for_cube()?;
        cube::cube_evaluation(&p, board, context).map_err(|e| e.to_string())
    }

    pub fn evaluate_moves(
        &mut self,
        board: &Board,
        context: &MatchContext,
        position_id: &str,
        match_id: &str,
        die1: i32,
        die2: i32,
    ) -> Result<MovesEvaluation, String> {
        let ranked = self.ranked(board, context, position_id, match_id, die1, die2)?;
        Ok(MovesEvaluation {
            die1,
            die2,
            alternatives: ranked.into_iter().map(|(hint, _)| hint).collect(),
        })
    }

    /// The played move beside the best one. The played move is found by the
    /// position it leads to, not by its text: the same play is written many
    /// ways, and a text that merely fails to match must not be mistaken for
    /// some other move.
    pub fn analyze_move(
        &mut self,
        board: &Board,
        context: &MatchContext,
        position_id: &str,
        match_id: &str,
        die1: i32,
        die2: i32,
        played: &str,
    ) -> Result<MoveAnalysis, String> {
        let ranked = self.ranked(board, context, position_id, match_id, die1, die2)?;
        let reached = notation::other_side(
            &notation::apply(board, played).map_err(|e| format!("played move {played:?}: {e}"))?,
        );
        let best = ranked.first().map(|(hint, _)| hint.clone()).ok_or("no legal play to analyse")?;
        let played = ranked
            .iter()
            .find(|(_, resulting)| *resulting == reached)
            .map(|(hint, _)| hint.clone())
            .ok_or_else(|| format!("{played:?} is not a legal play of {die1}-{die2} in {position_id}"))?;
        Ok(MoveAnalysis { played, best })
    }

    /// Every legal play, best first, each with the position it leads to as
    /// the opponent sees it.
    fn ranked(
        &mut self,
        board: &Board,
        context: &MatchContext,
        position_id: &str,
        match_id: &str,
        die1: i32,
        die2: i32,
    ) -> Result<Vec<(MoveHint, Board)>, String> {
        if !(1..=6).contains(&die1) || !(1..=6).contains(&die2) {
            return Err(format!("dice {die1}-{die2} are not both 1..6"));
        }
        let state = to_puretd(board);

        let mut plays = vec![Play::default(); MAX_PLAYS];
        let mut features = vec![0.0f32; MAX_PLAYS * self.input.len()];
        // SAFETY: both buffers are MAX_PLAYS-sized as the C requires, and the
        // feature buffer is plays * input_size as documented in bg_engine.h.
        let count = unsafe {
            ffi::get_legal_plays_encoded(
                &state,
                die1,
                die2,
                plays.as_mut_ptr(),
                MAX_PLAYS as i32,
                features.as_mut_ptr(),
            )
        };
        if count < 0 {
            return Err("move generation overflowed".to_string());
        }

        let stride = self.input.len();
        let mut scored: Vec<(f64, Probabilities, usize)> = Vec::with_capacity(count as usize);
        for index in 0..count as usize {
            self.input.copy_from_slice(&features[index * stride..(index + 1) * stride]);
            let p = self.forward();
            // The encoded features describe the position AFTER the play, with
            // the opponent on roll, so the network's answer is from their side.
            // The play is worth what that leaves the opponent — cube, score and
            // all — negated, which is what "best play" has to be ranked in.
            let equity = cube::equity_after_move(
                &p.for_cube()?,
                &opponents_view(&plays[index].resulting_state),
                context,
            )
            .map_err(|e| e.to_string())?;
            scored.push((equity, p, index));
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let best_equity = scored.first().map(|s| s.0).unwrap_or(0.0);
        let storage_id = position_id_storage_base64(position_id).unwrap_or_default();
        Ok(scored
            .iter()
            .enumerate()
            .map(|(rank, (equity, p, index))| {
                let hint = MoveHint {
                    gnubg_position_id: storage_id.clone(),
                    gnubg_match_id: match_id.to_string(),
                    die1,
                    die2,
                    evaluation_engine_id: 0,
                    plies: 1,
                    rank: rank as i32 + 1,
                    move_notation: notation(&plays[*index]),
                    equity: *equity,
                    error_vs_best: best_equity - *equity,
                    // Reported from the MOVER's side, so the win/lose halves
                    // swap with the equity above.
                    win_prob: 1.0 - p.win,
                    win_gammon: p.lose_gammon,
                    win_backgammon: p.lose_backgammon,
                    lose_gammon: p.win_gammon,
                    lose_backgammon: p.win_backgammon,
                    evaluated_utc: now_utc(),
                };
                (hint, opponents_view(&plays[*index].resulting_state))
            })
            .collect())
    }
}

/// Decide whether a loaded model is one this engine can evaluate correctly:
/// a prob5 network, trained on the encoder `bg_engine.c` implements.
///
/// A format-2 file states its encoder and it has to be [`SUPPORTED_ENCODER`].
/// A format-1 file states nothing, so there is no name to compare. Upstream's
/// own C API resolves such a file by input width (196 is `perspective196`, 200
/// is `cubeful_perspective196`), and this engine follows the same rule: a
/// legacy file of width 196 is accepted and reported on stderr, any other width
/// is refused.
fn check_model(model: &ffi::NNModel, path: &Path) -> Result<EncoderMatch, String> {
    if model.output_mode != NN_OUTPUT_PROB5 {
        return Err(format!(
            "{} is output_mode {} — this engine needs a prob5 model, because the \
             protocol reports win/gammon/backgammon probabilities and a single \
             equity scalar cannot be taken apart into them.",
            path.display(),
            model.output_mode
        ));
    }
    // The encoder writes NUM_FEATURES floats; a wider input would be left
    // partly zero and a narrower one would be overrun.
    if model.input_size != NUM_FEATURES as i32 {
        return Err(format!(
            "{} wants {} inputs; this engine's encoder produces {NUM_FEATURES}",
            path.display(),
            model.input_size
        ));
    }
    match model.format_version {
        NN_FORMAT_VERSION => {
            let name = model.encoder_name();
            if name == SUPPORTED_ENCODER {
                Ok(EncoderMatch::Named)
            } else {
                Err(format!(
                    "{} was trained on encoder {name:?}; this engine implements \
                     {SUPPORTED_ENCODER:?} only",
                    path.display()
                ))
            }
        }
        NN_FORMAT_LEGACY => Ok(EncoderMatch::LegacyByWidth),
        other => Err(format!("{} has unknown format version {other}", path.display())),
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: the model was loaded by nn_load and is freed exactly once.
        unsafe { ffi::nn_free(&mut self.model) };
    }
}

/// Standard notation for one play: `8/5 6/5`, `bar/20`, `6/off`.
fn notation(play: &Play) -> String {
    let point = |slot: i32| -> String {
        match slot {
            BAR_SENTINEL => "bar".to_string(),
            OFF_SENTINEL => "off".to_string(),
            // PureTD indexes 0..23; players count points 1..24.
            index => (index + 1).to_string(),
        }
    };
    (0..play.num_moves as usize)
        .map(|i| format!("{}/{}", point(play.moves[i].src), point(play.moves[i].dst)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The contract carries an evaluation timestamp; seconds are plenty and this
/// avoids a chrono dependency for one field.
fn now_utc() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = secs / 86_400;
    let rem = secs % 86_400;
    // Civil-from-days, Howard Hinnant's algorithm.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

fn beside_executable(name: &str) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate this executable: {e}"))?;
    let dir = exe
        .parent()
        .ok_or_else(|| "this executable has no parent directory".to_string())?;
    Ok(dir.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::raw::c_char;

    fn model(format_version: i32, encoder: &str, input_size: i32, output_mode: i32) -> ffi::NNModel {
        let mut model = ffi::NNModel::default();
        model.format_version = format_version;
        for (slot, byte) in model.encoder_name.iter_mut().zip(encoder.bytes()) {
            *slot = byte as c_char;
        }
        model.input_size = input_size;
        model.output_mode = output_mode;
        model
    }

    fn check(model: &ffi::NNModel) -> Result<EncoderMatch, String> {
        check_model(model, Path::new("test.bin"))
    }

    #[test]
    fn a_named_supported_encoder_is_accepted() {
        let m = model(NN_FORMAT_VERSION, SUPPORTED_ENCODER, 196, NN_OUTPUT_PROB5);
        assert_eq!(check(&m), Ok(EncoderMatch::Named));
    }

    #[test]
    fn another_encoder_is_refused_by_name() {
        let m = model(NN_FORMAT_VERSION, "cubeful_perspective196", 196, NN_OUTPUT_PROB5);
        let message = check(&m).expect_err("a different encoder must be refused");
        assert!(message.contains("cubeful_perspective196"), "{message}");
    }

    #[test]
    fn a_legacy_file_of_the_supported_width_is_accepted_as_legacy() {
        let m = model(NN_FORMAT_LEGACY, "", 196, NN_OUTPUT_PROB5);
        assert_eq!(check(&m), Ok(EncoderMatch::LegacyByWidth));
    }

    #[test]
    fn a_legacy_file_of_another_width_is_refused() {
        let m = model(NN_FORMAT_LEGACY, "", 200, NN_OUTPUT_PROB5);
        assert!(check(&m).is_err());
    }

    #[test]
    fn an_unknown_format_version_is_refused() {
        let m = model(3, SUPPORTED_ENCODER, 196, NN_OUTPUT_PROB5);
        assert!(check(&m).is_err());
    }

    #[test]
    fn a_model_that_is_not_prob5_is_refused() {
        let m = model(NN_FORMAT_VERSION, SUPPORTED_ENCODER, 196, 1);
        let message = check(&m).expect_err("an equity model must be refused");
        assert!(message.contains("prob5"), "{message}");
    }
}
