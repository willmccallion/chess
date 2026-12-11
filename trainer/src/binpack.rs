//! Stockfish binpack training data: which of its positions to train on, and what its
//! scores mean.

use sfbinpack::TrainingDataEntry;
use sfbinpack::chess::r#move::MoveType;
use sfbinpack::chess::piecetype::PieceType;

/// Opening plies, left out as too often book moves.
const MIN_PLY: u16 = 16;
/// Scores beyond this are decided positions with little left to learn.
const MAX_SCORE: u16 = 10_000;

/// Score units per unit of the logistic that turns a score into the side to move's
/// expected result, fitted to the game results of Leela's converted data by
/// `binpack_stats` (on test80-2024-06-jun, 1.76B filtered positions).
pub const SCORE_SCALE: f32 = 279.0;

/// Whether `entry` is worth learning a static evaluation from: past the opening, not in
/// check, and with a quiet best move, since what a capture or promotion wins is not on the
/// board yet.
pub fn is_quiet_training_position(entry: &TrainingDataEntry) -> bool {
    entry.ply >= MIN_PLY
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= MAX_SCORE
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}
