//! A network's loss on held-out positions, with the target and loss bullet trains on, so
//! the numbers compare with its training loss and between checkpoints.

use super::network::{EVAL_SCALE, Network};
use crate::datagen::TrainingPosition;
use crate::eval::Evaluator;
use crate::game_runner::Outcome;
use crate::types::Color;
use std::fmt;

/// Share of the target taken from the game result rather than the search score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WdlShare(f32);

impl WdlShare {
    /// The trainer's default. On 131M positions 0.4 beat 0.25, 0.6 and 0.75 in self-play.
    pub const DEFAULT: Self = Self(0.4);

    /// `None` unless `share` is within 0..=1.
    pub fn new(share: f32) -> Option<Self> {
        (0.0..=1.0).contains(&share).then_some(Self(share))
    }

    pub const fn get(self) -> f32 {
        self.0
    }
}

impl fmt::Display for WdlShare {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Squared error between the network's win chance and the blended target, both from the
/// side to move's point of view.
pub fn position_loss(net: &Network, position: &TrainingPosition, wdl: WdlShare) -> f64 {
    let cp = net.evaluate(&mut net.new_state(), position.board.position_view());
    let prediction = win_chance(f64::from(cp));
    (prediction - target(position, wdl)).powi(2)
}

fn target(position: &TrainingPosition, wdl: WdlShare) -> f64 {
    let turn = position.board.turn();
    let result = Outcome::of(position.result, turn).points();
    let white_score = f64::from(position.score);
    let score = match turn {
        Color::White => white_score,
        Color::Black => -white_score,
    };
    let share = f64::from(wdl.get());
    share * result + (1.0 - share) * win_chance(score)
}

/// Bullet's sigmoid of centipawns over the evaluation scale.
fn win_chance(cp: f64) -> f64 {
    1.0 / (1.0 + (-cp / f64::from(EVAL_SCALE)).exp())
}

#[cfg(test)]
mod tests {
    use super::super::network::tests::{FirstLayer, StackWeights, net_bytes};
    use super::*;
    use crate::board::Board;
    use crate::game_runner::GameResult;
    use crate::types::Centipawns;

    const TOLERANCE: f64 = 1e-12;

    /// Evaluates every position as level, so its win chance is exactly one half.
    fn level_net() -> Network {
        Network::from_bytes(&net_bytes(FirstLayer::ZERO, |_| StackWeights::zero())).unwrap()
    }

    fn position(fen: &str, score: i32, result: GameResult) -> TrainingPosition {
        TrainingPosition {
            board: Board::from_fen(fen).unwrap(),
            score: Centipawns::new(score),
            result,
        }
    }

    const WHITE_TO_MOVE: &str = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1";
    const BLACK_TO_MOVE: &str = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1";

    #[test]
    fn a_prediction_equal_to_the_target_has_no_loss() {
        let drawn = position(WHITE_TO_MOVE, 0, GameResult::Draw);

        let loss = position_loss(&level_net(), &drawn, WdlShare::DEFAULT);

        assert!(loss.abs() < TOLERANCE, "{loss}");
    }

    #[test]
    fn a_full_result_share_ignores_the_score() {
        let won = position(WHITE_TO_MOVE, -900, GameResult::WhiteWin);

        let loss = position_loss(&level_net(), &won, WdlShare::new(1.0).unwrap());

        assert!((loss - 0.25).abs() < TOLERANCE, "{loss}");
    }

    #[test]
    fn black_to_move_sees_the_score_from_its_own_side() {
        let white_ahead = position(BLACK_TO_MOVE, EVAL_SCALE, GameResult::Draw);

        let loss = position_loss(&level_net(), &white_ahead, WdlShare::new(0.0).unwrap());

        let black_chance = 1.0 / (1.0 + 1.0_f64.exp());
        assert!(
            (loss - (0.5 - black_chance).powi(2)).abs() < TOLERANCE,
            "{loss}"
        );
    }

    #[test]
    fn black_to_move_sees_the_result_from_its_own_side() {
        let black_won = position(BLACK_TO_MOVE, 0, GameResult::BlackWin);
        let share = WdlShare::new(0.5).unwrap();

        let loss = position_loss(&level_net(), &black_won, share);

        let target: f64 = 0.5 * 1.0 + 0.5 * 0.5;
        assert!((loss - (0.5 - target).powi(2)).abs() < TOLERANCE, "{loss}");
    }

    #[test]
    fn shares_outside_zero_to_one_are_refused() {
        assert_eq!(WdlShare::new(-0.1), None);
        assert_eq!(WdlShare::new(1.5), None);
        assert_eq!(WdlShare::new(1.0).map(WdlShare::get), Some(1.0));
    }
}
