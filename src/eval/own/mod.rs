//! Our own network, trained with bullet and loaded from a file at runtime.
//!
//! King-bucketed piece inputs and attacker-target threat inputs are summed into one
//! accumulator per perspective, multiplied pairwise and fed through a stack of small layers
//! chosen by piece count.

mod accumulator;
mod network;
mod validation;

pub use accumulator::{AccumulatorStack, active_features};
pub use network::{
    EVAL_SCALE, HIDDEN, KING_BUCKET_LAYOUT, KING_BUCKETS, L1, L1_INPUTS, L2, MAX_ACTIVE_THREATS,
    NetLoadError, Network, OUTPUT_BUCKETS, OutputBucket, PAIRS, PIECE_INPUTS, PIECE_SQUARE_INPUTS,
    Q_L1, QA, THREAT_INPUTS,
};
pub use validation::{WdlShare, position_loss};

use super::{Evaluator, IncrementalState, NetCache, PositionView};
use crate::types::{Centipawns, Color, Move};
use std::path::{Path, PathBuf};

/// Network path baked in at build time from `CHESS_NNUE_OWN`, if it was set.
pub fn default_net_path() -> PathBuf {
    PathBuf::from(option_env!("CHESS_NNUE_OWN").unwrap_or_default())
}

struct Loaded {
    net: Network,
    path: PathBuf,
}

static LOADED: NetCache<Loaded> = NetCache::new();

/// The network in `path`, read from it unless this process already has.
pub fn load(path: &Path) -> Result<&'static Network, String> {
    let read = || {
        if path.as_os_str().is_empty() {
            return Err(
                "no network file: pass --own-net, set the OwnEvalFile option, or build with CHESS_NNUE_OWN set"
                    .to_string(),
            );
        }
        let net = Network::load(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Loaded {
            net,
            path: path.to_path_buf(),
        })
    };
    let known = LOADED.get_or_read(|known| known.path == path, read)?;
    Ok(&known.net)
}

impl Evaluator for Network {
    type State = AccumulatorStack;

    fn new_state(&self) -> AccumulatorStack {
        AccumulatorStack::new()
    }

    fn evaluate(&self, state: &mut AccumulatorStack, position: PositionView) -> Centipawns {
        let bucket = OutputBucket::for_pieces(position.occupied.count_ones());
        let sums = state.current(self, position);
        let side = |color: Color| &sums[color as usize];
        self.output(side(position.turn), side(position.turn.other()), bucket)
    }
}

impl IncrementalState for AccumulatorStack {
    #[inline]
    fn push_move(&mut self, before: PositionView, m: Move) {
        Self::push_move(self, before, m);
    }

    #[inline]
    fn pop_move(&mut self) {
        Self::pop_move(self);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests {
    use super::accumulator::{KingView, feature_index};
    use super::network::Column;
    use super::network::tests::{FirstLayer, net_bytes, varied_stack};
    use super::*;
    use crate::board::Board;
    use crate::eval::full_threats::active_threat_features;
    use crate::types::{MoveList, PieceKind};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// A small pseudo-random weight for input `a` and accumulator lane `b`.
    const fn weight(a: usize, b: usize) -> i16 {
        ((a * 7919 + b * 104_729) % 61) as i16 - 30
    }

    /// A network with small pseudo-random weights, so every feature matters.
    fn random_net() -> Network {
        let bytes = net_bytes(
            FirstLayer {
                feature: weight,
                threat: |a, b| (weight(a, b + 1) / 2) as i8,
                bias: |h| weight(h, 3) + 60,
            },
            varied_stack,
        );
        Network::from_bytes(&bytes).unwrap()
    }

    fn refreshed_eval(net: &Network, board: &Board) -> Centipawns {
        net.evaluate(&mut net.new_state(), board.position_view())
    }

    #[test]
    fn features_with_the_king_in_the_first_bucket_follow_chess768() {
        let white_view = KingView::new(Color::White, 0);
        let black_view = KingView::new(Color::Black, 56);

        let white_pawn_e2 =
            feature_index(Color::White, white_view, Color::White, PieceKind::Pawn, 12);
        let white_pawn_e2_for_black =
            feature_index(Color::Black, black_view, Color::White, PieceKind::Pawn, 12);
        let black_king_e8_for_black =
            feature_index(Color::Black, black_view, Color::Black, PieceKind::King, 60);

        assert_eq!(white_pawn_e2, 12);
        assert_eq!(white_pawn_e2_for_black, 384 + 52);
        assert_eq!(black_king_e8_for_black, 5 * 64 + 4);
    }

    #[test]
    fn a_king_on_the_right_half_mirrors_files_and_picks_its_bucket() {
        let e1 = 4;
        let e8 = 60;
        let white_view = KingView::new(Color::White, e1);

        let white_pawn_e2 =
            feature_index(Color::White, white_view, Color::White, PieceKind::Pawn, 12);

        // e1 folds onto d1, the layout's fourth entry; e2 mirrors onto d2.
        assert_eq!(
            white_pawn_e2,
            PIECE_SQUARE_INPUTS * KING_BUCKET_LAYOUT[3] + 11
        );
        assert_eq!(KingView::new(Color::Black, e8), white_view);
    }

    #[test]
    fn a_king_on_the_third_rank_uses_that_squares_bucket() {
        let a3 = 16;
        let view = KingView::new(Color::White, a3);

        let white_pawn_a2 = feature_index(Color::White, view, Color::White, PieceKind::Pawn, 8);

        assert_eq!(
            white_pawn_a2,
            PIECE_SQUARE_INPUTS * KING_BUCKET_LAYOUT[8] + 8
        );
    }

    #[test]
    fn the_test_network_tells_positions_apart() {
        let net = random_net();
        let fens = [
            crate::types::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K2Q w - - 0 1",
        ];

        let evals: std::collections::HashSet<i32> = fens
            .iter()
            .map(|fen| refreshed_eval(&net, &Board::from_fen(fen).unwrap()).get())
            .collect();

        assert_eq!(evals.len(), fens.len(), "{evals:?}");
    }

    #[test]
    fn incremental_evaluation_matches_a_fresh_one_along_random_games() {
        let net = random_net();
        let mut rng = StdRng::seed_from_u64(7);
        for _game in 0..20 {
            let mut board = Board::from_fen(crate::types::START_FEN).unwrap();
            let mut state = net.new_state();
            for _ply in 0..120 {
                let incremental = net.evaluate(&mut state, board.position_view());
                assert_eq!(
                    incremental,
                    refreshed_eval(&net, &board),
                    "{}",
                    board.to_fen()
                );
                let mut moves = MoveList::new();
                board.generate_legal_moves(&mut moves);
                if moves.is_empty() {
                    break;
                }
                let m = moves.get(rng.gen_range(0..moves.len()));
                state.push_move(board.position_view(), m);
                board.make_move(m);
            }
        }
    }

    #[test]
    fn evaluating_after_several_unevaluated_moves_matches_a_fresh_evaluation() {
        let net = random_net();
        let mut rng = StdRng::seed_from_u64(11);
        for _game in 0..20 {
            let mut board = Board::from_fen(crate::types::START_FEN).unwrap();
            let mut state = net.new_state();
            for ply in 0..120 {
                if ply % 4 == 0 {
                    let incremental = net.evaluate(&mut state, board.position_view());
                    assert_eq!(
                        incremental,
                        refreshed_eval(&net, &board),
                        "{}",
                        board.to_fen()
                    );
                }
                let mut moves = MoveList::new();
                board.generate_legal_moves(&mut moves);
                if moves.is_empty() {
                    break;
                }
                let m = moves.get(rng.gen_range(0..moves.len()));
                state.push_move(board.position_view(), m);
                board.make_move(m);
            }
        }
    }

    #[test]
    fn king_moves_that_change_view_on_one_half_evaluate_as_a_fresh_evaluation() {
        let net = random_net();
        // Kb1-b2 and Kb2-c3 change White's king bucket without leaving files a–d, as Kg8-f8
        // does Black's on the mirrored half; Kf8-e8 stays mirrored. The knight's return
        // after the king move needs undoing in order to find where the pieces stood.
        let lines: [&[&str]; 4] = [
            &["a2a3", "h7h6", "b1b2", "h6h5"],
            &["b1b2"],
            &["b1b2", "g8f8", "b2c3", "f8e8"],
            &["b1b2", "c6d4", "a2a3", "d4c6"],
        ];
        for line in lines {
            let mut board =
                Board::from_fen("6k1/pp3ppp/2n1b3/8/8/3NB3/P4PPP/1K6 w - - 0 1").unwrap();
            let mut state = net.new_state();
            net.evaluate(&mut state, board.position_view());
            for uci in line {
                let m = crate::uci_io::parse_uci_move(&board, uci).unwrap();
                state.push_move(board.position_view(), m);
                board.make_move(m);
            }

            let incremental = net.evaluate(&mut state, board.position_view());

            assert_eq!(incremental, refreshed_eval(&net, &board), "{line:?}");
        }
    }

    #[test]
    fn a_cloned_state_evaluates_its_position_and_earlier_ones_as_a_fresh_one_does() {
        let net = random_net();
        let mut rng = StdRng::seed_from_u64(5);
        let mut board = Board::from_fen(crate::types::START_FEN).unwrap();
        let mut state = net.new_state();
        let mut line = Vec::new();
        for _ply in 0..40 {
            net.evaluate(&mut state, board.position_view());
            let mut moves = MoveList::new();
            board.generate_legal_moves(&mut moves);
            let m = moves.get(rng.gen_range(0..moves.len()));
            state.push_move(board.position_view(), m);
            line.push((m, board.make_move(m)));
        }

        let mut clone = state.clone();
        assert_eq!(
            net.evaluate(&mut clone, board.position_view()),
            refreshed_eval(&net, &board)
        );
        for (m, undo) in line.into_iter().rev().take(3) {
            board.unmake_move(m, undo);
            clone.pop_move();
            assert_eq!(
                net.evaluate(&mut clone, board.position_view()),
                refreshed_eval(&net, &board)
            );
        }
    }

    #[test]
    fn a_reset_state_evaluates_an_unrelated_position_as_a_fresh_one_does() {
        let net = random_net();
        let first = Board::from_fen("4k3/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1").unwrap();
        // Kings on the same half as before, so the rebuild starts from the first position.
        let second = Board::from_fen("1q4k1/5ppp/8/8/3n4/8/5PPP/2R3K1 b - - 0 1").unwrap();
        let mut state = net.new_state();
        net.evaluate(&mut state, first.position_view());

        state.reset();
        let reused = net.evaluate(&mut state, second.position_view());

        assert_eq!(reused, refreshed_eval(&net, &second));
    }

    #[test]
    fn unmade_moves_return_to_the_earlier_evaluation() {
        let net = random_net();
        let mut board =
            Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        let mut state = net.new_state();
        let before = net.evaluate(&mut state, board.position_view());
        let mut moves = MoveList::new();
        board.generate_legal_moves(&mut moves);

        for i in 0..moves.len() {
            let m = moves.get(i);
            state.push_move(board.position_view(), m);
            let undo = board.make_move(m);
            net.evaluate(&mut state, board.position_view());
            board.unmake_move(m, undo);
            state.pop_move();
            assert_eq!(net.evaluate(&mut state, board.position_view()), before);
        }
    }

    /// `start` plus every row of `weights` that `features` name, wrapping as the engine's
    /// sums do.
    fn wrapping_sum<W: Copy + Into<i16>>(
        start: &Column,
        weights: &[W],
        features: &[usize],
    ) -> Column {
        let mut column = *start;
        for &feature in features {
            let row = &weights[feature * HIDDEN..(feature + 1) * HIDDEN];
            for (value, &weight) in column.0.iter_mut().zip(row) {
                *value = value.wrapping_add(weight.into());
            }
        }
        column
    }

    #[test]
    fn a_position_with_more_pieces_than_a_game_allows_still_evaluates() {
        let net = random_net();
        let crowded =
            Board::from_fen("k7/pppppppp/RRRRRRRR/RRRRRRRR/RRRRRRRR/RRRRRRRR/8/7K w - - 0 1")
                .unwrap();
        let position = crowded.position_view();

        let cp = refreshed_eval(&net, &crowded);

        let [white, black] = [Color::White, Color::Black].map(|perspective| {
            let pieces: Vec<usize> = active_features(position, perspective).collect();
            let mut threats = Vec::new();
            active_threat_features(position, perspective, &mut threats);
            let piece_sums = wrapping_sum(&net.feature_bias, net.feature_weights(), &pieces);
            wrapping_sum(&piece_sums, net.threat_weights(), &threats)
        });
        let bucket = OutputBucket::for_pieces(position.occupied.count_ones());
        let expected = net.output(&white, &black, bucket);
        assert_eq!(cp, expected);
    }

    #[test]
    fn colour_flipped_positions_evaluate_the_same() {
        let net = random_net();
        let pairs = [
            (
                "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
                "rnbqk2r/pppp1ppp/5n2/2b1p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 4 4",
            ),
            (
                "8/5k2/8/3K4/8/8/1P6/8 b - - 0 1",
                "8/1p6/8/8/3k4/8/5K2/8 w - - 0 1",
            ),
        ];
        for (fen, flipped) in pairs {
            let a = refreshed_eval(&net, &Board::from_fen(fen).unwrap());
            let b = refreshed_eval(&net, &Board::from_fen(flipped).unwrap());
            assert_eq!(a, b, "{fen} vs {flipped}");
        }
    }
}
