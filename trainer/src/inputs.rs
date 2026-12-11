//! The engine's inputs as bullet reads them: mirrored piece-square inputs per king bucket,
//! as `ChessBucketsMirrored` gives them, a factoriser input for each piece shared by every
//! king bucket, then the attacker-target threat inputs. The piece and factoriser inputs
//! train one weight tensor and the threats another, so each can be clipped to the range
//! the engine stores it in.

use bullet::game::formats::bulletformat::ChessBoard;
use bullet::game::inputs::{ChessBucketsMirrored, SparseInputType};
use chess::eval::PositionView;
use chess::eval::full_threats::active_threat_features;
use chess::eval::own::{
    KING_BUCKET_LAYOUT, MAX_ACTIVE_THREATS, PIECE_INPUTS, PIECE_SQUARE_INPUTS, THREAT_INPUTS,
};
use chess::types::{Bitboard, Color, Piece};

/// Where the factoriser inputs start: one per piece-square input of a single king bucket,
/// after the bucketed ones, so that trained weights fold back into the engine's.
pub const FACTORISER_OFFSET: usize = PIECE_INPUTS;
/// Inputs trained by the piece weight tensor: the bucketed pieces and the factoriser.
pub const PIECE_TRAINING_INPUTS: usize = FACTORISER_OFFSET + PIECE_SQUARE_INPUTS;
/// Where the threat inputs start, after every input of the piece tensor.
pub const THREAT_OFFSET: usize = PIECE_TRAINING_INPUTS;
/// Every input bullet trains on.
pub const TRAINING_INPUTS: usize = THREAT_OFFSET + THREAT_INPUTS;
/// Most pieces a training position holds.
const MAX_PIECES: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct PiecesAndThreats {
    pieces: ChessBucketsMirrored,
}

impl Default for PiecesAndThreats {
    fn default() -> Self {
        Self {
            pieces: ChessBucketsMirrored::new(KING_BUCKET_LAYOUT),
        }
    }
}

/// `pos` as the engine sees a position: the side to move plays White, up the board, as
/// bulletformat stores it.
struct EngineBoard {
    piece_on: [Piece; 64],
    piece_bb: [Bitboard; 13],
}

impl EngineBoard {
    fn of(pos: &ChessBoard) -> Self {
        let mut board = Self {
            piece_on: [Piece::Empty; 64],
            piece_bb: [0; 13],
        };
        for (piece, square) in *pos {
            let is_theirs = piece & 8 > 0;
            let piece = Piece::ALL[usize::from(piece & 7) + 6 * usize::from(is_theirs)];
            board.piece_on[usize::from(square)] = piece;
            board.piece_bb[piece.index()] |= 1 << square;
        }
        board
    }

    const fn view(&self, occupied: Bitboard) -> PositionView<'_> {
        PositionView {
            piece_on: &self.piece_on,
            piece_bb: &self.piece_bb,
            occupied,
            turn: Color::White,
            halfmove_clock: 0,
        }
    }
}

/// The threat inputs of the side to move and of the other side, in training numbering.
fn threat_inputs(pos: &ChessBoard) -> (Vec<usize>, Vec<usize>) {
    let board = EngineBoard::of(pos);
    let position = board.view(pos.occ());
    let seen_by = |perspective| {
        let mut features = Vec::with_capacity(MAX_ACTIVE_THREATS);
        active_threat_features(position, perspective, &mut features);
        features
            .iter()
            .map(|feature| THREAT_OFFSET + feature)
            .collect()
    };
    (seen_by(Color::White), seen_by(Color::Black))
}

impl SparseInputType for PiecesAndThreats {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        TRAINING_INPUTS
    }

    /// Every piece's input and its factoriser input, and every threat a game's position
    /// can hold.
    fn max_active(&self) -> usize {
        2 * MAX_PIECES + MAX_ACTIVE_THREATS
    }

    /// Both sides see the same attacker-target pairs, so their threat lists are as long as
    /// each other and pair up slot by slot.
    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        self.pieces.map_features(pos, |stm, ntm| {
            f(stm, ntm);
            f(
                FACTORISER_OFFSET + stm % PIECE_SQUARE_INPUTS,
                FACTORISER_OFFSET + ntm % PIECE_SQUARE_INPUTS,
            );
        });
        let (stm_threats, ntm_threats) = threat_inputs(pos);
        for (stm, ntm) in stm_threats.into_iter().zip(ntm_threats) {
            f(stm, ntm);
        }
    }

    fn shorthand(&self) -> String {
        format!("{}+threats+factoriser", self.pieces.shorthand())
    }

    fn description(&self) -> String {
        "Mirrored king-bucketed piece-square inputs with a factoriser shared by the king \
         buckets, and attacker-target threat inputs"
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bullet::game::formats::bulletformat::ChessBoard;
    use chess::board::Board;
    use chess::types::START_FEN;
    use std::str::FromStr;

    /// `fen` in bulletformat, with a placeholder score and result.
    fn bullet_board(fen: &str) -> ChessBoard {
        ChessBoard::from_str(&format!("{fen} | 0 | 0.5")).unwrap()
    }

    fn sorted(mut features: Vec<usize>) -> Vec<usize> {
        features.sort_unstable();
        features
    }

    /// The engine's threat inputs of `fen` for the side to move and the other side.
    fn engine_threats(fen: &str) -> (Vec<usize>, Vec<usize>) {
        let board = Board::from_fen(fen).unwrap();
        let seen_by = |perspective| {
            let mut features = Vec::new();
            active_threat_features(board.position_view(), perspective, &mut features);
            sorted(features.iter().map(|f| THREAT_OFFSET + f).collect())
        };
        let turn = board.turn();
        (seen_by(turn), seen_by(turn.other()))
    }

    const POSITIONS: [&str; 4] = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 5 4",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
    ];

    #[test]
    fn threat_inputs_match_the_engines_for_either_side_to_move() {
        for fen in POSITIONS {
            let (stm, ntm) = threat_inputs(&bullet_board(fen));

            assert_eq!((sorted(stm), sorted(ntm)), engine_threats(fen), "{fen}");
        }
    }

    #[test]
    fn both_sides_have_as_many_threat_inputs() {
        for fen in POSITIONS {
            let (stm, ntm) = threat_inputs(&bullet_board(fen));

            assert_eq!(stm.len(), ntm.len(), "{fen}");
            assert!(!stm.is_empty(), "{fen}");
        }
    }

    #[test]
    fn every_input_is_within_the_training_inputs() {
        let inputs = PiecesAndThreats::default();
        for fen in POSITIONS {
            let mut count = 0;
            inputs.map_features(&bullet_board(fen), |stm, ntm| {
                assert!(stm < TRAINING_INPUTS && ntm < TRAINING_INPUTS);
                count += 1;
            });

            assert!(count <= inputs.max_active(), "{fen}");
        }
    }
}
