//! The engine's inputs as bullet reads them: mirrored piece-square inputs per king bucket,
//! as `ChessBucketsMirrored` gives them, then one threat input per hanging piece. Training
//! adds a factoriser input for each piece, shared by every king bucket, after them all.

use bullet::game::formats::bulletformat::ChessBoard;
use bullet::game::inputs::{ChessBucketsMirrored, SparseInputType};
use chess::eval::own::{
    Army, INPUTS, KING_BUCKET_LAYOUT, PIECE_SQUARE_INPUTS, THREAT_OFFSET, hanging,
};
use chess::types::{Bitboard, Color};

/// Flips a square's file, mirroring the board left to right.
const MIRROR: usize = 0b111;
/// Flips a square's rank, turning the board round for the other side.
const FLIP_RANKS: usize = 0b11_1000;

/// Where the factoriser inputs start: one per piece-square input of a single king bucket,
/// after every input the engine reads, so that trained weights fold back into the engine's.
pub const FACTORISER_OFFSET: usize = INPUTS;
/// Every input bullet trains on.
pub const TRAINING_INPUTS: usize = FACTORISER_OFFSET + PIECE_SQUARE_INPUTS;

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

/// `pos`'s pieces as `[ours, theirs]` from the side to move's point of view, each by kind,
/// pawns first.
fn pieces_by_side(pos: &ChessBoard) -> [[Bitboard; 6]; 2] {
    let mut pieces = [[0; 6]; 2];
    for (piece, square) in *pos {
        pieces[usize::from(piece & 8 > 0)][usize::from(piece & 7)] |= 1 << square;
    }
    pieces
}

/// How a side whose king is on `king_square`, in its own frame, mirrors its features.
fn file_flip(king_square: u8) -> usize {
    if king_square % 8 > 3 { MIRROR } else { 0 }
}

impl SparseInputType for PiecesAndThreats {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        TRAINING_INPUTS
    }

    /// Every piece's input and its factoriser input, and a threat input for each piece
    /// that hangs.
    fn max_active(&self) -> usize {
        3 * self.pieces.max_active()
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        self.pieces.map_features(pos, |stm, ntm| {
            f(stm, ntm);
            f(
                FACTORISER_OFFSET + stm % PIECE_SQUARE_INPUTS,
                FACTORISER_OFFSET + ntm % PIECE_SQUARE_INPUTS,
            );
        });

        let [ours, theirs] = pieces_by_side(pos);
        // The board is turned so the side to move plays up it, capturing as White does.
        let ours = Army {
            pieces: ours,
            pawns_capture_as: Color::White,
        };
        let theirs = Army {
            pieces: theirs,
            pawns_capture_as: Color::Black,
        };
        let hanging_by_owner = hanging(&ours, &theirs, pos.occ());
        let (stm_flip, ntm_flip) = (file_flip(pos.our_ksq()), file_flip(pos.opp_ksq()));
        for (piece, square) in *pos {
            let owner = usize::from(piece & 8 > 0);
            if hanging_by_owner[owner] & (1 << square) == 0 {
                continue;
            }
            let kind = 64 * usize::from(piece & 7);
            let square = usize::from(square);
            f(
                THREAT_OFFSET + [0, 384][owner] + kind + (square ^ stm_flip),
                THREAT_OFFSET + [384, 0][owner] + kind + (square ^ FLIP_RANKS ^ ntm_flip),
            );
        }
    }

    fn shorthand(&self) -> String {
        format!("{}+hanging+factoriser", self.pieces.shorthand())
    }

    fn description(&self) -> String {
        "Mirrored king-bucketed piece-square inputs, hanging-piece threat inputs and a \
         factoriser shared by the king buckets"
            .to_string()
    }
}
