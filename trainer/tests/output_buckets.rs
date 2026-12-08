//! The engine must pick each position's output layer exactly as bullet did in training.

use bullet::game::formats::bulletformat::ChessBoard;
use bullet::game::outputs::{MaterialCount, OutputBuckets};
use chess::board::Board;
use chess::eval::own::{OUTPUT_BUCKETS, OutputBucket};

/// Kings on a1 and h8 plus `pawns` pawns on ranks 3 to 6, which attack neither king.
fn fen_with_pawns(pawns: usize) -> String {
    let mut squares = ['.'; 64];
    squares[0] = 'K';
    squares[63] = 'k';
    for (i, square) in (16..48).take(pawns).enumerate() {
        squares[square] = if i % 2 == 0 { 'P' } else { 'p' };
    }
    let ranks: Vec<String> = (0..8)
        .rev()
        .map(|rank| {
            let mut text = String::new();
            let mut empty = 0;
            for &piece in &squares[rank * 8..rank * 8 + 8] {
                if piece == '.' {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    text.push_str(&empty.to_string());
                    empty = 0;
                }
                text.push(piece);
            }
            if empty > 0 {
                text.push_str(&empty.to_string());
            }
            text
        })
        .collect();
    format!("{} w - - 0 1", ranks.join("/"))
}

#[test]
fn engine_buckets_match_bullets_for_every_piece_count() {
    for pawns in 0..=30 {
        let fen = fen_with_pawns(pawns);
        let board = Board::from_fen(&fen).unwrap();
        let position: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();

        let engine = OutputBucket::for_pieces(board.position_view().occupied.count_ones());
        let bullet = MaterialCount::<OUTPUT_BUCKETS>.bucket(&position);

        assert_eq!(engine.index(), usize::from(bullet), "{fen}");
    }
}
