pub mod fen;

use crate::eval::{EvalState, IncrementalState, PositionView};
use crate::magics;
use crate::types::{
    BK_CASTLE, BQ_CASTLE, Bitboard, CASTLINGS, Castling, Color, Move, MoveList, PROMOTION_PIECES,
    Piece, PieceKind, Square, Undo, WK_CASTLE, WQ_CASTLE, ZKey, castling_rook_squares, squares,
};
use crate::zobrist;

/// The squares a piece move may land on, and which of them hold enemy
/// pieces to capture.
#[derive(Clone, Copy)]
struct PieceTargets {
    targets: Bitboard,
    enemy: Bitboard,
}

/// Which of a position's pseudo-legal moves a generator adds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MoveKinds {
    All,
    /// Captures, en passant and promotions.
    Tactical,
    /// Every other move, castling included.
    Quiet,
}

/// A position and the game that reached it. Its bitboards, mailbox and key
/// agree with each other; only moves and the constructors change them.
#[derive(Clone)]
pub struct Board {
    piece_bb: [Bitboard; 13],
    piece_on: [Piece; 64],
    /// Each colour's pieces, indexed by `Color`.
    color_bb: [Bitboard; 2],
    all_pieces: Bitboard,
    turn: Color,
    castle: u8,
    /// The square a pawn may capture onto en passant.
    en_passant: Option<Square>,
    halfmove_clock: i32,
    fullmove_number: i32,
    /// Plies since the last null move; positions before it cannot repeat.
    plies_from_null: u32,
    history: Vec<ZKey>,
    zobrist: ZKey,
    eval_state: EvalState,
}

/// The castling rights that survive a move from, or a capture on, `square`:
/// all but the right whose rook starts there.
const fn rights_kept_at(square: usize) -> u8 {
    match square {
        0 => !WQ_CASTLE,
        7 => !WK_CASTLE,
        56 => !BQ_CASTLE,
        63 => !BK_CASTLE,
        _ => !0,
    }
}

/// Hash of a pawn structure: white's pawns and black's.
pub(crate) const fn pawn_structure_key(white_pawns: Bitboard, black_pawns: Bitboard) -> u64 {
    let white = white_pawns.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let black = black_pawns.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    let mixed = (white ^ black.rotate_left(31)) ^ ((white ^ black) >> 29);
    mixed.wrapping_mul(0x1656_67B1_9E37_79F9)
}

impl Board {
    /// The piece on each square, a1 first.
    #[inline(always)]
    pub const fn piece_on(&self) -> &[Piece; 64] {
        &self.piece_on
    }

    /// Each piece's squares, by [`Piece::index`].
    #[inline(always)]
    pub const fn piece_bb(&self) -> &[Bitboard; 13] {
        &self.piece_bb
    }

    #[inline(always)]
    pub const fn all_pieces(&self) -> Bitboard {
        self.all_pieces
    }

    #[inline(always)]
    pub const fn turn(&self) -> Color {
        self.turn
    }

    /// The castling rights left, as the `WK_CASTLE` and other flags.
    #[inline(always)]
    pub const fn castle(&self) -> u8 {
        self.castle
    }

    /// The square a pawn may capture onto en passant.
    #[inline(always)]
    pub const fn en_passant(&self) -> Option<Square> {
        self.en_passant
    }

    #[inline(always)]
    pub const fn halfmove_clock(&self) -> i32 {
        self.halfmove_clock
    }

    #[inline(always)]
    pub const fn fullmove_number(&self) -> i32 {
        self.fullmove_number
    }

    /// The keys of the positions played to reach this one, this one last.
    #[inline(always)]
    pub fn history(&self) -> &[ZKey] {
        &self.history
    }

    #[inline(always)]
    pub const fn zobrist(&self) -> ZKey {
        self.zobrist
    }

    fn empty() -> Self {
        Self {
            piece_bb: [0; 13],
            piece_on: [Piece::Empty; 64],
            color_bb: [0; 2],
            all_pieces: 0,
            turn: Color::White,
            castle: 0,
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            plies_from_null: 0,
            history: Vec::with_capacity(128),
            zobrist: 0,
            eval_state: EvalState::for_active(),
        }
    }

    /// Hash of the pawn structure (both colors).
    #[inline(always)]
    pub const fn pawn_key(&self) -> u64 {
        pawn_structure_key(
            self.piece_bb[Piece::WP.index()],
            self.piece_bb[Piece::BP.index()],
        )
    }

    #[inline(always)]
    pub const fn king_square(&self, c: Color) -> Option<Square> {
        Square::first_in(self.pieces(PieceKind::King, c))
    }

    /// Whether the side to move may castle as `castling` describes, its
    /// king's own square aside: the right is kept, the rook is home, the
    /// squares between are empty and none the king crosses is attacked.
    #[inline]
    fn can_castle(&self, castling: &Castling) -> bool {
        (self.castle & castling.right) != 0
            && (self.all_pieces & castling.between) == 0
            && self.piece_on[castling.rook_from()] == castling.rook
            && !castling
                .king_path
                .iter()
                .any(|&sq| self.is_square_attacked(sq, self.turn.other()))
    }

    /// `color`'s pieces.
    #[inline(always)]
    pub const fn pieces_of(&self, color: Color) -> Bitboard {
        self.color_bb[color as usize]
    }

    /// `color`'s pieces of `kind`.
    #[inline(always)]
    pub const fn pieces(&self, kind: PieceKind, color: Color) -> Bitboard {
        self.piece_bb[Piece::from_kind(kind, color).index()]
    }

    /// Both colours' pieces of `kind`.
    #[inline(always)]
    pub const fn kind_bb(&self, kind: PieceKind) -> Bitboard {
        self.pieces(kind, Color::White) | self.pieces(kind, Color::Black)
    }

    /// Whether the side to move's king is attacked; a board without that
    /// king is not in check.
    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.king_square(self.turn)
            .is_some_and(|king| self.is_square_attacked(king, self.turn.other()))
    }

    /// The standard starting position.
    pub fn start() -> Self {
        const BACK_RANK: [PieceKind; 8] = [
            PieceKind::Rook,
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Queen,
            PieceKind::King,
            PieceKind::Bishop,
            PieceKind::Knight,
            PieceKind::Rook,
        ];
        let mut board = Self::empty();
        for (file, kind) in BACK_RANK.into_iter().enumerate() {
            board.place_piece(Piece::from_kind(kind, Color::White), file);
            board.place_piece(Piece::from_kind(PieceKind::Pawn, Color::White), 8 + file);
            board.place_piece(Piece::from_kind(PieceKind::Pawn, Color::Black), 48 + file);
            board.place_piece(Piece::from_kind(kind, Color::Black), 56 + file);
        }
        board.castle = WK_CASTLE | WQ_CASTLE | BK_CASTLE | BQ_CASTLE;
        board.rebuild_derived();
        board.recompute_zobrist();
        board.history.push(board.zobrist);
        board
    }

    pub fn from_fen(fen_str: &str) -> Result<Self, fen::FenError> {
        let mut b = fen::parse_fen(fen_str)?;
        b.eval_state.reset();
        Ok(b)
    }

    #[inline]
    const fn place_piece(&mut self, p: Piece, sq: usize) {
        self.piece_on[sq] = p;
    }

    #[inline]
    fn rebuild_derived(&mut self) {
        self.piece_bb = [0; 13];
        self.color_bb = [0; 2];

        for sq in 0..64 {
            let p = self.piece_on[sq];
            if !p.is_empty() {
                self.piece_bb[p.index()] |= 1u64 << sq;
                if let Some(color) = p.color() {
                    self.color_bb[color as usize] |= 1u64 << sq;
                }
            }
        }
        self.all_pieces = self.color_bb[0] | self.color_bb[1];
        self.eval_state.reset();
    }

    #[inline]
    fn recompute_zobrist(&mut self) {
        let mut h = 0u64;
        for sq in 0..64 {
            let p = self.piece_on[sq];
            if !p.is_empty() {
                h ^= zobrist::ZOB.piece_key(p, sq);
            }
        }
        h ^= zobrist::ZOB.castle[(self.castle & 0xF) as usize];
        if let Some(ep) = self.en_passant {
            h ^= zobrist::ZOB.ep_file[usize::from(ep.file())];
        }
        if self.turn == Color::Black {
            h ^= zobrist::ZOB.side;
        }
        self.zobrist = h;
    }

    /// Number of earlier occurrences of the current position since the last irreversible move.
    #[inline]
    pub fn count_repetitions(&self) -> usize {
        let current_key = self.zobrist;
        self.history
            .iter()
            .rev()
            .take(self.halfmove_clock as usize + 1)
            .skip(1)
            .filter(|&&key| key == current_key)
            .count()
    }

    /// Threefold repetition, for adjudicating games.
    pub fn is_draw_by_repetition(&self) -> bool {
        self.count_repetitions() >= 2
    }

    /// Neither side can ever mate: bare kings plus at most one minor piece, or only
    /// bishops that all stand on squares of one color.
    pub const fn has_insufficient_material(&self) -> bool {
        const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;
        let mating_material = self.kind_bb(PieceKind::Pawn)
            | self.kind_bb(PieceKind::Rook)
            | self.kind_bb(PieceKind::Queen);
        if mating_material != 0 {
            return false;
        }
        let knights = self.kind_bb(PieceKind::Knight);
        let bishops = self.kind_bb(PieceKind::Bishop);
        let minor_count = (knights | bishops).count_ones();
        let bishops_share_a_color = bishops & LIGHT_SQUARES == 0 || bishops & !LIGHT_SQUARES == 0;
        minor_count <= 1 || (knights == 0 && bishops_share_a_color)
    }

    /// Repetition draw inside search: any repeat of a position reached after the root,
    /// or a threefold repetition involving positions before the root.
    #[inline]
    pub fn is_repetition(&self, plies_from_root: usize) -> bool {
        let reachable = (self.halfmove_clock.max(0) as usize)
            .min(self.plies_from_null as usize)
            .min(self.history.len().saturating_sub(1));
        let current_key = self.zobrist;
        let last = self.history.len() - 1;
        let mut occurrences_before_root = 0;
        let mut distance = 4;
        while distance <= reachable {
            if self.history[last - distance] == current_key {
                if distance < plies_from_root {
                    return true;
                }
                occurrences_before_root += 1;
                if occurrences_before_root == 2 {
                    return true;
                }
            }
            distance += 2;
        }
        false
    }

    #[inline]
    pub fn is_square_attacked(&self, square: Square, by: Color) -> bool {
        let sq = square.index();
        let (pawn, knight, king, bishop_like, rook_like) = if by == Color::White {
            (
                Piece::WP,
                Piece::WN,
                Piece::WK,
                self.piece_bb[Piece::WB.index()] | self.piece_bb[Piece::WQ.index()],
                self.piece_bb[Piece::WR.index()] | self.piece_bb[Piece::WQ.index()],
            )
        } else {
            (
                Piece::BP,
                Piece::BN,
                Piece::BK,
                self.piece_bb[Piece::BB.index()] | self.piece_bb[Piece::BQ.index()],
                self.piece_bb[Piece::BR.index()] | self.piece_bb[Piece::BQ.index()],
            )
        };

        let pawn_attacks = if by == Color::White {
            magics::BLACK_PAWN_ATTACKS[sq]
        } else {
            magics::WHITE_PAWN_ATTACKS[sq]
        };

        if (pawn_attacks & self.piece_bb[pawn.index()]) != 0 {
            return true;
        }
        if (magics::knight_attacks_from(sq) & self.piece_bb[knight.index()]) != 0 {
            return true;
        }
        if (magics::king_attacks_from(sq) & self.piece_bb[king.index()]) != 0 {
            return true;
        }
        if (magics::get_bishop_attacks(sq, self.all_pieces) & bishop_like) != 0 {
            return true;
        }
        if (magics::get_rook_attacks(sq, self.all_pieces) & rook_like) != 0 {
            return true;
        }
        false
    }

    #[inline]
    pub fn generate_pseudo_legal_moves(&self, out: &mut MoveList) {
        out.clear();
        self.gen_pawn_moves(MoveKinds::All, out);
        self.gen_piece_moves(MoveKinds::All, out);
    }

    #[inline]
    /// Whether the side to move has any legal move.
    pub fn has_legal_move(&self) -> bool {
        let mut moves = MoveList::new();
        self.generate_legal_moves(&mut moves);
        !moves.is_empty()
    }

    pub fn generate_legal_moves(&self, out: &mut MoveList) {
        let mut pseudo = MoveList::new();
        self.generate_pseudo_legal_moves(&mut pseudo);
        out.clear();
        let info = self.legality_info();
        for &m in pseudo.as_slice() {
            if self.is_legal(m, &info) {
                out.push(m);
            }
        }
    }

    /// Adds `kinds` of the side to move's pawn moves: for each pawn, its
    /// advance or promotions, its double advance, then its captures to
    /// either side, each followed by en passant onto that square.
    fn gen_pawn_moves(&self, kinds: MoveKinds, out: &mut MoveList) {
        let white = self.turn == Color::White;
        let enemy = self.pieces_of(self.turn.other());
        let forward: i8 = if white { 8 } else { -8 };
        let (start_rank, promo_rank) = if white { (1, 6) } else { (6, 1) };

        for from in squares(self.pieces(PieceKind::Pawn, self.turn)) {
            let promoting = from.rank() == promo_rank;
            if let Some(to) = from.offset(forward)
                && (self.all_pieces & to.bb()) == 0
            {
                if promoting {
                    if kinds != MoveKinds::Quiet {
                        for kind in PROMOTION_PIECES {
                            out.push(Move::promotion_push(from, to, kind));
                        }
                    }
                } else if kinds != MoveKinds::Tactical {
                    out.push(Move::quiet(from, to));
                    if from.rank() == start_rank
                        && let Some(to2) = to.offset(forward)
                        && (self.all_pieces & to2.bb()) == 0
                    {
                        out.push(Move::double_push(from, to2));
                    }
                }
            }

            if kinds == MoveKinds::Quiet {
                continue;
            }
            for side in [-1, 1] {
                if (side == -1 && from.file() == 0) || (side == 1 && from.file() == 7) {
                    continue;
                }
                let Some(cap) = from.offset(forward + side) else {
                    continue;
                };
                if (enemy & cap.bb()) != 0 {
                    if promoting {
                        for kind in PROMOTION_PIECES {
                            out.push(Move::promotion_capture(from, cap, kind));
                        }
                    } else {
                        out.push(Move::capture(from, cap));
                    }
                }
                if self.en_passant == Some(cap) {
                    out.push(Move::en_passant(from, cap));
                }
            }
        }
    }

    /// Adds `kinds` of the side to move's knight, king, bishop, rook and
    /// queen moves, in that order, castling after the king's own moves.
    fn gen_piece_moves(&self, kinds: MoveKinds, out: &mut MoveList) {
        let enemy = self.pieces_of(self.turn.other());
        let occ = self.all_pieces;
        let targets = match kinds {
            MoveKinds::All => !self.pieces_of(self.turn),
            MoveKinds::Tactical => enemy,
            MoveKinds::Quiet => !occ,
        };
        let to = PieceTargets { targets, enemy };

        self.push_piece_moves(out, PieceKind::Knight, to, magics::knight_attacks_from);
        self.push_piece_moves(out, PieceKind::King, to, magics::king_attacks_from);
        if kinds != MoveKinds::Tactical {
            self.gen_castling(out);
        }
        self.push_piece_moves(out, PieceKind::Bishop, to, |from| {
            magics::get_bishop_attacks(from, occ)
        });
        self.push_piece_moves(out, PieceKind::Rook, to, |from| {
            magics::get_rook_attacks(from, occ)
        });
        self.push_piece_moves(out, PieceKind::Queen, to, |from| {
            magics::get_rook_attacks(from, occ) | magics::get_bishop_attacks(from, occ)
        });
    }

    /// Adds a move for each square in `to.targets` that `attacks` reaches
    /// from each of the side to move's pieces of `kind`.
    #[inline(always)]
    fn push_piece_moves(
        &self,
        out: &mut MoveList,
        kind: PieceKind,
        to: PieceTargets,
        attacks: impl Fn(usize) -> Bitboard,
    ) {
        let mut pieces = self.pieces(kind, self.turn);
        while pieces != 0 {
            let from = pieces.trailing_zeros() as usize;
            pieces &= pieces - 1;
            let mut moves = attacks(from) & to.targets;
            while moves != 0 {
                let target = moves.trailing_zeros() as u8;
                moves &= moves - 1;
                out.push(if (to.enemy & (1u64 << target)) != 0 {
                    Move::capture(Square::new(from as u8), Square::new(target))
                } else {
                    Move::quiet(Square::new(from as u8), Square::new(target))
                });
            }
        }
    }

    /// Adds the castlings the side to move may make.
    fn gen_castling(&self, out: &mut MoveList) {
        let Some(king) = self.king_square(self.turn) else {
            return;
        };
        if self.is_square_attacked(king, self.turn.other()) {
            return;
        }
        for castling in &CASTLINGS[self.turn as usize] {
            if self.can_castle(castling) {
                out.push(Move::castling(castling.king_from, castling.king_to));
            }
        }
    }

    /// Generates captures, en passant and promotions: the moves the move
    /// picker scores as tactical.
    pub fn generate_captures(&self, out: &mut MoveList) {
        out.clear();
        self.gen_pawn_moves(MoveKinds::Tactical, out);
        self.gen_piece_moves(MoveKinds::Tactical, out);
    }

    /// Generates the moves `generate_captures` leaves out.
    pub fn generate_quiets(&self, out: &mut MoveList) {
        out.clear();
        self.gen_pawn_moves(MoveKinds::Quiet, out);
        self.gen_piece_moves(MoveKinds::Quiet, out);
    }

    /// Whether `m` could be played here if checks were ignored. Must match
    /// every assumption that `make_move` relies on.
    pub fn is_pseudo_legal(&self, m: Move) -> bool {
        if m.from == m.to {
            return false;
        }
        let Some(kind) = self.own_piece_on(m.from) else {
            return false;
        };
        if !Self::flags_fit_piece(m, kind) {
            return false;
        }
        if m.is_castle() {
            return self.can_castle_as(m);
        }
        self.target_fits(m) && self.piece_reaches(kind, m)
    }

    /// The kind of the side to move's piece on `square`, if it has one there.
    fn own_piece_on(&self, square: Square) -> Option<PieceKind> {
        let piece = self.piece_on[square.index()];
        if piece.color() != Some(self.turn) {
            return None;
        }
        piece.kind()
    }

    /// Whether only a king castles and only a pawn captures en passant,
    /// double-pushes or promotes.
    fn flags_fit_piece(m: Move, kind: PieceKind) -> bool {
        if m.is_castle() {
            return kind == PieceKind::King;
        }
        let pawn_only = m.is_en_passant() || m.is_double_push() || m.promotion().is_some();
        !pawn_only || kind == PieceKind::Pawn
    }

    /// Whether the king's move `m` is one of the side to move's castlings and
    /// may be played now. `make_move` moves the rook from the square the
    /// castling names, so every check the generator makes is repeated here.
    fn can_castle_as(&self, m: Move) -> bool {
        let Some(castling) = CASTLINGS[self.turn as usize]
            .iter()
            .find(|c| c.king_from == m.from && c.king_to == m.to)
        else {
            return false;
        };
        !self.is_square_attacked(m.from, self.turn.other()) && self.can_castle(castling)
    }

    /// Whether `m`'s target square holds what the move expects: nothing for a
    /// quiet move, an enemy piece for a capture, and for en passant an empty
    /// en-passant square beside an enemy pawn.
    fn target_fits(&self, m: Move) -> bool {
        let target = self.piece_on[m.to.index()];
        if m.is_en_passant() {
            let enemy_pawn = Piece::from_kind(PieceKind::Pawn, self.turn.other());
            return self.en_passant == Some(m.to)
                && target == Piece::Empty
                && self.piece_on[m.captured_square(self.turn)] == enemy_pawn;
        }
        if m.is_capture() {
            return target != Piece::Empty && target.color() != Some(self.turn);
        }
        target == Piece::Empty
    }

    /// Whether a `kind` on `m.from` can move to `m.to` on this board.
    fn piece_reaches(&self, kind: PieceKind, m: Move) -> bool {
        let (from, occupied) = (m.from.index(), self.all_pieces);
        let targets = match kind {
            PieceKind::Pawn => return self.pawn_reaches(m),
            PieceKind::Knight => magics::knight_attacks_from(from),
            PieceKind::Bishop => magics::get_bishop_attacks(from, occupied),
            PieceKind::Rook => magics::get_rook_attacks(from, occupied),
            PieceKind::Queen => {
                magics::get_bishop_attacks(from, occupied)
                    | magics::get_rook_attacks(from, occupied)
            }
            PieceKind::King => magics::king_attacks_from(from),
        };
        targets & m.to.bb() != 0
    }

    /// Whether the side to move's pawn on `m.from` makes `m`: a diagonal step
    /// for a capture, two clear squares from its start rank for a double
    /// push, else one step; promoting exactly when it reaches the last rank.
    fn pawn_reaches(&self, m: Move) -> bool {
        let white = self.turn == Color::White;
        let forward: i8 = if white { 8 } else { -8 };
        let (start_rank, promo_rank) = if white { (1, 6) } else { (6, 1) };
        let ahead = m.from.offset(forward);
        let reaches = if m.is_capture() {
            m.to.file().abs_diff(m.from.file()) == 1
                && (m.from.offset(forward - 1) == Some(m.to)
                    || m.from.offset(forward + 1) == Some(m.to))
        } else if m.is_double_push() {
            m.from.rank() == start_rank
                && ahead.is_some_and(|mid| {
                    (self.all_pieces & mid.bb()) == 0 && mid.offset(forward) == Some(m.to)
                })
        } else {
            ahead == Some(m.to)
        };
        reaches && (m.from.rank() == promo_rank) == m.promotion().is_some()
    }

    #[inline]
    pub fn make_move(&mut self, m: Move) -> Undo {
        let moving = self.piece_on[m.from.index()];
        let captured = self.captured_by(m);
        let key = self.key_after(m);
        let undo = self.undo_record(captured);
        self.plies_from_null += 1;
        let (eval_state, position) = self.eval_state_and_view();
        eval_state.push_move(position, m);

        self.move_pieces(m, moving, captured);
        self.en_passant = m.is_double_push().then(|| {
            Square::from_file_rank(m.from.file(), u8::midpoint(m.from.rank(), m.to.rank()))
        });
        self.halfmove_clock = if moving.kind() == Some(PieceKind::Pawn) || m.is_capture() {
            0
        } else {
            self.halfmove_clock + 1
        };
        self.castle = self.castling_rights_after(moving, m);
        self.all_pieces = self.color_bb[0] | self.color_bb[1];
        self.zobrist = key;
        if self.turn == Color::Black {
            self.fullmove_number += 1;
        }
        self.turn = self.turn.other();
        self.history.push(self.zobrist);
        undo
    }

    /// The key of the position after `m`, pseudo-legal here, without making it.
    #[inline(always)]
    pub fn key_after(&self, m: Move) -> ZKey {
        let keys = &zobrist::ZOB;
        let moving = self.piece_on[m.from.index()];
        let captured = self.captured_by(m);
        let mut key = self.zobrist ^ keys.side;
        if let Some(ep) = self.en_passant {
            key ^= keys.ep_file[usize::from(ep.file())];
        }
        if m.is_double_push() {
            key ^= keys.ep_file[usize::from(m.from.file())];
        }
        key ^= keys.piece_key(moving, m.from.index());
        if !captured.is_empty() {
            key ^= keys.piece_key(captured, m.captured_square(self.turn));
        }
        key ^= keys.piece_key(self.arriving_piece(m, moving), m.to.index());
        if let Some((rook, rook_from, rook_to)) = self.castling_rook(m) {
            key ^= keys.piece_key(rook, rook_from) ^ keys.piece_key(rook, rook_to);
        }
        let rights_before = keys.castle[(self.castle & 0xF) as usize];
        let rights_after = keys.castle[(self.castling_rights_after(moving, m) & 0xF) as usize];
        key ^ rights_before ^ rights_after
    }

    /// The piece `m` takes, or `Piece::Empty` for a quiet move.
    #[inline(always)]
    const fn captured_by(&self, m: Move) -> Piece {
        if m.is_capture() {
            self.piece_on[m.captured_square(self.turn)]
        } else {
            Piece::Empty
        }
    }

    /// What lands on `m.to`: `moving`, or the piece it promotes to.
    #[inline(always)]
    fn arriving_piece(&self, m: Move, moving: Piece) -> Piece {
        m.promotion()
            .map_or(moving, |kind| Piece::from_kind(kind, self.turn))
    }

    /// The rook a castling move moves, with its from and to squares.
    #[inline(always)]
    fn castling_rook(&self, m: Move) -> Option<(Piece, usize, usize)> {
        m.is_castle().then(|| {
            let (rook_from, rook_to) = castling_rook_squares(m.from.index(), m.to.index());
            (self.piece_on[rook_from], rook_from, rook_to)
        })
    }

    /// What unmaking a move that takes `captured` needs to restore.
    const fn undo_record(&self, captured: Piece) -> Undo {
        Undo {
            captured_piece: captured,
            old_castle: self.castle,
            old_en_passant: self.en_passant,
            old_halfmove_clock: self.halfmove_clock,
            old_plies_from_null: self.plies_from_null,
            old_zobrist: self.zobrist,
        }
    }

    /// Moves `moving` for `m`, taking `captured` and moving the rook of a castling,
    /// leaving the key and `all_pieces` to the caller.
    #[inline(always)]
    fn move_pieces(&mut self, m: Move, moving: Piece, captured: Piece) {
        self.remove_piece(moving, m.from.index());
        if !captured.is_empty() {
            self.remove_piece(captured, m.captured_square(self.turn));
        }
        self.put_piece(self.arriving_piece(m, moving), m.to.index());
        if let Some((rook, rook_from, rook_to)) = self.castling_rook(m) {
            self.remove_piece(rook, rook_from);
            self.put_piece(rook, rook_to);
        }
    }

    /// Takes `piece` off `square`, leaving the key and `all_pieces` to the caller.
    #[inline(always)]
    const fn remove_piece(&mut self, piece: Piece, square: usize) {
        self.piece_on[square] = Piece::Empty;
        self.piece_bb[piece.index()] ^= 1u64 << square;
        if let Some(color) = piece.color() {
            self.color_bb[color as usize] ^= 1u64 << square;
        }
    }

    /// Puts `piece` on the empty `square`, leaving the key and `all_pieces` to the caller.
    #[inline(always)]
    const fn put_piece(&mut self, piece: Piece, square: usize) {
        self.piece_on[square] = piece;
        self.piece_bb[piece.index()] |= 1u64 << square;
        if let Some(color) = piece.color() {
            self.color_bb[color as usize] |= 1u64 << square;
        }
    }

    /// The castling rights left after `moving` makes `m`: a king move ends both of its
    /// side's, and a move from or a capture on a rook's home square ends that rook's.
    #[inline(always)]
    const fn castling_rights_after(&self, moving: Piece, m: Move) -> u8 {
        let mut castle = self.castle;
        match moving {
            Piece::WK => castle &= !(WK_CASTLE | WQ_CASTLE),
            Piece::BK => castle &= !(BK_CASTLE | BQ_CASTLE),
            _ => {}
        }
        castle &= rights_kept_at(m.from.index());
        if m.is_capture() {
            castle &= rights_kept_at(m.to.index());
        }
        castle
    }

    pub const fn position_view(&self) -> PositionView<'_> {
        PositionView {
            piece_on: &self.piece_on,
            piece_bb: &self.piece_bb,
            occupied: self.all_pieces,
            turn: self.turn,
            halfmove_clock: self.halfmove_clock,
        }
    }

    /// A copy without evaluation state, so it and its clones are cheap; evaluating it
    /// rebuilds the state on first use.
    #[must_use]
    pub fn without_eval_state(&self) -> Self {
        Self {
            piece_bb: self.piece_bb,
            piece_on: self.piece_on,
            color_bb: self.color_bb,
            all_pieces: self.all_pieces,
            turn: self.turn,
            castle: self.castle,
            en_passant: self.en_passant,
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            plies_from_null: self.plies_from_null,
            history: self.history.clone(),
            zobrist: self.zobrist,
            eval_state: EvalState::Stateless,
        }
    }

    /// Drops the evaluation state of earlier positions; the current one is recomputed on demand.
    pub fn forget_eval_history(&mut self) {
        self.eval_state.reset();
    }

    /// The evaluation state and the position it describes, borrowed together.
    pub const fn eval_state_and_view(&mut self) -> (&mut EvalState, PositionView<'_>) {
        let position = PositionView {
            piece_on: &self.piece_on,
            piece_bb: &self.piece_bb,
            occupied: self.all_pieces,
            turn: self.turn,
            halfmove_clock: self.halfmove_clock,
        };
        (&mut self.eval_state, position)
    }

    #[inline]
    pub fn unmake_move(&mut self, m: Move, undo: Undo) {
        self.eval_state.pop_move();
        self.restore(&undo);
        self.turn = self.turn.other();
        if self.turn == Color::Black {
            self.fullmove_number -= 1;
        }
        self.unmove_pieces(m, undo.captured_piece);
        self.all_pieces = self.color_bb[0] | self.color_bb[1];
    }

    /// Restores what `undo` recorded and drops the position from the history.
    #[inline(always)]
    fn restore(&mut self, undo: &Undo) {
        self.history.pop();
        self.zobrist = undo.old_zobrist;
        self.castle = undo.old_castle;
        self.en_passant = undo.old_en_passant;
        self.halfmove_clock = undo.old_halfmove_clock;
        self.plies_from_null = undo.old_plies_from_null;
    }

    /// Puts back the pieces `m` moved and the `captured` one, with the side
    /// that made `m` to move again; the key is restored separately.
    #[inline(always)]
    fn unmove_pieces(&mut self, m: Move, captured: Piece) {
        let from = m.from.index();
        let to = m.to.index();
        let mover = self.turn as usize;
        let piece_on_to = self.piece_on[to];
        let moving_piece = if m.promotion().is_some() {
            Piece::from_kind(PieceKind::Pawn, self.turn)
        } else {
            piece_on_to
        };

        self.piece_on[from] = moving_piece;
        self.piece_bb[moving_piece.index()] |= 1u64 << from;
        self.color_bb[mover] |= 1u64 << from;
        self.piece_bb[piece_on_to.index()] &= !(1u64 << to);
        self.color_bb[mover] &= !(1u64 << to);

        if m.is_capture() {
            if m.is_en_passant() {
                self.piece_on[to] = Piece::Empty;
            }
            let cap_sq = m.captured_square(self.turn);
            self.piece_on[cap_sq] = captured;
            if !captured.is_empty() {
                self.piece_bb[captured.index()] |= 1u64 << cap_sq;
                self.color_bb[self.turn.other() as usize] |= 1u64 << cap_sq;
            }
        } else {
            self.piece_on[to] = Piece::Empty;
        }

        if m.is_castle() {
            let (rook_from, rook_to) = castling_rook_squares(from, to);
            let rook = self.piece_on[rook_to];
            self.piece_on[rook_from] = rook;
            self.piece_on[rook_to] = Piece::Empty;
            let rook_bb = (1u64 << rook_from) | (1u64 << rook_to);
            self.piece_bb[rook.index()] ^= rook_bb;
            self.color_bb[mover] ^= rook_bb;
        }
    }

    #[inline]
    pub fn make_null_move(&mut self) -> Undo {
        let undo = self.undo_record(Piece::Empty);
        self.plies_from_null = 0;

        if let Some(ep) = self.en_passant.take() {
            self.zobrist ^= zobrist::ZOB.ep_file[usize::from(ep.file())];
        }

        self.turn = self.turn.other();
        self.zobrist ^= zobrist::ZOB.side;
        self.halfmove_clock += 1;
        self.history.push(self.zobrist);

        undo
    }

    #[inline]
    pub fn unmake_null_move(&mut self, undo: Undo) {
        self.restore(&undo);
        self.turn = self.turn.other();
    }

    pub fn to_fen(&self) -> String {
        fen::to_fen(self)
    }

    pub fn to_san(&self, m: Move, legal_moves: &[Move]) -> String {
        if m.is_castle() {
            return if m.to > m.from { "O-O" } else { "O-O-O" }.to_string();
        }
        let mut san = String::new();
        match self.piece_on[m.from.index()].kind() {
            Some(PieceKind::Pawn) if m.is_capture() => san.push(m.from.file_char()),
            Some(PieceKind::Pawn) | None => {}
            Some(kind) => {
                san.push(kind.to_char_upper());
                san.push_str(&self.disambiguation(m, kind, legal_moves));
            }
        }
        if m.is_capture() {
            san.push('x');
        }
        san.push_str(&m.to.to_string());
        if let Some(promo) = m.promotion() {
            san.push('=');
            san.push(promo.to_char_upper());
        }
        if let Some(mark) = self.check_mark(m) {
            san.push(mark);
        }
        san
    }

    /// What SAN adds after the piece letter so `m` names one piece: nothing
    /// if no other `kind` reaches its square, else its file if that tells
    /// them apart, else its rank, else both.
    fn disambiguation(&self, m: Move, kind: PieceKind, legal_moves: &[Move]) -> String {
        let rivals: Vec<Square> = legal_moves
            .iter()
            .filter(|other| {
                other.to == m.to
                    && other.from != m.from
                    && self.piece_on[other.from.index()].kind() == Some(kind)
            })
            .map(|other| other.from)
            .collect();
        if rivals.is_empty() {
            String::new()
        } else if rivals.iter().all(|sq| sq.file() != m.from.file()) {
            m.from.file_char().to_string()
        } else if rivals.iter().all(|sq| sq.rank() != m.from.rank()) {
            m.from.rank_char().to_string()
        } else {
            m.from.to_string()
        }
    }

    /// `+` if `m` gives check, `#` if it mates.
    fn check_mark(&self, m: Move) -> Option<char> {
        let mut after = self.clone();
        after.make_move(m);
        after
            .in_check()
            .then(|| if after.has_legal_move() { '+' } else { '#' })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::random_game_positions;
    use crate::types::START_FEN;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn the_start_position_is_the_one_its_fen_describes() {
        let parsed = Board::from_fen(START_FEN).unwrap();
        let start = Board::start();

        assert_eq!(start.to_fen(), START_FEN);
        assert_eq!(start.zobrist, parsed.zobrist);
        assert_eq!(start.history, parsed.history);
    }

    #[test]
    fn played_games_keep_the_same_legal_moves_as_a_board_read_from_their_fen() {
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..300 {
            let mut board = Board::from_fen(START_FEN).unwrap();
            for _ in 0..120 {
                let mut played = MoveList::new();
                board.generate_legal_moves(&mut played);
                let mut fresh_moves = MoveList::new();
                Board::from_fen(&board.to_fen())
                    .unwrap()
                    .generate_legal_moves(&mut fresh_moves);
                let mut ours: Vec<_> = played
                    .as_slice()
                    .iter()
                    .map(|m| (m.from, m.to, m.promotion()))
                    .collect();
                let mut fresh: Vec<_> = fresh_moves
                    .as_slice()
                    .iter()
                    .map(|m| (m.from, m.to, m.promotion()))
                    .collect();
                ours.sort_unstable_by_key(|&(f, t, p)| (f, t, p.map(|k| k as u8)));
                fresh.sort_unstable_by_key(|&(f, t, p)| (f, t, p.map(|k| k as u8)));
                assert_eq!(ours, fresh, "{}", board.to_fen());
                if played.is_empty() {
                    break;
                }
                let m = played.get(rng.gen_range(0..played.len()));
                board.make_move(m);
            }
        }
    }

    #[test]
    fn pseudo_legality_agrees_with_the_generator_for_moves_from_anywhere() {
        let positions = random_game_positions(11, 40, 80);
        let mut candidates: Vec<Move> = (0..=u16::MAX).map(Move::from).collect();
        for board in &positions {
            let mut moves = MoveList::new();
            board.generate_pseudo_legal_moves(&mut moves);
            candidates.extend_from_slice(moves.as_slice());
        }
        candidates.sort_unstable_by_key(|&m| u16::from(m));
        candidates.dedup();

        for board in positions.iter().step_by(40) {
            let mut generated = MoveList::new();
            board.generate_pseudo_legal_moves(&mut generated);
            for &m in &candidates {
                assert_eq!(
                    board.is_pseudo_legal(m),
                    generated.as_slice().contains(&m),
                    "{m:?} in {}",
                    board.to_fen()
                );
            }
        }
    }

    #[test]
    fn making_a_move_keeps_the_keys_incremental_and_unmaking_restores_them() {
        for before in random_game_positions(13, 60, 100) {
            let mut moves = MoveList::new();
            before.generate_legal_moves(&mut moves);
            for &m in moves.as_slice() {
                let mut board = before.clone();
                let undo = board.make_move(m);
                let mut recomputed = board.clone();
                recomputed.recompute_zobrist();
                assert_eq!(
                    board.zobrist,
                    recomputed.zobrist,
                    "{m:?} from {}",
                    before.to_fen()
                );
                assert_eq!(
                    board.all_pieces,
                    board.pieces_of(Color::White) | board.pieces_of(Color::Black)
                );

                board.unmake_move(m, undo);
                assert_eq!(
                    (board.zobrist, board.to_fen(), board.all_pieces),
                    (before.zobrist, before.to_fen(), before.all_pieces),
                    "{m:?} from {}",
                    before.to_fen()
                );
            }
        }
    }

    /// `text`, a UCI move legal in `fen`, in SAN.
    fn san(fen: &str, text: &str) -> String {
        let board = Board::from_fen(fen).unwrap();
        let m = crate::uci_io::parse_uci_move(&board, text).unwrap();
        let mut legal = MoveList::new();
        board.generate_legal_moves(&mut legal);
        board.to_san(m, legal.as_slice())
    }

    #[test]
    fn san_names_the_file_rank_or_square_that_tells_two_pieces_apart() {
        assert_eq!(san("4k3/8/8/8/8/8/8/1N1K1N2 w - - 0 1", "b1d2"), "Nbd2");
        assert_eq!(san("4k3/8/8/R7/8/8/8/R3K3 w - - 0 1", "a1a3"), "R1a3");
        assert_eq!(san("4k3/8/8/8/8/Q7/8/Q1Q1K3 w - - 0 1", "a1b2"), "Qa1b2");
    }

    #[test]
    fn san_marks_check_and_mate() {
        assert_eq!(san("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a8"), "Ra8+");
        assert_eq!(san("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"), "Ra8#");
    }

    #[test]
    fn san_writes_pawn_captures_promotions_and_castling() {
        assert_eq!(san("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), "exd5");
        assert_eq!(san("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"), "axb8=Q+");
        assert_eq!(san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"), "O-O");
        assert_eq!(san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"), "O-O-O");
    }

    #[test]
    fn unmaking_restores_the_key_whatever_the_history_holds() {
        let mut board = Board::from_fen(START_FEN).unwrap();
        board.history.clear();
        let before = board.zobrist;
        let mut legal = MoveList::new();
        board.generate_legal_moves(&mut legal);
        let m = legal.get(0);

        let undo = board.make_move(m);
        board.unmake_move(m, undo);
        let null_undo = board.make_null_move();
        board.unmake_null_move(null_undo);

        assert_eq!(board.zobrist, before);
    }

    #[test]
    fn insufficient_material_covers_lone_minors_and_same_colored_bishops() {
        let dead = [
            "8/2k5/4K3/8/8/8/8/8 w - - 0 1",
            "8/2k5/4K3/8/8/8/8/2N5 w - - 1 126",
            "8/8/2kb4/8/8/8/2K5/8 b - - 1 123",
            "8/8/2kb4/8/8/8/2K5/4B3 w - - 0 1",
        ];
        let alive = [
            "8/8/2kb4/8/8/8/2K5/3B4 w - - 0 1",
            "8/8/2kn4/8/8/8/2K5/3N4 w - - 0 1",
            "8/8/2k5/8/8/8/2K5/2NN4 w - - 0 1",
            "8/8/2k5/8/8/8/2KP4/8 w - - 0 1",
            "8/8/2k5/8/8/8/2K5/7R w - - 0 1",
        ];
        for fen in dead {
            assert!(
                Board::from_fen(fen).unwrap().has_insufficient_material(),
                "{fen}"
            );
        }
        for fen in alive {
            assert!(
                !Board::from_fen(fen).unwrap().has_insufficient_material(),
                "{fen}"
            );
        }
    }

    /// The FENs the perft suite checks, and an en-passant position.
    const SPLIT_FENS: [&str; 6] = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    ];

    #[test]
    fn captures_and_quiets_together_are_the_pseudo_legal_moves() {
        let fixed = SPLIT_FENS.iter().map(|fen| Board::from_fen(fen).unwrap());
        for board in fixed.chain(random_game_positions(23, 20, 80)) {
            let mut all = MoveList::new();
            board.generate_pseudo_legal_moves(&mut all);
            let mut split = MoveList::new();
            board.generate_captures(&mut split);
            let mut quiets = MoveList::new();
            board.generate_quiets(&mut quiets);
            for &m in quiets.as_slice() {
                split.push(m);
            }

            let mut all_keys: Vec<_> = all.as_slice().iter().map(|&m| u16::from(m)).collect();
            let mut split_keys: Vec<_> = split.as_slice().iter().map(|&m| u16::from(m)).collect();
            all_keys.sort_unstable();
            split_keys.sort_unstable();
            assert_eq!(all_keys, split_keys, "{}", board.to_fen());
        }
    }

    fn play(board: &mut Board, moves: &[&str]) {
        for mv in moves {
            let m = crate::uci_io::parse_uci_move(board, mv).unwrap();
            board.make_move(m);
        }
    }

    const KNIGHT_SHUFFLE: [&str; 4] = ["g1f3", "g8f6", "f3g1", "f6g8"];

    #[test]
    fn single_repeat_before_root_is_not_a_search_draw() {
        let mut board = Board::from_fen(START_FEN).unwrap();
        play(&mut board, &KNIGHT_SHUFFLE);
        assert!(!board.is_repetition(0));
    }

    #[test]
    fn single_repeat_inside_search_tree_is_a_draw() {
        let mut board = Board::from_fen(START_FEN).unwrap();
        play(&mut board, &KNIGHT_SHUFFLE);
        assert!(board.is_repetition(KNIGHT_SHUFFLE.len() + 1));
    }

    #[test]
    fn threefold_before_root_is_a_draw() {
        let mut board = Board::from_fen(START_FEN).unwrap();
        play(&mut board, &KNIGHT_SHUFFLE);
        play(&mut board, &KNIGHT_SHUFFLE);
        assert!(board.is_repetition(0));
        assert!(board.is_draw_by_repetition());
    }

    #[test]
    fn null_move_resets_and_restores_plies_from_null() {
        let mut board = Board::from_fen(START_FEN).unwrap();
        play(&mut board, &KNIGHT_SHUFFLE[..2]);
        let undo = board.make_null_move();
        assert_eq!(board.plies_from_null, 0);
        board.unmake_null_move(undo);
        assert_eq!(board.plies_from_null, 2);
    }

    #[test]
    fn repetition_does_not_look_past_a_null_move() {
        let mut board = Board::from_fen(START_FEN).unwrap();
        play(&mut board, &KNIGHT_SHUFFLE);
        board.plies_from_null = 3;
        assert!(!board.is_repetition(KNIGHT_SHUFFLE.len() + 1));
    }

    #[test]
    fn game_level_repetition_counts_position_after_last_irreversible_move() {
        let mut board = Board::from_fen(START_FEN).unwrap();
        play(&mut board, &["e2e3"]);
        play(&mut board, &["g8f6", "g1f3", "f6g8", "f3g1"]);
        play(&mut board, &["g8f6", "g1f3", "f6g8", "f3g1"]);
        assert!(board.is_draw_by_repetition());
    }
}
