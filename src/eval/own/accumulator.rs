//! Accumulators for every position on the current line, updated lazily from the piece
//! changes each move records. A side's features depend on where its king is, so a king move
//! that changes that side's view rebuilds its accumulator instead, from the last accumulator
//! that side had with the new view and the pieces that have moved since.

use super::network::{Column, KING_BUCKET_LAYOUT, KING_BUCKETS, Network, PIECE_SQUARE_INPUTS};
use crate::eval::simd::update_rows_from;
use crate::eval::{
    Change, FeatureChanges, MAX_PIECE_CHANGES, PieceChange, PositionView, record_piece_changes,
};
use crate::types::{Bitboard, Color, Move, Piece, PieceKind, StackVec};

/// How one side indexes its features: by its king's bucket, on a board mirrored left to
/// right whenever that king is on files e–h, as bullet's `ChessBucketsMirrored` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct KingView {
    bucket_offset: usize,
    file_flip: usize,
}

impl KingView {
    const MIRROR: usize = 0b111;

    pub(super) const fn new(perspective: Color, king_square: usize) -> Self {
        let square = relative_square(perspective, king_square);
        let file = square % 8;
        let is_mirrored = file > 3;
        let folded_file = if is_mirrored { 7 - file } else { file };
        Self {
            bucket_offset: PIECE_SQUARE_INPUTS * KING_BUCKET_LAYOUT[square / 8 * 4 + folded_file],
            file_flip: if is_mirrored { Self::MIRROR } else { 0 },
        }
    }

    pub(super) const fn of(position: PositionView, perspective: Color) -> Self {
        Self::new(perspective, position.king_square(perspective))
    }

    /// `owner`'s `kind` on `square` within one block of piece-square inputs: the
    /// perspective's own pieces first, ranks flipped for Black and files for a mirrored view.
    pub(super) const fn mirrored_feature(
        self,
        perspective: Color,
        owner: Color,
        kind: PieceKind,
        square: usize,
    ) -> usize {
        let side = if owner as usize == perspective as usize {
            0
        } else {
            384
        };
        side + 64 * kind as usize + (relative_square(perspective, square) ^ self.file_flip)
    }

    /// This view's slot among the `VIEWS` a side can have.
    const fn index(self) -> usize {
        2 * (self.bucket_offset / PIECE_SQUARE_INPUTS) + self.file_flip % 2
    }
}

/// `square` seen from `perspective`: ranks flipped for Black.
const fn relative_square(perspective: Color, square: usize) -> usize {
    match perspective {
        Color::White => square,
        Color::Black => square ^ 0b11_1000,
    }
}

/// Bullet's index of `owner`'s `kind` on `square`, seen from `perspective` with `view`: the
/// king's bucket, then the perspective's own pieces before the other side's.
pub(super) const fn feature_index(
    perspective: Color,
    view: KingView,
    owner: Color,
    kind: PieceKind,
    square: usize,
) -> usize {
    view.bucket_offset + view.mirrored_feature(perspective, owner, kind, square)
}

fn piece_feature(perspective: Color, view: KingView, piece: Piece, square: usize) -> Option<usize> {
    Some(feature_index(
        perspective,
        view,
        piece.color()?,
        piece.kind()?,
        square,
    ))
}

/// Features active in `position` from `perspective`.
pub fn active_features(position: PositionView, perspective: Color) -> impl Iterator<Item = usize> {
    let view = KingView::of(position, perspective);
    (0..64).filter_map(move |square| {
        piece_feature(perspective, view, position.piece_on[square], square)
    })
}

/// Whether `changes` move `perspective`'s king to a square it views the board differently from.
fn changes_king_view(perspective: Color, changes: &[PieceChange]) -> bool {
    let king = Piece::from_kind(PieceKind::King, perspective);
    let king_square = |action| {
        changes
            .iter()
            .find(|change| change.piece == king && change.action == action)
            .map(|change| change.sq)
    };
    match (king_square(Change::Remove), king_square(Change::Add)) {
        (Some(from), Some(to)) => {
            KingView::new(perspective, from) != KingView::new(perspective, to)
        }
        _ => false,
    }
}

/// Every view a side can have: each king bucket, mirrored or not.
const VIEWS: usize = 2 * KING_BUCKETS;

/// Accumulators of one position, indexed by perspective.
type Pair = [Column; 2];

/// A FEN can hold more pieces than a game, but never more than one per square.
const MAX_PIECES: usize = 64;

/// `out = base` plus the added features' weights minus the removed ones', in one pass.
fn accumulate<const N: usize>(
    net: &Network,
    base: &Column,
    features: &FeatureChanges<N>,
    out: &mut Column,
) {
    update_rows_from(
        &base.0,
        &mut out.0,
        net.feature_weights(),
        features.adds.as_slice(),
        features.subs.as_slice(),
    );
}

/// The accumulator one side last rebuilt with one view, and the pieces it summed.
#[derive(Clone)]
struct Rebuilt {
    accumulator: Column,
    /// Each piece's squares, indexed by `Piece::index`.
    pieces: [Bitboard; 13],
}

impl Rebuilt {
    const fn empty(net: &Network) -> Self {
        Self {
            accumulator: net.feature_bias,
            pieces: [0; 13],
        }
    }

    /// Features to add and remove, as seen with `view`, to turn these pieces into `position`'s.
    fn changes_to(
        &self,
        position: PositionView,
        perspective: Color,
        view: KingView,
    ) -> FeatureChanges<MAX_PIECES> {
        let mut features = FeatureChanges::default();
        for piece in Piece::ALL {
            let now = position.piece_bb[piece.index()];
            let before = self.pieces[piece.index()];
            for (squares, change) in [
                (now & !before, Change::Add),
                (before & !now, Change::Remove),
            ] {
                push_features(&mut features, perspective, view, piece, squares, change);
            }
        }
        features
    }
}

fn push_features(
    features: &mut FeatureChanges<MAX_PIECES>,
    perspective: Color,
    view: KingView,
    piece: Piece,
    mut squares: Bitboard,
    change: Change,
) {
    while squares != 0 {
        let square = squares.trailing_zeros() as usize;
        squares &= squares - 1;
        if let Some(feature) = piece_feature(perspective, view, piece, square) {
            features.push(feature, change);
        }
    }
}

#[derive(Clone)]
struct Ply {
    /// What the move into this position changed.
    changes: StackVec<PieceChange, MAX_PIECE_CHANGES>,
    accumulators: Pair,
    /// The view each accumulator was computed with.
    views: [KingView; 2],
    computed: [bool; 2],
    /// Whether the move into this position changed a side's king view, so that side's
    /// accumulator cannot be updated from the previous one.
    rebuilds: [bool; 2],
}

impl Ply {
    fn new() -> Self {
        Self {
            changes: StackVec::default(),
            accumulators: [Column::ZERO; 2],
            views: [KingView::new(Color::White, 0); 2],
            computed: [false; 2],
            rebuilds: [false; 2],
        }
    }
}

pub struct AccumulatorStack {
    plies: Vec<Ply>,
    top: usize,
    /// The last rebuild with each view, indexed by perspective then `KingView::index`.
    rebuilt: Vec<Option<Rebuilt>>,
}

/// A copy rooted at the current position, without the line that led to it: a search never
/// steps back past its root, and a stack that does refreshes as a mid-line board would.
impl Clone for AccumulatorStack {
    fn clone(&self) -> Self {
        Self {
            plies: vec![self.plies[self.top].clone()],
            top: 0,
            rebuilt: self.rebuilt.clone(),
        }
    }
}

impl Default for AccumulatorStack {
    fn default() -> Self {
        Self::new()
    }
}

impl AccumulatorStack {
    pub fn new() -> Self {
        Self {
            plies: vec![Ply::new()],
            top: 0,
            rebuilt: std::iter::repeat_with(|| None).take(2 * VIEWS).collect(),
        }
    }

    /// Forgets the line: the current position becomes an uncomputed root.
    pub fn reset(&mut self) {
        self.top = 0;
        self.plies[0].computed = [false; 2];
    }

    /// Records `m`, about to be made in `before`.
    pub fn push_move(&mut self, before: PositionView, m: Move) {
        self.top += 1;
        if self.plies.len() == self.top {
            self.plies.push(Ply::new());
        }
        let ply = &mut self.plies[self.top];
        ply.computed = [false; 2];
        ply.changes.clear();
        record_piece_changes(before, m, &mut ply.changes);
        let changes = ply.changes.as_slice();
        ply.rebuilds = [Color::White, Color::Black].map(|side| changes_king_view(side, changes));
    }

    /// Steps back a move. Past the first ply the stack recorded, as on a
    /// board whose state was made mid-line, the position is one it never
    /// held, so it is forgotten and refreshed when next evaluated.
    pub fn pop_move(&mut self) {
        if self.top == 0 {
            self.reset();
        } else {
            self.top -= 1;
        }
    }

    /// Accumulators of the current position, which is `position`.
    pub fn current(&mut self, net: &Network, position: PositionView) -> &Pair {
        for perspective in [Color::White, Color::Black] {
            match self.update_base(perspective) {
                Some(base) => self.update_from(net, base, perspective),
                None => self.rebuild_top(net, position, perspective),
            }
        }
        &self.plies[self.top].accumulators
    }

    /// The latest ply whose `perspective` accumulator is computed, if every move since can
    /// be applied to it as an update.
    fn update_base(&self, perspective: Color) -> Option<usize> {
        let side = perspective as usize;
        for index in (0..=self.top).rev() {
            let ply = &self.plies[index];
            if ply.computed[side] {
                return Some(index);
            }
            if ply.rebuilds[side] {
                return None;
            }
        }
        None
    }

    fn update_from(&mut self, net: &Network, base: usize, perspective: Color) {
        let side = perspective as usize;
        for index in base + 1..=self.top {
            let (before, after) = self.plies.split_at_mut(index);
            let parent = &before[index - 1];
            let ply = &mut after[0];
            let view = parent.views[side];
            let mut features = FeatureChanges::<MAX_PIECE_CHANGES>::default();
            for change in ply.changes.as_slice() {
                if let Some(feature) = piece_feature(perspective, view, change.piece, change.sq) {
                    features.push(feature, change.action);
                }
            }
            accumulate(
                net,
                &parent.accumulators[side],
                &features,
                &mut ply.accumulators[side],
            );
            ply.views[side] = view;
            ply.computed[side] = true;
        }
    }

    fn rebuild_top(&mut self, net: &Network, position: PositionView, perspective: Color) {
        let side = perspective as usize;
        let view = KingView::of(position, perspective);
        let rebuilt =
            self.rebuilt[side * VIEWS + view.index()].get_or_insert_with(|| Rebuilt::empty(net));
        let features = rebuilt.changes_to(position, perspective, view);
        let ply = &mut self.plies[self.top];
        accumulate(
            net,
            &rebuilt.accumulator,
            &features,
            &mut ply.accumulators[side],
        );
        rebuilt.accumulator = ply.accumulators[side];
        rebuilt.pieces = *position.piece_bb;
        ply.views[side] = view;
        ply.computed[side] = true;
    }
}
