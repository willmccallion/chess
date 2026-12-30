use crate::adjudication::{AdjudicationRules, Adjudicator};
use crate::board::Board;
use crate::time::Millis;
use crate::types::{Centipawns, Color, MoveList, START_FEN};
use crate::uci_client::{Analysis, UciEngine};
use crate::uci_io::parse_uci_move;
use std::num::NonZeroU64;
use std::time::Instant;

/// When engine matches stop playing a settled game: both engines see one side 1000 cp
/// ahead or mating for three moves each, or both see it level for eight moves each from
/// move 34 on.
const MATCH_ADJUDICATION: AdjudicationRules = AdjudicationRules {
    win_score: Centipawns::new(1000),
    win_plies: 6,
    draw_score: Centipawns::new(10),
    draw_plies: 16,
    draw_min_ply: 68,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameResult {
    WhiteWin,
    BlackWin,
    Draw,
}

impl GameResult {
    /// The result as PGN writes it.
    pub const fn pgn_token(self) -> &'static str {
        match self {
            Self::WhiteWin => "1-0",
            Self::BlackWin => "0-1",
            Self::Draw => "1/2-1/2",
        }
    }

    pub fn from_pgn_token(token: &str) -> Option<Self> {
        [Self::WhiteWin, Self::BlackWin, Self::Draw]
            .into_iter()
            .find(|result| result.pgn_token() == token)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GameEndReason {
    Checkmate,
    Stalemate,
    Repetition,
    FiftyMoveRule,
    InsufficientMaterial,
    MoveLimitExceeded,
    IllegalMove,
    EngineCrash,
    FlagFall,
    /// Both engines' scores showed the result was settled.
    Adjudication,
}

/// How a game or puzzle went for one side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    Win,
    Draw,
    Loss,
}

impl Outcome {
    /// The outcome for whoever played `side`.
    pub const fn of(result: GameResult, side: Color) -> Self {
        match (result, side) {
            (GameResult::Draw, _) => Self::Draw,
            (GameResult::WhiteWin, Color::White) | (GameResult::BlackWin, Color::Black) => {
                Self::Win
            }
            (GameResult::WhiteWin, Color::Black) | (GameResult::BlackWin, Color::White) => {
                Self::Loss
            }
        }
    }

    pub const fn points(self) -> f64 {
        match self {
            Self::Win => 1.0,
            Self::Draw => 0.5,
            Self::Loss => 0.0,
        }
    }

    /// +1 for a win, 0 for a draw and -1 for a loss.
    pub(crate) const fn signed(self) -> i32 {
        match self {
            Self::Win => 1,
            Self::Draw => 0,
            Self::Loss => -1,
        }
    }
}

/// Wins, losses and draws from one engine's side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wdl {
    pub(crate) wins: usize,
    pub(crate) losses: usize,
    pub(crate) draws: usize,
}

impl Wdl {
    pub(crate) const fn add(&mut self, result: Outcome) {
        match result {
            Outcome::Win => self.wins += 1,
            Outcome::Loss => self.losses += 1,
            Outcome::Draw => self.draws += 1,
        }
    }

    pub(crate) const fn games(self) -> usize {
        self.wins + self.losses + self.draws
    }

    pub(crate) fn points(self) -> f64 {
        self.wins as f64 + self.draws as f64 * 0.5
    }

    /// The same games from the opponent's side.
    pub(crate) const fn opponent(self) -> Self {
        Self {
            wins: self.losses,
            losses: self.wins,
            draws: self.draws,
        }
    }
}

pub struct GameOutcome {
    pub result: GameResult,
    pub reason: GameEndReason,
    pub move_count: usize,
}

/// One side's clock: starting time and the increment added after each move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GameClock {
    pub base: Millis,
    pub increment: Millis,
}

/// What limits the two sides' thinking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    Clocks {
        white: GameClock,
        black: GameClock,
    },
    /// Both sides search this many nodes every move and no time is kept, so results depend
    /// on neither the machine's load nor how fast each engine searches.
    NodesPerMove(NonZeroU64),
}

impl Pace {
    /// The pace with the two sides' clocks exchanged.
    #[must_use]
    pub const fn with_sides_swapped(self) -> Self {
        match self {
            Self::Clocks { white, black } => Self::Clocks {
                white: black,
                black: white,
            },
            Self::NodesPerMove(_) => self,
        }
    }
}

/// A position a game can start from: a FEN that reads as a legal board.
#[derive(Clone)]
pub struct StartPosition {
    fen: String,
    board: Board,
}

impl StartPosition {
    /// The position `fen` describes, or why it describes none.
    pub fn parse(fen: &str) -> Result<Self, String> {
        let board =
            Board::from_fen(fen).map_err(|e| format!("invalid start position '{fen}': {e}"))?;
        Ok(Self {
            fen: fen.to_string(),
            board,
        })
    }

    /// The position as a FEN.
    pub fn fen(&self) -> &str {
        &self.fen
    }
}

pub struct GameConfig {
    pub pace: Pace,
    pub max_moves: usize,
    pub start: StartPosition,
}

impl std::fmt::Display for GameEndReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Checkmate => write!(f, "checkmate"),
            Self::Stalemate => write!(f, "stalemate"),
            Self::Repetition => write!(f, "repetition"),
            Self::FiftyMoveRule => write!(f, "50-move rule"),
            Self::InsufficientMaterial => write!(f, "insufficient material"),
            Self::MoveLimitExceeded => write!(f, "move limit"),
            Self::IllegalMove => write!(f, "illegal move"),
            Self::EngineCrash => write!(f, "engine crash"),
            Self::FlagFall => write!(f, "flag fall"),
            Self::Adjudication => write!(f, "adjudication"),
        }
    }
}

fn report_rejected_move(engine: &str, bestmove: &str, board: &Board) {
    eprintln!(
        "{engine} played illegal move '{bestmove}' in {}",
        board.to_fen()
    );
}

/// The result if the game is over in `board` by the rules: mate, stalemate, threefold
/// repetition, the 50-move rule or insufficient mating material.
pub fn position_outcome(board: &Board) -> Option<(GameResult, GameEndReason)> {
    let mut legal = MoveList::new();
    board.generate_legal_moves(&mut legal);
    if legal.is_empty() {
        return Some(if board.in_check() {
            (win_for(board.turn().other()), GameEndReason::Checkmate)
        } else {
            (GameResult::Draw, GameEndReason::Stalemate)
        });
    }
    let draw_reason = if board.is_draw_by_repetition() {
        GameEndReason::Repetition
    } else if board.halfmove_clock() >= 100 {
        GameEndReason::FiftyMoveRule
    } else if board.has_insufficient_material() {
        GameEndReason::InsufficientMaterial
    } else {
        return None;
    };
    Some((GameResult::Draw, draw_reason))
}

/// The result when `winner` wins.
pub const fn win_for(winner: Color) -> GameResult {
    match winner {
        Color::White => GameResult::WhiteWin,
        Color::Black => GameResult::BlackWin,
    }
}

pub fn play_game(white: &mut UciEngine, black: &mut UciEngine, config: &GameConfig) -> GameOutcome {
    start_new_game(white, "white");
    start_new_game(black, "black");
    let mut game = Game::new(config);
    loop {
        if let Some((result, reason)) = game.result_by_rules(config.max_moves) {
            return game.outcome(result, reason);
        }
        let engine = match game.board.turn() {
            Color::White => &mut *white,
            Color::Black => &mut *black,
        };
        let called = match game.play_turn(engine) {
            Ok(called) => called,
            Err(reason) => return game.outcome(win_for(game.board.turn().other()), reason),
        };
        // The rules name the ending when the move that settled the scores also ended
        // the game.
        if let Some(result) = called
            && game.result_by_rules(config.max_moves).is_none()
        {
            return game.outcome(result, GameEndReason::Adjudication);
        }
    }
}

fn start_new_game(engine: &mut UciEngine, side: &str) {
    if let Err(e) = engine.new_game() {
        eprintln!("Warning: {side} engine new_game failed: {e}");
    }
}

/// Both sides' time left and the increment each gains after a move.
struct Clocks {
    white: Millis,
    black: Millis,
    white_increment: Millis,
    black_increment: Millis,
}

impl Clocks {
    const fn new(white: GameClock, black: GameClock) -> Self {
        Self {
            white: white.base,
            black: black.base,
            white_increment: white.increment,
            black_increment: black.increment,
        }
    }

    /// Has `engine`, playing `side`, search its position on the clock and charges it for
    /// the time it took.
    fn search(&mut self, engine: &mut UciEngine, side: Color) -> Result<Analysis, GameEndReason> {
        let start = Instant::now();
        let reply = engine
            .go(
                self.white,
                self.black,
                self.white_increment,
                self.black_increment,
            )
            .map_err(|_| GameEndReason::EngineCrash)?;
        self.charge(side, Millis::from_duration(start.elapsed()))?;
        Ok(reply)
    }

    /// Charges `side` for a move that took `elapsed`, then adds its
    /// increment, unless its flag fell first.
    fn charge(&mut self, side: Color, elapsed: Millis) -> Result<(), GameEndReason> {
        let (left, increment) = match side {
            Color::White => (&mut self.white, self.white_increment),
            Color::Black => (&mut self.black, self.black_increment),
        };
        *left -= elapsed;
        if *left <= Millis::ZERO {
            return Err(GameEndReason::FlagFall);
        }
        *left += increment;
        Ok(())
    }
}

/// What each side may still spend in a game in progress.
enum Allowance {
    Clocks(Clocks),
    NodesPerMove(NonZeroU64),
}

impl Allowance {
    const fn new(pace: Pace) -> Self {
        match pace {
            Pace::Clocks { white, black } => Self::Clocks(Clocks::new(white, black)),
            Pace::NodesPerMove(nodes) => Self::NodesPerMove(nodes),
        }
    }

    /// Has `engine`, playing `side`, search its position within what `side` may spend.
    fn search(&mut self, engine: &mut UciEngine, side: Color) -> Result<Analysis, GameEndReason> {
        match self {
            Self::Clocks(clocks) => clocks.search(engine, side),
            Self::NodesPerMove(nodes) => engine
                .go_nodes(*nodes)
                .map_err(|_| GameEndReason::EngineCrash),
        }
    }
}

/// A game in progress: the position, the moves that reached it, what each side may still
/// spend and the engines' scores so far.
struct Game<'a> {
    /// The start FEN to send engines, or `None` for the standard start.
    start_fen: Option<&'a str>,
    board: Board,
    moves: Vec<String>,
    allowance: Allowance,
    adjudicator: Adjudicator,
}

impl<'a> Game<'a> {
    fn new(config: &'a GameConfig) -> Self {
        Self {
            start_fen: (config.start.fen() != START_FEN).then(|| config.start.fen()),
            board: config.start.board.clone(),
            moves: Vec::new(),
            allowance: Allowance::new(config.pace),
            adjudicator: Adjudicator::new(MATCH_ADJUDICATION),
        }
    }

    /// The result if the rules or the move limit have ended the game.
    fn result_by_rules(&self, max_moves: usize) -> Option<(GameResult, GameEndReason)> {
        if self.moves.len() / 2 >= max_moves {
            return Some((GameResult::Draw, GameEndReason::MoveLimitExceeded));
        }
        position_outcome(&self.board)
    }

    const fn outcome(&self, result: GameResult, reason: GameEndReason) -> GameOutcome {
        GameOutcome {
            result,
            reason,
            move_count: self.moves.len(),
        }
    }

    /// Asks `engine` for the side to move's move and plays it, returning the result if the
    /// engines' scores now settle the game, or says why that side loses instead.
    fn play_turn(&mut self, engine: &mut UciEngine) -> Result<Option<GameResult>, GameEndReason> {
        engine
            .set_position(self.start_fen, &self.moves)
            .map_err(|_| GameEndReason::EngineCrash)?;
        let reply = self.allowance.search(engine, self.board.turn())?;
        let bestmove = reply.best_move.unwrap_or_default();
        let Some(m) = parse_uci_move(&self.board, &bestmove) else {
            report_rejected_move(&engine.name, &bestmove, &self.board);
            return Err(GameEndReason::IllegalMove);
        };
        let called = reply.score.and_then(|score| {
            self.adjudicator
                .observe(score.into(), self.board.turn(), self.moves.len())
        });
        self.board.make_move(m);
        self.moves.push(bestmove);
        Ok(called)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pgn_tokens_read_back_as_the_same_result() {
        for result in [GameResult::WhiteWin, GameResult::BlackWin, GameResult::Draw] {
            assert_eq!(GameResult::from_pgn_token(result.pgn_token()), Some(result));
        }
    }

    #[test]
    fn an_unknown_pgn_token_is_not_a_result() {
        assert_eq!(GameResult::from_pgn_token("*"), None);
        assert_eq!(GameResult::from_pgn_token("1/2"), None);
    }

    fn outcome_of(fen: &str) -> Option<(GameResult, GameEndReason)> {
        position_outcome(&Board::from_fen(fen).unwrap())
    }

    #[test]
    fn a_mated_side_loses() {
        let fools_mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3";

        assert_eq!(
            outcome_of(fools_mate),
            Some((GameResult::BlackWin, GameEndReason::Checkmate))
        );
    }

    #[test]
    fn a_side_with_no_move_and_no_check_is_stalemated() {
        assert_eq!(
            outcome_of("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"),
            Some((GameResult::Draw, GameEndReason::Stalemate))
        );
    }

    #[test]
    fn the_third_occurrence_of_a_position_is_a_draw_and_the_second_is_not() {
        let mut board = Board::from_fen(START_FEN).unwrap();
        let mut outcomes = Vec::new();
        for text in [
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ] {
            let m = parse_uci_move(&board, text).unwrap();
            board.make_move(m);
            outcomes.push(position_outcome(&board));
        }

        assert_eq!(outcomes[3], None, "the start position's second occurrence");
        assert_eq!(
            outcomes[7],
            Some((GameResult::Draw, GameEndReason::Repetition))
        );
    }

    #[test]
    fn a_hundred_plies_without_capture_or_pawn_move_is_a_draw() {
        assert_eq!(
            outcome_of("4k3/8/8/8/8/8/R7/4K3 w - - 100 80"),
            Some((GameResult::Draw, GameEndReason::FiftyMoveRule))
        );
    }

    #[test]
    fn a_lone_knight_cannot_mate() {
        assert_eq!(
            outcome_of("4k3/8/8/8/8/8/8/4K1N1 w - - 0 1"),
            Some((GameResult::Draw, GameEndReason::InsufficientMaterial))
        );
    }

    /// An engine that plays a fixed opening's next move, reporting `score cp <score>`
    /// before each.
    #[cfg(unix)]
    fn scripted_engine(score: i32) -> String {
        format!(
            r#"#!/bin/sh
plies=0
while read -r line; do
    case "$line" in
        uci) echo uciok ;;
        isready) echo readyok ;;
        "position startpos moves "*) set -- $line; plies=$(($# - 3)) ;;
        position*) plies=0 ;;
        go*)
            set -- e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 b1c3 d7d6
            shift $plies
            echo "info depth 1 score cp {score}"
            echo "bestmove $1" ;;
        quit) exit 0 ;;
    esac
done
"#
        )
    }

    /// The scripted engine, but only answering a search for exactly `nodes` nodes.
    #[cfg(unix)]
    fn node_limited_engine(nodes: u64) -> String {
        scripted_engine(0).replace("go*)", &format!("\"go nodes {nodes}\")"))
    }

    const fn clock(base_ms: i64) -> GameClock {
        GameClock {
            base: Millis::new(base_ms),
            increment: Millis::ZERO,
        }
    }

    /// Plays a game of at most five moves each between engines reporting these scores.
    #[cfg(unix)]
    fn play_scripted_game(name: &str, white_score: i32, black_score: i32) -> GameOutcome {
        let pace = Pace::Clocks {
            white: clock(60_000),
            black: clock(60_000),
        };
        play_five_moves(
            name,
            &scripted_engine(white_score),
            &scripted_engine(black_score),
            pace,
        )
    }

    /// Plays a game of at most five moves each between two engine scripts.
    #[cfg(unix)]
    fn play_five_moves(name: &str, white: &str, black: &str, pace: Pace) -> GameOutcome {
        use crate::test_support::write_engine;
        let dir = std::env::temp_dir().join(format!("chess-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let white_path = write_engine(&dir, "white", white);
        let black_path = write_engine(&dir, "black", black);
        let mut white = UciEngine::start(&white_path, &[], None).unwrap();
        let mut black = UciEngine::start(&black_path, &[], None).unwrap();
        let config = GameConfig {
            pace,
            max_moves: 5,
            start: StartPosition::parse(START_FEN).unwrap(),
        };

        let outcome = play_game(&mut white, &mut black, &config);

        std::fs::remove_dir_all(&dir).unwrap();
        outcome
    }

    #[cfg(unix)]
    #[test]
    fn a_game_both_engines_see_as_won_is_adjudicated_after_three_moves_each() {
        let outcome = play_scripted_game("agreed-win", 1500, -1500);

        assert_eq!(outcome.result, GameResult::WhiteWin);
        assert_eq!(outcome.reason, GameEndReason::Adjudication);
        assert_eq!(outcome.move_count, 6);
    }

    #[cfg(unix)]
    #[test]
    fn a_game_each_engine_thinks_it_is_winning_is_played_on() {
        let outcome = play_scripted_game("disputed-win", 1500, 1500);

        assert_eq!(outcome.reason, GameEndReason::MoveLimitExceeded);
        assert_eq!(outcome.move_count, 10);
    }

    #[cfg(unix)]
    #[test]
    fn a_node_paced_game_asks_both_engines_for_that_many_nodes_every_move() {
        let engine = node_limited_engine(2500);
        let pace = Pace::NodesPerMove(NonZeroU64::new(2500).unwrap());

        let outcome = play_five_moves("node-paced", &engine, &engine, pace);

        assert_eq!(outcome.reason, GameEndReason::MoveLimitExceeded);
        assert_eq!(outcome.move_count, 10);
    }

    #[test]
    fn swapping_sides_exchanges_the_clocks_and_keeps_a_node_count() {
        let clocks = Pace::Clocks {
            white: clock(1000),
            black: clock(2000),
        };
        let nodes = Pace::NodesPerMove(NonZeroU64::MIN);

        assert_eq!(
            clocks.with_sides_swapped(),
            Pace::Clocks {
                white: clock(2000),
                black: clock(1000),
            }
        );
        assert_eq!(nodes.with_sides_swapped(), nodes);
    }

    #[test]
    fn a_position_with_moves_and_material_goes_on() {
        assert_eq!(outcome_of(START_FEN), None);
        assert_eq!(outcome_of("4k3/8/8/8/8/8/R7/4K3 w - - 99 80"), None);
    }
}
