//! Self-play games for training a network.
//!
//! Each kept position is written as `<FEN> | <score> | <result>`, with the
//! search score in centipawns and the game result (1.0, 0.5 or 0.0) both from
//! White's side: the text format bullet converts to its data.

use crate::board::Board;
use crate::board::fen::FenError;
use crate::game_runner::{GameResult, position_outcome};
use crate::search::{
    Depth, NodeLimit, Score, SearchControl, SearchLimits, SearchThreads, search_reporting,
};
use crate::search_params::SearchParams;
use crate::tt::SharedTransTable;
use crate::types::{Centipawns, Color, Move, MoveList};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fmt;
use std::fs::OpenOptions;
use std::io::{self, BufRead, BufWriter, Write};
use std::ops::RangeInclusive;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const MAX_DEPTH: Depth = Depth::new(64);
/// Openings the search already scores beyond this are too lopsided to learn from.
const MAX_OPENING_SCORE: Centipawns = Centipawns::new(500);
/// Positions scored beyond this are not kept; mate scores never are.
const MAX_KEPT_SCORE: Centipawns = Centipawns::new(3000);
const MAX_GAME_PLIES: usize = 400;
const WIN_SCORE: Centipawns = Centipawns::new(2000);
const WIN_PLIES: usize = 4;
const DRAW_SCORE: Centipawns = Centipawns::new(10);
const DRAW_PLIES: usize = 8;
const DRAW_MIN_PLY: usize = 60;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(10);

/// The chance that each position eligible for training is written, so a game contributes
/// a sample of its positions rather than a run of near-identical ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeepProbability(f64);

impl KeepProbability {
    pub const ALL: Self = Self(1.0);

    /// `None` unless `probability` is in (0, 1].
    #[must_use]
    pub fn new(probability: f64) -> Option<Self> {
        (probability > 0.0 && probability <= 1.0).then_some(Self(probability))
    }
}

/// Where each game's random opening moves start from.
pub enum OpeningRoots {
    StartPosition,
    /// A position drawn uniformly from these FENs, each checked when the set was made.
    Book(Vec<String>),
}

impl OpeningRoots {
    /// Reads one FEN per line, rejecting the set if any line does not parse.
    pub fn read_book(fens: impl BufRead) -> Result<Self, String> {
        let mut book = Vec::new();
        for (index, line) in fens.lines().enumerate() {
            let line = line.map_err(|e| format!("line {}: {e}", index + 1))?;
            Board::from_fen(&line).map_err(|e| format!("line {}: {e}", index + 1))?;
            book.push(line);
        }
        if book.is_empty() {
            return Err("no positions".to_string());
        }
        Ok(Self::Book(book))
    }

    fn pick(&self, rng: &mut StdRng) -> Option<Board> {
        match self {
            Self::StartPosition => Some(Board::start()),
            Self::Book(fens) => Board::from_fen(&fens[rng.gen_range(0..fens.len())]).ok(),
        }
    }
}

pub struct DatagenConfig {
    /// Created by the run; an existing file is never overwritten.
    pub output: PathBuf,
    /// Stop once this many positions are written.
    pub positions: u64,
    pub threads: usize,
    pub nodes: NodeLimit,
    pub openings: OpeningRoots,
    /// Uniformly random moves played from the opening root before the engine takes over,
    /// a count drawn uniformly from this range for each game.
    pub random_plies: RangeInclusive<usize>,
    pub keep_probability: KeepProbability,
    pub seed: u64,
    pub hash_mb: usize,
}

/// One finished game's kept positions and result.
struct GameRecord {
    positions: Vec<(String, Centipawns)>,
    result: GameResult,
}

pub struct DatagenSummary {
    pub games: u64,
    pub positions: u64,
    pub elapsed: Duration,
}

/// Plays games on `config.threads` threads until enough positions are written.
pub fn run(config: &DatagenConfig) -> io::Result<DatagenSummary> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&config.output)?;
    let mut out = BufWriter::new(file);
    let stop = AtomicBool::new(false);
    let (sender, receiver) = mpsc::sync_channel::<GameRecord>(256);
    let start = Instant::now();
    let mut tally = Tally::default();

    thread::scope(|scope| -> io::Result<()> {
        for worker in 0..config.threads.max(1) {
            let sender = sender.clone();
            let stop = &stop;
            let seed = config.seed ^ (worker as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            thread::Builder::new()
                .name(format!("datagen-{worker}"))
                .spawn_scoped(scope, move || {
                    play_training_games(config, seed, stop, &sender);
                })?;
        }
        drop(sender);

        let mut last_report = Instant::now();
        for game in &receiver {
            write_game(&mut out, &game)?;
            tally.add(&game);
            if last_report.elapsed() >= PROGRESS_INTERVAL {
                eprintln!("{}", tally.progress(start.elapsed()));
                last_report = Instant::now();
            }
            if tally.positions >= config.positions {
                stop.store(true, Ordering::Relaxed);
            }
        }
        Ok(())
    })?;

    out.flush()?;
    eprintln!("{}", tally.progress(start.elapsed()));
    Ok(DatagenSummary {
        games: tally.games,
        positions: tally.positions,
        elapsed: start.elapsed(),
    })
}

fn play_training_games(
    config: &DatagenConfig,
    seed: u64,
    stop: &AtomicBool,
    sender: &mpsc::SyncSender<GameRecord>,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let tt = SharedTransTable::new(config.hash_mb);
    let mut threads = SearchThreads::new(1);
    while !stop.load(Ordering::Relaxed) {
        tt.clear();
        threads.clear();
        let Some(game) = play_training_game(&mut rng, &tt, &mut threads, config) else {
            continue;
        };
        if sender.send(game).is_err() {
            return;
        }
    }
}

const fn result_text(result: GameResult) -> &'static str {
    match result {
        GameResult::WhiteWin => "1.0",
        GameResult::Draw => "0.5",
        GameResult::BlackWin => "0.0",
    }
}

fn parse_result(text: &str) -> Option<GameResult> {
    [GameResult::WhiteWin, GameResult::Draw, GameResult::BlackWin]
        .into_iter()
        .find(|&result| result_text(result) == text)
}

const FIELD_SEPARATOR: &str = " | ";

fn write_game(out: &mut impl Write, game: &GameRecord) -> io::Result<()> {
    for (fen, score) in &game.positions {
        writeln!(
            out,
            "{fen}{FIELD_SEPARATOR}{score}{FIELD_SEPARATOR}{}",
            result_text(game.result)
        )?;
    }
    Ok(())
}

/// A position read back from a datagen line; score and result are from White's side.
pub struct TrainingPosition {
    pub board: Board,
    pub score: Centipawns,
    pub result: GameResult,
}

#[derive(Debug)]
pub enum TrainingLineError {
    /// The line does not have the three ` | `-separated fields; this is how many it has.
    FieldCount(usize),
    Fen(FenError),
    Score(String),
    Result(String),
}

impl fmt::Display for TrainingLineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FieldCount(count) => write!(
                f,
                "expected `<FEN> | <score> | <result>`, found {count} field(s)"
            ),
            Self::Fen(e) => write!(f, "bad FEN: {e}"),
            Self::Score(text) => write!(f, "score '{text}' is not whole centipawns"),
            Self::Result(text) => write!(f, "result '{text}' is not 1.0, 0.5 or 0.0"),
        }
    }
}

impl std::error::Error for TrainingLineError {}

/// Parses one `<FEN> | <score> | <result>` line as datagen writes it.
pub fn parse_training_line(line: &str) -> Result<TrainingPosition, TrainingLineError> {
    let fields: Vec<&str> = line.split(FIELD_SEPARATOR).collect();
    let &[fen, score, result] = fields.as_slice() else {
        return Err(TrainingLineError::FieldCount(fields.len()));
    };
    let board = Board::from_fen(fen).map_err(TrainingLineError::Fen)?;
    let score = score
        .parse()
        .map_err(|_| TrainingLineError::Score(score.to_string()))?;
    let result =
        parse_result(result).ok_or_else(|| TrainingLineError::Result(result.to_string()))?;
    Ok(TrainingPosition {
        board,
        score: Centipawns::new(score),
        result,
    })
}

/// The engine's verdict on a position, from White's side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Centipawns(Centipawns),
    /// White mates (true) or is mated (false).
    Mate(bool),
}

impl Verdict {
    fn from_search(score: Score, turn: Color) -> Self {
        let sign = if turn == Color::White { 1 } else { -1 };
        match score {
            Score::Centipawns(cp) => Self::Centipawns(cp * sign),
            Score::MateIn(moves) => Self::Mate((moves > 0) == (turn == Color::White)),
        }
    }
}

/// Ends games whose outcome is no longer in doubt.
#[derive(Default)]
struct Adjudicator {
    winning_streak: usize,
    winning_side: Option<bool>,
    quiet_streak: usize,
}

impl Adjudicator {
    /// Records the verdict at `ply`; returns a result once the game can be called.
    fn observe(&mut self, verdict: Verdict, ply: usize) -> Option<GameResult> {
        let leader = match verdict {
            Verdict::Mate(white_wins) => Some(white_wins),
            Verdict::Centipawns(cp) if cp.abs() >= WIN_SCORE => Some(cp > Centipawns::ZERO),
            Verdict::Centipawns(_) => None,
        };
        if leader.is_some() && leader == self.winning_side {
            self.winning_streak += 1;
        } else {
            self.winning_streak = usize::from(leader.is_some());
        }
        self.winning_side = leader;
        if self.winning_streak >= WIN_PLIES {
            return Some(if leader == Some(true) {
                GameResult::WhiteWin
            } else {
                GameResult::BlackWin
            });
        }

        let quiet = matches!(verdict, Verdict::Centipawns(cp) if cp.abs() <= DRAW_SCORE);
        self.quiet_streak = if quiet && ply >= DRAW_MIN_PLY {
            self.quiet_streak + 1
        } else {
            0
        };
        (self.quiet_streak >= DRAW_PLIES).then_some(GameResult::Draw)
    }
}

fn random_opening(rng: &mut StdRng, mut board: Board, plies: usize) -> Option<Board> {
    for _ in 0..plies {
        let mut moves = MoveList::new();
        board.generate_legal_moves(&mut moves);
        if moves.is_empty() {
            return None;
        }
        board.make_move(moves.get(rng.gen_range(0..moves.len())));
    }
    position_outcome(&board).is_none().then_some(board)
}

fn think(
    board: &Board,
    tt: &SharedTransTable,
    threads: &mut SearchThreads,
    nodes: NodeLimit,
) -> Option<(Move, Score)> {
    let limits = SearchLimits {
        max_depth: MAX_DEPTH,
        params: SearchParams::default(),
        wait_for_stop: false,
        nodes: Some(nodes),
        root_moves: None,
    };
    let control = SearchControl::new(None);
    let result = search_reporting(board, tt, &limits, threads, &control, &|_| {});
    Some((result.best_move?, result.score?))
}

fn play_training_game(
    rng: &mut StdRng,
    tt: &SharedTransTable,
    threads: &mut SearchThreads,
    config: &DatagenConfig,
) -> Option<GameRecord> {
    let root = config.openings.pick(rng)?;
    let plies = rng.gen_range(config.random_plies.clone());
    let mut board = random_opening(rng, root, plies)?;
    let (_, opening_score) = think(&board, tt, threads, config.nodes)?;
    if !matches!(opening_score, Score::Centipawns(cp) if cp.abs() <= MAX_OPENING_SCORE) {
        return None;
    }

    let mut positions = Vec::new();
    let mut adjudicator = Adjudicator::default();
    for ply in 0..MAX_GAME_PLIES {
        if let Some((result, _)) = position_outcome(&board) {
            return Some(GameRecord { positions, result });
        }
        let (best, score) = think(&board, tt, threads, config.nodes)?;
        let verdict = Verdict::from_search(score, board.turn());
        // A best move that changes material teaches the network little about
        // quiet play.
        if let Verdict::Centipawns(cp) = verdict
            && cp.abs() <= MAX_KEPT_SCORE
            && best.is_quiet()
            && !board.in_check()
            && rng.gen_bool(config.keep_probability.0)
        {
            positions.push((board.to_fen(), cp));
        }
        if let Some(result) = adjudicator.observe(verdict, ply) {
            return Some(GameRecord { positions, result });
        }
        board.make_move(best);
    }
    Some(GameRecord {
        positions,
        result: GameResult::Draw,
    })
}

#[derive(Default)]
struct Tally {
    games: u64,
    positions: u64,
    white_wins: u64,
    draws: u64,
    black_wins: u64,
}

impl Tally {
    const fn add(&mut self, game: &GameRecord) {
        self.games += 1;
        self.positions += game.positions.len() as u64;
        match game.result {
            GameResult::WhiteWin => self.white_wins += 1,
            GameResult::Draw => self.draws += 1,
            GameResult::BlackWin => self.black_wins += 1,
        }
    }

    fn progress(&self, elapsed: Duration) -> String {
        let seconds = elapsed.as_secs_f64().max(1e-9);
        let share = |n: u64| 100.0 * n as f64 / self.games.max(1) as f64;
        format!(
            "{} games, {} positions ({:.0}/s), white {:.1}% draw {:.1}% black {:.1}%",
            self.games,
            self.positions,
            self.positions as f64 / seconds,
            share(self.white_wins),
            share(self.draws),
            share(self.black_wins),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lasting_big_advantage_wins_and_a_brief_one_does_not() {
        let mut lasting = Adjudicator::default();
        let mut brief = Adjudicator::default();
        let big = Verdict::Centipawns(Centipawns::new(-2500));

        let lasting_results: Vec<_> = (0..WIN_PLIES)
            .map(|ply| lasting.observe(big, ply))
            .collect();
        brief.observe(big, 0);
        brief.observe(big, 1);
        let after_recovery = brief.observe(Verdict::Centipawns(Centipawns::new(50)), 2);

        assert_eq!(lasting_results.last(), Some(&Some(GameResult::BlackWin)));
        assert!(lasting_results[..WIN_PLIES - 1].iter().all(Option::is_none));
        assert_eq!(after_recovery, None);
    }

    #[test]
    fn level_endgames_are_drawn_only_after_the_opening_phase() {
        let mut early = Adjudicator::default();
        let mut late = Adjudicator::default();
        let level = Verdict::Centipawns(Centipawns::new(3));

        let early_result = (0..DRAW_PLIES)
            .map(|ply| early.observe(level, ply))
            .last()
            .flatten();
        let late_result = (0..DRAW_PLIES)
            .map(|ply| late.observe(level, DRAW_MIN_PLY + ply))
            .last()
            .flatten();

        assert_eq!(early_result, None);
        assert_eq!(late_result, Some(GameResult::Draw));
    }

    #[test]
    fn mate_scores_are_turned_into_whites_point_of_view() {
        assert_eq!(
            Verdict::from_search(Score::MateIn(2), Color::Black),
            Verdict::Mate(false)
        );
        assert_eq!(
            Verdict::from_search(Score::MateIn(-2), Color::Black),
            Verdict::Mate(true)
        );
        assert_eq!(
            Verdict::from_search(Score::Centipawns(Centipawns::new(40)), Color::Black),
            Verdict::Centipawns(Centipawns::new(-40))
        );
    }

    #[test]
    fn generated_games_write_parseable_lines_for_bullet() {
        crate::eval::EvalOptions::built_in().load().unwrap();
        let config = DatagenConfig {
            output: PathBuf::new(),
            positions: 0,
            threads: 1,
            nodes: NodeLimit {
                soft: 300,
                hard: 3000,
            },
            openings: OpeningRoots::StartPosition,
            random_plies: 8..=9,
            keep_probability: KeepProbability::ALL,
            seed: 1,
            hash_mb: 1,
        };
        let tt = SharedTransTable::new(config.hash_mb);
        let mut threads = SearchThreads::new(1);
        let mut rng = StdRng::seed_from_u64(config.seed);
        let game = (0..20)
            .find_map(|_| play_training_game(&mut rng, &tt, &mut threads, &config))
            .unwrap();

        let mut text = Vec::new();
        write_game(&mut text, &game).unwrap();
        let text = String::from_utf8(text).unwrap();

        assert_ne!(game.positions, []);
        for line in text.lines() {
            let fields: Vec<&str> = line.split(" | ").collect();
            assert_eq!(fields.len(), 3, "{line}");
            Board::from_fen(fields[0]).unwrap();
            let score: i16 = fields[1].parse().unwrap();
            assert!(i32::from(score).abs() <= MAX_KEPT_SCORE.get());
            assert!(["1.0", "0.5", "0.0"].contains(&fields[2]));
        }
    }

    #[test]
    fn a_book_rejects_a_line_that_is_not_a_fen() {
        let fens = "8/8/8/8/8/8/8/K6k w - - 0 1\nnot a fen\n";

        let error = OpeningRoots::read_book(fens.as_bytes()).err();

        assert!(error.is_some_and(|e| e.starts_with("line 2:")));
    }

    #[test]
    fn an_empty_book_is_rejected() {
        assert!(OpeningRoots::read_book(&b""[..]).is_err());
    }

    #[test]
    fn games_from_a_book_start_at_one_of_its_positions() {
        let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";
        let openings = OpeningRoots::read_book(fen.as_bytes()).unwrap();
        let mut rng = StdRng::seed_from_u64(1);

        let root = openings.pick(&mut rng).unwrap();
        let board = random_opening(&mut rng, root, 0).unwrap();

        assert_eq!(board.to_fen(), fen);
    }

    #[test]
    fn keep_probability_must_be_above_zero_and_at_most_one() {
        assert_eq!(KeepProbability::new(0.0), None);
        assert_eq!(KeepProbability::new(1.5), None);
        assert_eq!(KeepProbability::new(f64::NAN), None);
        assert_eq!(KeepProbability::new(1.0), Some(KeepProbability::ALL));
        assert!(KeepProbability::new(0.25).is_some());
    }

    #[test]
    fn written_lines_parse_back_to_the_same_position_score_and_result() {
        let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
        let game = GameRecord {
            positions: vec![(fen.to_string(), Centipawns::new(-37))],
            result: GameResult::BlackWin,
        };
        let mut text = Vec::new();
        write_game(&mut text, &game).unwrap();

        let parsed = parse_training_line(String::from_utf8(text).unwrap().trim_end()).unwrap();

        assert_eq!(parsed.board.to_fen(), fen);
        assert_eq!(parsed.score, Centipawns::new(-37));
        assert_eq!(parsed.result, GameResult::BlackWin);
    }

    #[test]
    fn a_line_without_three_fields_is_rejected() {
        let error = parse_training_line("8/8/8/8/8/8/8/K6k w - - 0 1 | 12").err();

        assert!(matches!(error, Some(TrainingLineError::FieldCount(2))));
    }

    #[test]
    fn a_fractional_score_is_rejected() {
        let error = parse_training_line("8/8/8/8/8/8/8/K6k w - - 0 1 | 12.5 | 0.5").err();

        assert!(matches!(error, Some(TrainingLineError::Score(text)) if text == "12.5"));
    }

    #[test]
    fn an_unknown_result_is_rejected() {
        let error = parse_training_line("8/8/8/8/8/8/8/K6k w - - 0 1 | 12 | 1").err();

        assert!(matches!(error, Some(TrainingLineError::Result(text)) if text == "1"));
    }

    #[test]
    fn a_bad_fen_is_rejected() {
        let error = parse_training_line("8/8/8 w - - 0 1 | 12 | 0.5").err();

        assert!(matches!(error, Some(TrainingLineError::Fen(_))));
    }
}
