//! Self-play start positions taken from human games in a Lichess PGN export.
//!
//! Each well-played game gives one position a few moves in. Only the moves are read, never
//! annotations such as the engine evaluations Lichess stores in comments.

use crate::board::Board;
use crate::notation::parse_san_line;
use rand::Rng;
use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use std::ops::RangeInclusive;

/// Which games are worth taking a position from, and how far into them.
pub struct GameFilter {
    /// Both players must be rated at least this.
    pub min_elo: u32,
    /// Games with a shorter starting clock (bullet) are skipped.
    pub min_base_seconds: u32,
    /// The position is taken after a ply count drawn uniformly from this range.
    pub plies: RangeInclusive<usize>,
}

/// One game's tag pairs and the movetext after them.
#[derive(Debug, Default, PartialEq, Eq)]
struct PgnGame {
    tags: Vec<(String, String)>,
    movetext: String,
}

impl PgnGame {
    fn tag(&self, name: &str) -> Option<&str> {
        self.tags
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

/// Collects distinct positions, skipping any already seen or in the excluded set.
pub struct OpeningCollector {
    filter: GameFilter,
    seen: HashSet<String>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ExtractionSummary {
    pub games_read: u64,
    pub positions_written: u64,
}

impl OpeningCollector {
    /// `excluded` holds FENs or EPD lines; positions matching one are never written.
    #[must_use]
    pub fn new(filter: GameFilter, excluded: impl IntoIterator<Item = String>) -> Self {
        let seen = excluded.into_iter().map(|fen| position_key(&fen)).collect();
        Self { filter, seen }
    }

    /// Reads games from `pgn` and writes one new FEN per line to `out` for each usable
    /// game, stopping after `count` positions or at the end of the input.
    pub fn extract(
        &mut self,
        pgn: impl BufRead,
        count: u64,
        rng: &mut impl Rng,
        out: &mut impl Write,
    ) -> io::Result<ExtractionSummary> {
        let mut summary = ExtractionSummary::default();
        for game in pgn_games(pgn) {
            if summary.positions_written >= count {
                break;
            }
            summary.games_read += 1;
            let Some(fen) = self.new_position(&game?, rng) else {
                continue;
            };
            writeln!(out, "{fen}")?;
            summary.positions_written += 1;
        }
        Ok(summary)
    }

    /// The position from `game` as a FEN, if the game passes the filter and the
    /// position is new.
    fn new_position(&mut self, game: &PgnGame, rng: &mut impl Rng) -> Option<String> {
        if !self.is_wanted(game) {
            return None;
        }
        let plies = rng.gen_range(self.filter.plies.clone());
        let fen = position_after(&game.movetext, plies)?;
        self.seen.insert(position_key(&fen)).then_some(fen)
    }

    fn is_wanted(&self, game: &PgnGame) -> bool {
        let rated_enough = |tag| {
            game.tag(tag)
                .and_then(|elo| elo.parse::<u32>().ok())
                .is_some_and(|elo| elo >= self.filter.min_elo)
        };
        let base_seconds = game
            .tag("TimeControl")
            .and_then(|control| control.split('+').next())
            .and_then(|base| base.parse::<u32>().ok());
        rated_enough("WhiteElo")
            && rated_enough("BlackElo")
            && base_seconds.is_some_and(|base| base >= self.filter.min_base_seconds)
    }
}

/// The FEN after the first `plies` moves of `movetext`, or `None` if the game is shorter,
/// a move does not parse, or the game is already over there.
fn position_after(movetext: &str, plies: usize) -> Option<String> {
    let sans: Vec<&str> = san_moves(movetext).take(plies).collect();
    if sans.len() < plies {
        return None;
    }
    let mut board = Board::start().without_eval_state();
    for m in parse_san_line(&board, &sans).ok()? {
        board.make_move(m);
    }
    crate::game_runner::position_outcome(&board)
        .is_none()
        .then(|| board.to_fen())
}

/// The SAN moves of PGN movetext, without move numbers, comments, NAGs or the result.
fn san_moves(movetext: &str) -> impl Iterator<Item = &str> {
    let mut in_comment = false;
    movetext.split_whitespace().filter(move |token| {
        if in_comment {
            in_comment = !token.ends_with('}');
            return false;
        }
        if token.starts_with('{') {
            in_comment = !token.ends_with('}');
            return false;
        }
        let is_move_number =
            token.starts_with(|c: char| c.is_ascii_digit()) && token.ends_with('.');
        let is_result = matches!(*token, "1-0" | "0-1" | "1/2-1/2" | "*");
        !(is_move_number || is_result || token.starts_with('$'))
    })
}

/// The placement, side to move, castling and en-passant fields that identify a position,
/// whatever the move counters say.
fn position_key(fen: &str) -> String {
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

/// Splits a PGN stream into games: tag-pair lines, then movetext up to the next tags.
fn pgn_games(pgn: impl BufRead) -> impl Iterator<Item = io::Result<PgnGame>> {
    let mut lines = pgn.lines();
    let mut game = PgnGame::default();
    std::iter::from_fn(move || {
        loop {
            let Some(line) = lines.next() else {
                let last = std::mem::take(&mut game);
                return (!last.movetext.is_empty()).then_some(Ok(last));
            };
            let line = match line {
                Ok(line) => line,
                Err(e) => return Some(Err(e)),
            };
            let line = line.trim();
            if let Some(tag) = parse_tag(line) {
                if !game.movetext.is_empty() {
                    let finished = std::mem::take(&mut game);
                    game.tags.push(tag);
                    return Some(Ok(finished));
                }
                game.tags.push(tag);
            } else if !line.is_empty() {
                game.movetext.push_str(line);
                game.movetext.push(' ');
            }
        }
    })
}

/// `[Name "Value"]` as its name and value.
fn parse_tag(line: &str) -> Option<(String, String)> {
    let inner = line.strip_prefix('[')?.strip_suffix(']')?;
    let (name, quoted) = inner.split_once(' ')?;
    let value = quoted.strip_prefix('"')?.strip_suffix('"')?;
    Some((name.to_string(), value.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    const GAME: &str = r#"[Event "Rated Blitz game"]
[WhiteElo "2100"]
[BlackElo "1950"]
[TimeControl "180+2"]

1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 Nc6 3. Bb5 a6 1-0
"#;

    fn filter(plies: RangeInclusive<usize>) -> GameFilter {
        GameFilter {
            min_elo: 1800,
            min_base_seconds: 180,
            plies,
        }
    }

    fn extract(pgn: &str, filter: GameFilter, excluded: Vec<String>) -> Vec<String> {
        let mut out = Vec::new();
        let mut rng = StdRng::seed_from_u64(1);
        OpeningCollector::new(filter, excluded)
            .extract(pgn.as_bytes(), u64::MAX, &mut rng, &mut out)
            .unwrap();
        String::from_utf8(out)
            .unwrap()
            .lines()
            .map(String::from)
            .collect()
    }

    fn with(tag: &str, value: &str) -> String {
        let line = GAME.lines().find(|line| line.contains(tag)).unwrap();
        GAME.replace(line, &format!("[{tag} \"{value}\"]"))
    }

    #[test]
    fn san_moves_skip_numbers_comments_and_the_result() {
        let movetext = "1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e5 $1 2. Nf3 {x} 1/2-1/2";

        let moves: Vec<&str> = san_moves(movetext).collect();

        assert_eq!(moves, ["e4", "e5", "Nf3"]);
    }

    #[test]
    fn the_position_is_taken_after_the_drawn_number_of_plies() {
        let fens = extract(GAME, filter(4..=4), Vec::new());

        assert_eq!(
            fens,
            ["r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"]
        );
    }

    #[test]
    fn every_game_in_a_stream_is_read() {
        let pgn = format!("{GAME}\n{}", GAME.replace("Bb5 a6", "Bc4 Bc5"));

        let fens = extract(&pgn, filter(6..=6), Vec::new());

        assert_eq!(fens.len(), 2);
    }

    #[test]
    fn a_repeated_position_is_written_once() {
        let pgn = format!("{GAME}\n{GAME}");

        assert_eq!(extract(&pgn, filter(4..=4), Vec::new()).len(), 1);
    }

    #[test]
    fn an_excluded_position_is_never_written_whatever_its_move_counters() {
        let excluded = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -".to_string();

        assert_eq!(
            extract(GAME, filter(4..=4), vec![excluded]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn games_with_a_weak_player_a_short_clock_or_too_few_moves_are_skipped() {
        let weak = with("BlackElo", "1700");
        let unrated = with("WhiteElo", "?");
        let bullet = with("TimeControl", "60+0");
        let correspondence = with("TimeControl", "-");

        for pgn in [&weak, &unrated, &bullet, &correspondence] {
            assert_eq!(
                extract(pgn, filter(4..=4), Vec::new()),
                Vec::<String>::new(),
                "{pgn}"
            );
        }
        assert_eq!(
            extract(GAME, filter(7..=7), Vec::new()),
            Vec::<String>::new()
        );
    }

    #[test]
    fn extraction_stops_after_the_requested_count() {
        let pgn = format!("{GAME}\n{}", GAME.replace("Bb5 a6", "Bc4 Bc5"));
        let mut out = Vec::new();
        let mut rng = StdRng::seed_from_u64(1);

        let summary = OpeningCollector::new(filter(6..=6), Vec::new())
            .extract(pgn.as_bytes(), 1, &mut rng, &mut out)
            .unwrap();

        assert_eq!(
            summary,
            ExtractionSummary {
                games_read: 1,
                positions_written: 1
            }
        );
    }
}
