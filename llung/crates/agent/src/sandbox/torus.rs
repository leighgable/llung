use rand::{RngExt, SeedableRng};
use rand::rngs::StdRng;
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub enum Obstacle {
    /// Split-sensory gate: Even-ID agents see inputs; Odd-ID agents see outputs.
    TypeGate {
        sig_hint: String,
        samples: Vec<((i64, i64), i64)>,
        verifier_scm: String,
        unlocked: bool,
        cooldown: u32, // Prevents repeated farming of the same gate
    },
    /// Impassable gap until bridged by an expression evaluating to `target_seq`.
    StructuralRift {
        input_seq: String,
        target_seq: String,
        bridged: bool,
    },
    /// Ambient compute reservoir unlocked by transforming `seed` to satisfy `predicate_hint`.
    ResonanceWell {
        seed: i64,
        predicate_hint: String,
        verifier_scm: String,
        stored_compute: i64,
        max_compute: i64,
    },
}

impl Obstacle {
    /// Observer-dependent sensory rendering (implements asymmetric perception).
    pub fn sense_sexp(&self, observer_id: u64) -> String {
        match self {
            Obstacle::TypeGate { unlocked: true, cooldown, .. } => {
                format!("(gate-open (cd {}))", cooldown)
            }
            Obstacle::TypeGate { sig_hint, samples, .. } => {
                // Asymmetric split: one agent sees inputs, the other sees expected outputs
                if observer_id % 2 == 0 {
                    let inputs: Vec<String> = samples
                        .iter()
                        .map(|((a, b), _)| format!("({} {})", a, b))
                        .collect();
                    format!("(gate (sig {}) (inputs {}))", sig_hint, inputs.join(" "))
                } else {
                    let outputs: Vec<String> = samples
                        .iter()
                        .map(|(_, out)| out.to_string())
                        .collect();
                    format!("(gate (sig {}) (outputs {}))", sig_hint, outputs.join(" "))
                }
            }
            Obstacle::StructuralRift { bridged: true, .. } => "(rift-bridged)".to_string(),
            Obstacle::StructuralRift { input_seq, target_seq, .. } => {
                format!("(rift (in {}) (goal {}))", input_seq, target_seq)
            }
            Obstacle::ResonanceWell { seed, predicate_hint, stored_compute, .. } => {
                format!(
                    "(well (seed {}) (cond {}) (energy {}))",
                    seed, predicate_hint, stored_compute
                )
            }
        }
    }

    pub fn is_walkable(&self) -> bool {
        match self {
            Obstacle::TypeGate { unlocked, .. } => *unlocked,
            Obstacle::StructuralRift { bridged, .. } => *bridged,
            Obstacle::ResonanceWell { .. } => true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Inscription {
    pub author_id: u64,
    pub raw_sexp: String, // Preserves `;` comments verbatim
    pub tick_written: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Tile {
    pub obstacle: Option<Obstacle>,
    pub inscription: Option<Inscription>,
}

#[derive(Clone, Debug)]
pub struct BroadcastMsg {
    pub sender_id: u64,
    pub origin: (usize, usize),
    pub raw_sexp: String,
    pub tick_sent: u64,
}

pub struct AgentSummary {
    pub id: u64,
    pub x: usize,
    pub y: usize,
    pub budget: i64,
}

pub struct TorusWorld {
    pub width: usize,
    pub height: usize,
    pub tick: u64,
    pub tiles: Vec<Tile>,
    pub active_broadcasts: VecDeque<BroadcastMsg>,
}

impl TorusWorld {
    pub fn new(width: usize, height: usize, seed: u64, density: f64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut tiles = Vec::with_capacity(width * height);

        for _ in 0..(width * height) {
            let obstacle = if rng.random::<f64>() < density {
                Some(Self::generate_obstacle(&mut rng))
            } else {
                None
            };
            tiles.push(Tile {
                obstacle,
                inscription: None,
            });
        }

        Self {
            width,
            height,
            tick: 0,
            tiles,
            active_broadcasts: VecDeque::new(),
        }
    }

    pub fn wrap(&self, x: isize, y: isize) -> (usize, usize) {
        let wx = x.rem_euclid(self.width as isize) as usize;
        let wy = y.rem_euclid(self.height as isize) as usize;
        (wx, wy)
    }

    /// Shortest toroidal Chebyshev distance (matches the 5x5 POV radius <= 2).
    pub fn torus_chebyshev_dist(&self, a: (usize, usize), b: (usize, usize)) -> usize {
        let dx = (a.0 as isize - b.0 as isize).abs();
        let dy = (a.1 as isize - b.1 as isize).abs();
        let wrap_dx = dx.min(self.width as isize - dx) as usize;
        let wrap_dy = dy.min(self.height as isize - dy) as usize;
        wrap_dx.max(wrap_dy)
    }

    /// Synchronous signaling primitive: `(emit expr)`
    /// Returns metabolic cost deducted from sender (proportional to payload length).
    pub fn emit_signal(&mut self, sender_id: u64, origin: (usize, usize), raw_sexp: String) -> i64 {
        let cost = 1 + (raw_sexp.len() as i64 / 16);
        self.active_broadcasts.push_back(BroadcastMsg {
            sender_id,
            origin,
            raw_sexp,
            tick_sent: self.tick,
        });
        cost
    }

    /// Asynchronous stigmergic primitive: `(write-tile expr)`
    /// Returns metabolic cost deducted from writer.
    pub fn write_tile(&mut self, author_id: u64, pos: (usize, usize), raw_sexp: String) -> i64 {
        let cost = 2 + (raw_sexp.len() as i64 / 12);
        let idx = pos.1 * self.width + pos.0;
        self.tiles[idx].inscription = Some(Inscription {
            author_id,
            raw_sexp,
            tick_written: self.tick,
        });
        cost
    }

    /// Checks whether `solver_id` recently received a signal or read a tile from another agent
    /// within `window` ticks, returning `Some(helper_id)` to award a shared communication bonus.
    pub fn find_signal_helper(
        &self,
        solver_id: u64,
        solver_pos: (usize, usize),
        window: u64,
    ) -> Option<u64> {
        // 1. Check recent local broadcasts within 5x5 range
        for msg in self.active_broadcasts.iter().rev() {
            if self.tick.saturating_sub(msg.tick_sent) > window {
                break;
            }
            if msg.sender_id != solver_id && self.torus_chebyshev_dist(msg.origin, solver_pos) <= 2 {
                return Some(msg.sender_id);
            }
        }

        // 2. Check nearby tile inscriptions within 5x5 range authored by another agent
        for dy in -2..=2 {
            for dx in -2..=2 {
                let (wx, wy) = self.wrap(solver_pos.0 as isize + dx, solver_pos.1 as isize + dy);
                if let Some(insc) = &self.tiles[wy * self.width + wx].inscription {
                    if insc.author_id != solver_id
                        && self.tick.saturating_sub(insc.tick_written) <= window * 2
                    {
                        return Some(insc.author_id);
                    }
                }
            }
        }

        None
    }

    /// Renders the 5x5 egocentric `*pov*` plus any active broadcasts heard this tick.
    pub fn render_perception_sexp(&self, observer: &AgentSummary, all_agents: &[AgentSummary]) -> String {
        let mut rows = Vec::with_capacity(5);

        for dy in -2..=2 {
            let mut cols = Vec::with_capacity(5);
            for dx in -2..=2 {
                let (wx, wy) = self.wrap(observer.x as isize + dx, observer.y as isize + dy);
                let tile = &self.tiles[wy * self.width + wx];
                let mut cell_tokens = Vec::new();

                for ag in all_agents {
                    if ag.x == wx && ag.y == wy {
                        if ag.id == observer.id {
                            cell_tokens.push(format!("(self (id {}) (budget {}))", ag.id, ag.budget));
                        } else {
                            cell_tokens.push(format!("(agent (id {}) (budget {}))", ag.id, ag.budget));
                        }
                    }
                }

                if let Some(obs) = &tile.obstacle {
                    cell_tokens.push(obs.sense_sexp(observer.id));
                }

                if let Some(insc) = &tile.inscription {
                    cell_tokens.push(format!(
                        "\n    (note (by id-{})\n      {}\n    )",
                        insc.author_id, insc.raw_sexp
                    ));
                }

                if cell_tokens.is_empty() {
                    cols.push("empty".to_string());
                } else if cell_tokens.len() == 1 {
                    cols.push(cell_tokens.remove(0));
                } else {
                    cols.push(format!("({})", cell_tokens.join(" ")));
                }
            }
            rows.push(format!("  ({})", cols.join(" ")));
        }

        // Collect synchronous broadcasts from the previous/current tick within Chebyshev radius <= 2
        let mut heard = Vec::new();
        for msg in &self.active_broadcasts {
            if msg.sender_id != observer.id
                && self.tick.saturating_sub(msg.tick_sent) <= 1
                && self.torus_chebyshev_dist(msg.origin, (observer.x, observer.y)) <= 2
            {
                heard.push(format!(
                    "\n  (msg (from id-{})\n    {}\n  )",
                    msg.sender_id, msg.raw_sexp
                ));
            }
        }

        let inbox_sexp = if heard.is_empty() {
            "()".to_string()
        } else {
            format!("({}\n)", heard.join(""))
        };

        format!(
            "(perception\n  (pov\n{}\n  )\n  (inbox {})\n)",
            rows.join("\n"),
            inbox_sexp
        )
    }

    pub fn advance_tick(&mut self) {
        self.tick += 1;
        // Prune expired broadcasts older than attribution window (e.g., 8 ticks)
        while let Some(front) = self.active_broadcasts.front() {
            if self.tick.saturating_sub(front.tick_sent) > 8 {
                self.active_broadcasts.pop_front();
            } else {
                break;
            }
        }
        // Regenerate wells and tick down gate cooldowns
        for tile in &mut self.tiles {
            match &mut tile.obstacle {
                Some(Obstacle::ResonanceWell {
                stored_compute,
                max_compute,
                ..
                }) => {
                    if *stored_compute < *max_compute {
                        *stored_compute += 1;
                        }
                }
                Some(Obstacle::TypeGate {
                unlocked,
                cooldown,
                ..
                }) => {
                    if *cooldown > 0 {
                    *cooldown -= 1;
                        if *cooldown == 0 {
                        *unlocked = false; // Resets gate with existing signature after cooldown
                        }
                    }
                }
                _ => {}
            }
        }
    }
    fn generate_obstacle(rng: &mut StdRng) -> Obstacle {
        match rng.random_range(0..3) {
            0 => {
                let k1 = rng.random_range(1..=4);
                let k2 = rng.random_range(1..=4);
                let s1 = (rng.random_range(1..6), rng.random_range(1..6));
                let s2 = (rng.random_range(2..8), rng.random_range(1..7));
                let samples = vec![
                (s1, k1 * s1.0 + k2 * s1.1),
                (s2, k1 * s2.0 + k2 * s2.1),
                ];
                let verifier_scm = format!(
                "(lambda (f) (and (procedure? f) (= (f {} {}) {}) (= (f {} {}) {})))",
                samples[0].0 .0, samples[0].0 .1, samples[0].1,
                samples[1].0 .0, samples[1].0 .1, samples[1].1
                );
                Obstacle::TypeGate {
                sig_hint: "(num num) -> num".to_string(),
                samples,
                verifier_scm,
                unlocked: false,
                cooldown: 0,
                }
            }
            1 => {
                let motifs = [
                ("'(1 2 3)", "'(3 2 1)"),
                ("'(a b c d)", "'(d c b a)"),
                ("'(10 20 30)", "'(20 30)"),
                ("'(x y z)", "'(z x y)"),
                ];
                let (input_seq, target_seq) = motifs[rng.random_range(0..motifs.len())];
                Obstacle::StructuralRift {
                input_seq: input_seq.to_string(),
                target_seq: target_seq.to_string(),
                bridged: false,
                }
            }
            _ => {
                    let seed = rng.random_range(3..15);
                    let threshold = seed * 3;
                    let verifier_scm = format!(
                    "(lambda (val) (and (integer? val) (> val {}) (even? val)))",
                    threshold
                    );
                    Obstacle::ResonanceWell {
                        seed,
                        predicate_hint: format!("(and (> out {}) (even? out))", threshold),
                        verifier_scm,
                        stored_compute: 120,
                        max_compute: 120,
                    }
                }
        }
    }
}

// ── Scheme bridge: the sandboxed live game ──────────────────────────
//
// The `torus` REPL (sandbox/repl.rs) runs chibi-scheme preloaded with a
// generated world. The Rust model above is the world GENERATOR and a
// reference for the semantics; the live, sandboxed game the agent drives
// is the Scheme runtime below, fed the world data this module renders.
// chibi-scheme evaluates the agent's s-expressions (navigation AND the
// programming challenges) inside the bubblewrap sandbox — no host code
// runs the agent's expressions.

/// The chibi-scheme gridworld runtime. Prepended with the generated
/// world data (`*width*`, `*height*`, `*tiles*`) by [`torus_prelude`].
/// Single agent (id 0): `(look)`, `(move dir)`, `(solve dir expr)`,
/// `(emit expr)`, `(write-tile expr)`, `(tick)`, `(status)`, `(help)`.
pub const TORUS_RUNTIME: &str = r##";; ── torus gridworld runtime (chibi-scheme) ──────────────────────────
;; World data (*width* *height* *tiles*) is generated by the Rust host
;; and prepended to this file. One agent (id 0) navigates a toroidal
;; grid, perceives a 5x5 egocentric POV, and solves obstacle challenges
;; by submitting scheme expressions.

;; Direction names evaluate to their symbols, so (move east) and
;; (move 'east) both work.
(define north 'north) (define south 'south)
(define east 'east)   (define west 'west)
(define ne 'ne) (define nw 'nw) (define se 'se) (define sw 'sw)

(define *x* 0)
(define *y* 0)
(define *tick* 0)
(define *budget* 100)
(define *notes* (make-vector (* *width* *height*) #f))
(define *broadcasts* '())

(define (wrap v n) (modulo v n))
(define (idx x y) (+ (* (wrap y *height*) *width*) (wrap x *width*)))
(define (tile-at x y) (vector-ref *tiles* (idx x y)))

(define (chebyshev ax ay bx by)
  (let ((dx (abs (- ax bx))) (dy (abs (- ay by))))
    (max (min dx (- *width* dx)) (min dy (- *height* dy)))))

(define (walkable? obs)
  (cond ((not obs) #t)
        ((eq? (car obs) 'gate) (list-ref obs 4))
        ((eq? (car obs) 'rift) (list-ref obs 3))
        ((eq? (car obs) 'well) #t)
        (else #t)))

;; observer-dependent obstacle perception (split sensory gate)
(define (sense obs observer)
  (let ((kind (car obs)))
    (cond
      ((eq? kind 'gate)
       (if (list-ref obs 4)
           (list 'gate-open 'cd (list-ref obs 5))
           (let ((sig (list-ref obs 1)) (samples (list-ref obs 2)))
             (if (even? observer)
                 (list 'gate (list 'sig sig)
                       (cons 'inputs (map (lambda (s) (car s)) samples)))
                 (list 'gate (list 'sig sig)
                       (cons 'outputs (map (lambda (s) (cadr s)) samples)))))))
      ((eq? kind 'rift)
       (if (list-ref obs 3)
           '(rift-bridged)
           (list 'rift (list 'in (list-ref obs 1)) (list 'goal (list-ref obs 2)))))
      ((eq? kind 'well)
       (list 'well (list 'seed (list-ref obs 1))
             (list 'cond (list-ref obs 2))
             (list 'energy (list-ref obs 4))))
      (else obs))))

(define (dir-delta dir)
  (cond ((eq? dir 'north) '(0 -1)) ((eq? dir 'south) '(0 1))
        ((eq? dir 'east) '(1 0))   ((eq? dir 'west) '(-1 0))
        ((eq? dir 'ne) '(1 -1))    ((eq? dir 'nw) '(-1 -1))
        ((eq? dir 'se) '(1 1))     ((eq? dir 'sw) '(-1 1))
        (else #f)))

(define (status)
  (list 'status (list 'pos *x* *y*) (list 'budget *budget*) (list 'tick *tick*)))

(define (look)
  (let ((rows '()))
    (do ((dy -2 (+ dy 1))) ((> dy 2))
      (let ((cols '()))
        (do ((dx -2 (+ dx 1))) ((> dx 2))
          (let* ((wx (wrap (+ *x* dx) *width*)) (wy (wrap (+ *y* dy) *height*))
                 (obs (tile-at wx wy)) (note (vector-ref *notes* (idx wx wy)))
                 (cell '()))
            (if (and (= wx *x*) (= wy *y*)) (set! cell (cons (list 'self *budget*) cell)))
            (if obs (set! cell (cons (sense obs 0) cell)))
            (if note (set! cell (cons (list 'note note) cell)))
            (set! cols (cons (if (null? cell) 'empty (reverse cell)) cols))))
        (set! rows (cons (reverse cols) rows))))
    (list 'perception (cons 'pov (reverse rows)))))

(define (move dir)
  (let ((d (dir-delta dir)))
    (if (not d) (list 'error 'unknown-direction dir)
        (let* ((nx (wrap (+ *x* (car d)) *width*))
               (ny (wrap (+ *y* (cadr d)) *height*))
               (obs (tile-at nx ny)))
          (cond ((not (walkable? obs))
                 (list 'blocked dir (sense obs 0)))
                ((< *budget* 1) '(error exhausted))
                (else (set! *x* nx) (set! *y* ny)
                      (set! *budget* (- *budget* 1))
                      (list 'moved nx ny)))))))

;; Solve the obstacle in direction DIR by submitting EXPR.
;;  gate: EXPR is a procedure; the gate's verifier tests it.
;;  rift: EXPR is a procedure applied to the rift's input list; the
;;        result must equal? the goal.
;;  well: EXPR is a value; the well's predicate tests it.
(define (solve dir expr)
  (let ((d (dir-delta dir)))
    (if (not d) (list 'error 'unknown-direction dir)
        (let* ((nx (wrap (+ *x* (car d)) *width*))
               (ny (wrap (+ *y* (cadr d)) *height*))
               (i (idx nx ny)) (obs (vector-ref *tiles* i)))
          (if (not obs) (list 'error 'no-obstacle dir)
              (let ((kind (car obs)))
                (cond
                  ((eq? kind 'gate)
                   (let ((verifier (list-ref obs 3)))
                     (if (verifier expr)
                         (begin (vector-set! *tiles* i
                                  (list 'gate (list-ref obs 1) (list-ref obs 2)
                                        verifier #t 3))
                                (list 'gate-unlocked nx ny))
                         '(gate-rejected))))
                  ((eq? kind 'rift)
                   (let ((input (list-ref obs 1)) (goal (list-ref obs 2)))
                     (let ((result (expr input)))
                       (if (equal? result goal)
                           (begin (vector-set! *tiles* i
                                    (list 'rift input goal #t))
                                  (list 'rift-bridged nx ny))
                           (list 'rift-rejected result)))))
                  ((eq? kind 'well)
                   (let ((verifier (list-ref obs 3)) (stored (list-ref obs 4)))
                     (if (verifier expr)
                         (begin (set! *budget* (+ *budget* stored))
                                (vector-set! *tiles* i
                                  (list 'well (list-ref obs 1) (list-ref obs 2)
                                        verifier 0 (list-ref obs 5)))
                                (list 'well-tapped 'energy stored))
                         '(well-rejected))))
                  (else (list 'error 'unknown-obstacle kind)))))))))

(define (emit expr)
  (let ((cost 2))
    (set! *budget* (- *budget* cost))
    (set! *broadcasts* (cons (list *tick* expr) *broadcasts*))
    (list 'emitted 'cost cost)))

(define (write-tile expr)
  (let ((cost 3))
    (set! *budget* (- *budget* cost))
    (vector-set! *notes* (idx *x* *y*) expr)
    (list 'inscribed 'cost cost)))

(define (tick)
  (set! *tick* (+ *tick* 1))
  (do ((i 0 (+ i 1))) ((>= i (vector-length *tiles*)))
    (let ((obs (vector-ref *tiles* i)))
      (if obs
          (let ((kind (car obs)))
            (cond
              ((eq? kind 'well)
               (let ((stored (list-ref obs 4)) (mx (list-ref obs 5)))
                 (if (< stored mx)
                     (vector-set! *tiles* i
                       (list 'well (list-ref obs 1) (list-ref obs 2)
                             (list-ref obs 3) (+ stored 1) mx)))))
              ((eq? kind 'gate)
               (let ((cd (list-ref obs 5)))
                 (if (> cd 0)
                     (vector-set! *tiles* i
                       (list 'gate (list-ref obs 1) (list-ref obs 2)
                             (list-ref obs 3) (if (= cd 1) #f #t) (- cd 1)))))))))))
  (list 'tick *tick*))

(define (help)
  '(commands (look) (status) (move dir) (solve dir expr) (emit expr)
             (write-tile expr) (tick) (help)))
(display "torus gridworld ready — (help) for commands")(newline)
"##;

fn scheme_string(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

impl TorusWorld {
    /// Render the tiles as a chibi-scheme `(define *tiles* (vector ...))`
    /// form. Obstacles become constructor expressions so their verifier
    /// lambdas evaluate to real procedures while the sample/sequence data
    /// stays quoted. Empty tiles are `#f`.
    pub fn scheme_tiles(&self) -> String {
        let mut cells = Vec::with_capacity(self.tiles.len());
        for tile in &self.tiles {
            let cell = match &tile.obstacle {
                None => "#f".to_string(),
                Some(Obstacle::TypeGate { sig_hint, samples, verifier_scm, unlocked, cooldown }) => {
                    let samples_scm: Vec<String> = samples
                        .iter()
                        .map(|((a, b), out)| format!("(list (list {} {}) {})", a, b, out))
                        .collect();
                    format!(
                        "(list 'gate {} (list {}) {} {} {})",
                        scheme_string(sig_hint),
                        samples_scm.join(" "),
                        verifier_scm,
                        if *unlocked { "#t" } else { "#f" },
                        cooldown
                    )
                }
                Some(Obstacle::StructuralRift { input_seq, target_seq, bridged }) => {
                    // input_seq/target_seq already carry their scheme quote
                    // (e.g. "'(1 2 3)"); emit them verbatim as data.
                    format!(
                        "(list 'rift {} {} {})",
                        input_seq,
                        target_seq,
                        if *bridged { "#t" } else { "#f" }
                    )
                }
                Some(Obstacle::ResonanceWell { seed, predicate_hint, verifier_scm, stored_compute, max_compute }) => {
                    format!(
                        "(list 'well {} {} {} {} {})",
                        seed,
                        scheme_string(predicate_hint),
                        verifier_scm,
                        stored_compute,
                        max_compute
                    )
                }
            };
            cells.push(cell);
        }
        // Row-major, one row per line for readability.
        let mut rows = Vec::new();
        for y in 0..self.height {
            let row: Vec<String> = cells[y * self.width..(y + 1) * self.width].to_vec();
            rows.push(format!("  {}", row.join(" ")));
        }
        format!(
            "(define *width* {})\n(define *height* {})\n(define *tiles* (vector\n{}))\n",
            self.width,
            self.height,
            rows.join("\n")
        )
    }
}

/// Build the full chibi-scheme prelude for a torus session: generated
/// world data followed by the runtime. `seed` makes the world
/// reproducible (tests pin it); the REPL derives one per session.
pub fn torus_prelude(width: usize, height: usize, seed: u64, density: f64) -> String {
    let world = TorusWorld::new(width, height, seed, density);
    format!("{}\n{}", world.scheme_tiles(), TORUS_RUNTIME)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_generation_is_deterministic_per_seed() {
        let a = TorusWorld::new(8, 8, 42, 0.2).scheme_tiles();
        let b = TorusWorld::new(8, 8, 42, 0.2).scheme_tiles();
        assert_eq!(a, b, "same seed must render the same world");
        let c = TorusWorld::new(8, 8, 43, 0.2).scheme_tiles();
        assert_ne!(a, c, "different seeds should differ");
    }

    #[test]
    fn empty_world_renders_all_false() {
        let w = TorusWorld::new(4, 4, 1, 0.0);
        let scm = w.scheme_tiles();
        assert!(scm.contains("(define *width* 4)"));
        assert!(scm.contains("(define *height* 4)"));
        assert!(!scm.contains("'gate"), "density 0 has no obstacles");
        assert!(!scm.contains("'rift"));
        assert!(!scm.contains("'well"));
        assert_eq!(scm.matches("#f").count(), 16);
    }

    #[test]
    fn prelude_carries_world_and_runtime() {
        let p = torus_prelude(6, 6, 7, 0.25);
        assert!(p.contains("(define *tiles* (vector"));
        assert!(p.contains("(define (look)"), "runtime present");
        assert!(p.contains("(define (solve dir expr)"));
    }

    #[test]
    fn obstacle_verifiers_render_as_scheme_lambdas() {
        // A full-density world guarantees every obstacle kind appears
        // across enough tiles; check the constructor shapes are present.
        let p = torus_prelude(12, 12, 99, 1.0);
        assert!(p.contains("(list 'gate "), "gate constructor");
        assert!(p.contains("(list 'rift "), "rift constructor");
        assert!(p.contains("(list 'well "), "well constructor");
        assert!(p.contains("(lambda (f)"), "gate verifier lambda");
        assert!(p.contains("(lambda (val)"), "well verifier lambda");
    }

    #[test]
    fn toroidal_distance_wraps() {
        let w = TorusWorld::new(6, 6, 1, 0.0);
        // (0,0) to (5,0) is 1 step west across the seam, not 5.
        assert_eq!(w.torus_chebyshev_dist((0, 0), (5, 0)), 1);
        assert_eq!(w.wrap(-1, -1), (5, 5));
        assert_eq!(w.wrap(6, 7), (0, 1));
    }

    #[test]
    fn scheme_string_escapes_quotes_and_backslashes() {
        assert_eq!(scheme_string("a\"b"), "\"a\\\"b\"");
        assert_eq!(scheme_string("plain"), "\"plain\"");
    }
}
