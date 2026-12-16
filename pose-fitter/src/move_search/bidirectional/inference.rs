//! Video-only search. Score suffixes at equal depths, then verify that
//! observed stickers support the opening before exposing an inferred setup.
use super::super::{cube::inverse_move, orientations};
use super::{
    frontier, prepared, Bidirectional, Entry, Prepared, RowBatch, SavedStep, Side, Tables, COLORS,
};
use prepared::{ColorCost, Geometry};
use std::{collections::HashMap, sync::Arc};

const BEAM_WIDTH: usize = 16;
const MIN_STICKERS: usize = 12;

pub(super) struct Inference {
    layer: Vec<Entry>,
    frame: Option<usize>,
    opening_floor: Option<usize>,
    pub(super) solution: Option<(usize, String)>,
}

impl Inference {
    pub(super) fn new(frames: &[Prepared]) -> Self {
        let opening_floor = frames
            .iter()
            .filter(|p| !p.held && !p.geometry_flagged && p.geometries.iter().any(flat))
            .nth(1)
            .map(|p| {
                p.frame
                    .max(stationary_boundary(frames.iter()).unwrap_or(p.frame))
            });
        Self {
            layer: vec![],
            frame: None,
            opening_floor,
            solution: None,
        }
    }

    pub(super) fn held(&self, frame: &Prepared) -> bool {
        self.opening_floor.is_some_and(|floor| frame.frame <= floor)
    }

    // Without a target opening, an ambiguous suffix could otherwise consume
    // the entire budget. Keep the best distinct states at each depth.
    pub(super) fn next(
        &mut self,
        side: &mut Side,
        frames: &[Prepared],
        rows: &mut HashMap<(usize, Option<usize>), Arc<Vec<Arc<RowBatch>>>>,
    ) -> Option<Entry> {
        if self.layer.is_empty() {
            if let Some(i) = self.frame.take() {
                rows.clear();
                frames[i].orientation_cache.borrow_mut().clear();
                frames[i].mechanical_cache.borrow_mut().clear();
            }
            for _ in 0..BEAM_WIDTH {
                side.clean();
                let Some(entry) = side.pending.pop() else {
                    break;
                };
                self.layer.push(entry);
            }
            side.pending.clear();
            side.seen.clear();
            self.frame = self
                .layer
                .first()
                .and_then(|entry| side.nodes[entry.id].context.depth.checked_sub(1));
            self.layer.reverse();
        }
        self.layer.pop()
    }
}

pub(super) fn flat(g: &Geometry) -> bool {
    g.index < 6 && g.shape.axis.is_none() && g.observations.len() >= MIN_STICKERS
}

pub(super) fn has_layer_turn(moves: &[String]) -> bool {
    moves.iter().any(|name| !name.starts_with(['x', 'y', 'z']))
}

fn close(a: &Geometry, b: &Geometry) -> bool {
    orientations::similarity(a.rotation, b.rotation) >= 1. + 2. * 8_f64.to_radians().cos()
}

// A nearly aligned layer may fit a few degrees off zero. Choose the nearest
// flat view by camera angle alone, then check both color assignments.
pub(super) fn agrees(
    t: &Tables,
    frame: &Prepared,
    g: &Geometry,
    state: &[u8],
    colors: &[usize],
) -> Option<bool> {
    if g.observations.len() < MIN_STICKERS {
        return None;
    }
    let witness = if g.shape.axis.is_none() {
        g
    } else {
        frame
            .geometries
            .iter()
            .filter(|v| {
                v.shape.axis.is_none() && v.observations.len() >= MIN_STICKERS && close(g, v)
            })
            .max_by(|a, b| {
                orientations::similarity(g.rotation, a.rotation)
                    .total_cmp(&orientations::similarity(g.rotation, b.rotation))
            })?
    };
    let matches = |view| frontier::anchor_color(t, view, state, colors) <= 0.15;
    Some(matches(g) && (witness.index == g.index || matches(witness)))
}

// Ignore only the stationary part of a boundary. Frames must agree on
// overlapping stickers as well as camera pose.
pub(super) fn stationary_boundary<'a>(
    mut frames: impl Iterator<Item = &'a Prepared>,
) -> Option<usize> {
    let first = frames.find(|p| !p.held && !p.geometry_flagged && p.geometries.iter().any(flat))?;
    let mut end = first.frame;
    for p in frames {
        let same = !p.held
            && !p.geometry_flagged
            && first.geometries.iter().filter(|g| flat(g)).any(|a| {
                p.geometries.iter().filter(|g| flat(g)).any(|b| {
                    if !close(a, b) {
                        return false;
                    }
                    let mut matches = 0;
                    for (face, costs) in &a.observations {
                        if let Ok(i) = b.observations.binary_search_by_key(face, |row| row.0) {
                            if !costs
                                .change
                                .iter()
                                .zip(&b.observations[i].1.change)
                                .any(|(&x, &y)| x == ColorCost::Supported && x == y)
                            {
                                return false;
                            }
                            matches += 1;
                        }
                    }
                    matches >= MIN_STICKERS
                })
            });
        if !same {
            break;
        }
        end = p.frame;
    }
    Some(end)
}

impl Bidirectional {
    pub(super) fn infer_opening(
        &self,
        t: &Tables,
        frames: &[Prepared],
        id: usize,
        fps: f64,
    ) -> Option<String> {
        let nodes = &self.sides[1].nodes;
        let mut node = &nodes[id];
        let mut moves = Vec::new();
        let mut turned = false;
        let mut opening = 0;
        let mut matches = 0;
        let mut conflicts = 0;
        let mut last_support = None;
        let max_gap = (0.5 * fps).ceil() as usize;
        while let Some(parent) = node.parent.map(|i| &nodes[i]) {
            let step = node.step.as_ref()?;
            let frame = &frames[node.context.depth];
            turned |= has_layer_turn(step.moves());
            if turned && opening < 2 {
                return None;
            }
            moves.extend(step.moves());
            if !frame.held && !frame.geometry_flagged {
                if let Some(g) = step.geometry().and_then(|index| frame.geometry(index)) {
                    match agrees(t, frame, g, &parent.context.state, &self.color_ids) {
                        Some(true) => {
                            if last_support.is_some_and(|last| frame.frame - last > max_gap) {
                                return None;
                            }
                            last_support = Some(frame.frame);
                            matches += 1;
                            opening += usize::from(!turned);
                        }
                        Some(false) => conflicts += 1,
                        None => {}
                    }
                }
            }
            node = parent;
        }
        if !turned || matches < 2 * conflicts || last_support != Some(self.anchor_frame(frames)) {
            return None;
        }
        let colors: Vec<String> = self.color_ids.iter().map(|&id| COLORS[id].into()).collect();
        if t.solved(&nodes[id].context.state, &colors) {
            return None;
        }
        // The endpoint may be any of the 24 solved orientations. Inverting
        // the moves alone would give the wrong centers for rotated finishes.
        let mut setup = t.solved_orientation(&node.context.state)?;
        setup.extend(moves.into_iter().rev().map(|name| inverse_move(name)));
        Some(setup.join(" "))
    }

    pub(crate) fn inferred_snapshot(&self, frames: &[Prepared]) -> serde_json::Value {
        let mut result = self.backward_snapshot(frames);
        result["search_direction"] = "reverse".into();
        let side = &self.sides[1];
        result["stats"]["furthest_frames"] =
            (self.length - side.nodes[side.best].context.depth).into();
        if let Some((id, scramble)) = &self.inference.as_ref().unwrap().solution {
            let path = side.path(*id, true);
            result["solved_frame_index"] = path
                .iter()
                .rev()
                .find(|s| !s.moves().is_empty())
                .map(SavedStep::frame_index)
                .into();
            result["steps"] = serde_json::to_value(path).unwrap();
            result["inferred_scramble"] = scramble.clone().into();
        } else if self.backward_status == "exhausted" {
            result["inference_failure"] = "no_supported_opening".into();
        }
        result
    }
}
