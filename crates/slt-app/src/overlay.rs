//! 2D landmark skeleton overlay for `egui::Painter`.

use eframe::egui::{Color32, Painter, Pos2, Rect, Stroke};
use slt_core::RawFrame;

/// Upper-body pose connections within indices `0..22` (MediaPipe Pose topology).
pub const POSE_EDGES: &[(usize, usize)] = &[
    (11, 12), // shoulders
    (11, 13), // left upper arm
    (13, 15), // left forearm
    (12, 14), // right upper arm
    (14, 16), // right forearm
    (15, 17),
    (15, 19),
    (15, 21),
    (16, 18),
    (16, 20),
    (16, 22),
];

/// Standard 21-point MediaPipe hand kinematic chains.
pub const HAND_EDGES: &[(usize, usize)] = &[
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4), // thumb
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8), // index
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12), // middle
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16), // ring
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20), // pinky
];

pub fn project_point(pt: [f32; 3], rect: Rect, mirror_x: bool) -> Option<Pos2> {
    if !pt[0].is_finite() || !pt[1].is_finite() {
        return None;
    }
    let nx = if mirror_x { 1.0 - pt[0] } else { pt[0] };
    let ny = pt[1];
    Some(Pos2::new(
        rect.min.x + nx * rect.width(),
        rect.min.y + ny * rect.height(),
    ))
}

fn draw_skeleton(
    painter: &Painter,
    rect: Rect,
    points: &[[f32; 3]],
    edges: &[(usize, usize)],
    line_color: Color32,
    dot_color: Color32,
    mirror_x: bool,
) {
    let stroke = Stroke::new(2.0_f32, line_color);
    for &(a, b) in edges {
        if let (Some(pa), Some(pb)) = (
            points
                .get(a)
                .and_then(|&p| project_point(p, rect, mirror_x)),
            points
                .get(b)
                .and_then(|&p| project_point(p, rect, mirror_x)),
        ) {
            painter.line_segment([pa, pb], stroke);
        }
    }
    for &p in points {
        if let Some(pos) = project_point(p, rect, mirror_x) {
            painter.circle_filled(pos, 3.0, dot_color);
        }
    }
}

pub fn draw_landmarks(painter: &Painter, rect: Rect, raw: &RawFrame, mirror_x: bool) {
    draw_skeleton(
        painter,
        rect,
        &raw.pose,
        POSE_EDGES,
        Color32::from_rgb(80, 200, 255),
        Color32::from_rgb(160, 230, 255),
        mirror_x,
    );
    draw_skeleton(
        painter,
        rect,
        &raw.left_hand,
        HAND_EDGES,
        Color32::from_rgb(80, 235, 140),
        Color32::from_rgb(180, 255, 200),
        mirror_x,
    );
    draw_skeleton(
        painter,
        rect,
        &raw.right_hand,
        HAND_EDGES,
        Color32::from_rgb(255, 175, 70),
        Color32::from_rgb(255, 220, 150),
        mirror_x,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_and_mirrors_finite_points_while_skipping_nan() {
        let rect = Rect::from_min_size(Pos2::new(10.0, 20.0), eframe::egui::vec2(200.0, 100.0));
        assert!(project_point([f32::NAN, 0.5, 0.0], rect, false).is_none());

        let p = project_point([0.25, 0.5, 0.0], rect, false).unwrap();
        assert!((p.x - 60.0).abs() < 1e-4);
        assert!((p.y - 70.0).abs() < 1e-4);

        let pm = project_point([0.25, 0.5, 0.0], rect, true).unwrap();
        assert!((pm.x - 160.0).abs() < 1e-4);
        assert!((pm.y - 70.0).abs() < 1e-4);
    }
}
