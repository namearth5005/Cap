use crate::{EyeLandmarks, FaceLandmarks, GazeError, GazeRedirector, Point, RgbFrame};

pub struct WarpRedirector {
    strength: f32,
}

impl WarpRedirector {
    pub fn new(strength: f32) -> Self {
        Self {
            strength: strength.clamp(0.0, 1.0),
        }
    }
}

impl GazeRedirector for WarpRedirector {
    fn redirect(&self, frame: &mut RgbFrame, faces: &[FaceLandmarks]) -> Result<(), GazeError> {
        for face in faces {
            redirect_eye(frame, &face.left_eye, self.strength);
            redirect_eye(frame, &face.right_eye, self.strength);
        }
        Ok(())
    }
}

const MIN_SHIFT_PX: f32 = 0.4;
const REGION_SCALE: f32 = 1.8;
const FEATHER_INNER: f32 = 0.8;
const FEATHER_OUTER: f32 = 1.3;

fn redirect_eye(frame: &mut RgbFrame, eye: &EyeLandmarks, strength: f32) {
    let iris = eye.iris_center;
    let radius = eye.iris_radius.max(1.0);

    let desired = Point::new(
        iris.x + (eye.eye_center.x - iris.x) * strength,
        iris.y + (eye.eye_center.y - iris.y) * strength,
    );
    let shift = Point::new(desired.x - iris.x, desired.y - iris.y);
    if (shift.x * shift.x + shift.y * shift.y).sqrt() < MIN_SHIFT_PX {
        return;
    }

    let region = (radius * REGION_SCALE).ceil();
    let min_x = ((desired.x - region).floor() as i64).max(0);
    let max_x = ((desired.x + region).ceil() as i64).min(frame.width as i64 - 1);
    let min_y = ((desired.y - region).floor() as i64).max(0);
    let max_y = ((desired.y + region).ceil() as i64).min(frame.height as i64 - 1);
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    let original = frame.data.clone();

    for dy in min_y..=max_y {
        for dx in min_x..=max_x {
            let src_x = dx as f32 - shift.x;
            let src_y = dy as f32 - shift.y;
            let dist = Point::new(src_x, src_y).distance(iris);
            let weight = feather(dist, radius);
            if weight <= 0.0 {
                continue;
            }
            let Some(sampled) = sample_bilinear(&original, frame.width, frame.height, src_x, src_y)
            else {
                continue;
            };
            let base = frame.pixel(dx as u32, dy as u32);
            let blended = [
                blend(base[0], sampled[0], weight),
                blend(base[1], sampled[1], weight),
                blend(base[2], sampled[2], weight),
            ];
            frame.set_pixel(dx as u32, dy as u32, blended);
        }
    }
}

fn feather(dist: f32, radius: f32) -> f32 {
    let inner = radius * FEATHER_INNER;
    let outer = radius * FEATHER_OUTER;
    if dist <= inner {
        1.0
    } else if dist >= outer {
        0.0
    } else {
        let t = (dist - inner) / (outer - inner);
        0.5 * (1.0 + (std::f32::consts::PI * t).cos())
    }
}

fn blend(base: u8, sample: u8, weight: f32) -> u8 {
    let value = base as f32 * (1.0 - weight) + sample as f32 * weight;
    value.round().clamp(0.0, 255.0) as u8
}

fn sample_bilinear(data: &[u8], width: u32, height: u32, x: f32, y: f32) -> Option<[u8; 3]> {
    if x < 0.0 || y < 0.0 || x > (width - 1) as f32 || y > (height - 1) as f32 {
        return None;
    }
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let at = |px: u32, py: u32, c: usize| data[(((py * width + px) * 3) as usize) + c] as f32;

    let mut out = [0u8; 3];
    for (c, channel) in out.iter_mut().enumerate() {
        let top = at(x0, y0, c) * (1.0 - fx) + at(x1, y0, c) * fx;
        let bottom = at(x0, y1, c) * (1.0 - fx) + at(x1, y1, c) * fx;
        *channel = (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(width: u32, height: u32, color: [u8; 3]) -> RgbFrame {
        let mut frame = RgbFrame::new(width, height);
        for y in 0..height {
            for x in 0..width {
                frame.set_pixel(x, y, color);
            }
        }
        frame
    }

    fn eye_at(iris: Point, eye_center: Point) -> FaceLandmarks {
        let eye = EyeLandmarks {
            iris_center: iris,
            eye_center,
            iris_radius: 6.0,
        };
        FaceLandmarks {
            left_eye: eye,
            right_eye: eye,
        }
    }

    #[test]
    fn skips_when_already_centered() {
        let mut frame = solid_frame(64, 64, [120, 120, 120]);
        frame.set_pixel(32, 32, [10, 10, 10]);
        let before = frame.data.clone();
        let r = WarpRedirector::new(0.9);
        let center = Point::new(32.0, 32.0);
        r.redirect(&mut frame, &[eye_at(center, center)]).unwrap();
        assert_eq!(before, frame.data);
    }

    #[test]
    fn moves_dark_iris_toward_eye_center() {
        let mut frame = solid_frame(64, 64, [200, 200, 200]);
        let iris = Point::new(24.0, 32.0);
        let eye_center = Point::new(32.0, 32.0);
        for dy in -4i32..=4 {
            for dx in -4i32..=4 {
                if dx * dx + dy * dy <= 16 {
                    frame.set_pixel((24 + dx) as u32, (32 + dy) as u32, [0, 0, 0]);
                }
            }
        }
        let darkness_at = |f: &RgbFrame, x: u32| f.pixel(x, 32)[0];
        let dark_before_target = darkness_at(&frame, 31);

        let r = WarpRedirector::new(1.0);
        r.redirect(&mut frame, &[eye_at(iris, eye_center)]).unwrap();

        let dark_after_target = darkness_at(&frame, 31);
        assert!(
            dark_after_target < dark_before_target,
            "iris should have moved toward eye center (got {dark_after_target} vs {dark_before_target})"
        );
    }

    #[test]
    fn strength_zero_is_noop() {
        let mut frame = solid_frame(48, 48, [90, 90, 90]);
        frame.set_pixel(20, 24, [0, 0, 0]);
        let before = frame.data.clone();
        let r = WarpRedirector::new(0.0);
        r.redirect(
            &mut frame,
            &[eye_at(Point::new(20.0, 24.0), Point::new(28.0, 24.0))],
        )
        .unwrap();
        assert_eq!(before, frame.data);
    }
}
