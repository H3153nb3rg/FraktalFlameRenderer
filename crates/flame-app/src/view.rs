//! Kamera-Bewegungen mit der Maus: verschieben und zoomen.
//!
//! Reine Rechnerei ohne Oberfläche, deshalb gut zu testen.
//!
//! Der Renderer bildet einen Weltpunkt `p` so auf den Bildschirm ab
//! (siehe `CameraMap` in flame-core):
//!
//! ```text
//! s = R · (p − c) · scale        R = [cos −sin]   c = Kameramitte
//!                                    [sin  cos]   scale = Pixel pro Welteinheit
//! ```
//!
//! Die Bildschirm-y-Achse zeigt nach unten, genau wie die Zeilen im
//! Histogramm. Für den Rückweg braucht man die Umkehrung: `R⁻¹` ist die
//! Drehung in die Gegenrichtung.

use flame_core::Point;
use flame_core::scene::Camera;

/// Wandelt einen Versatz in Pixeln in einen Versatz in Weltkoordinaten.
fn screen_to_world(camera: &Camera, image_width: f32, dx: f32, dy: f32) -> Point {
    let scale = f64::from(image_width) / camera.width;
    let (sin, cos) = camera.rotation.to_radians().sin_cos();
    let (dx, dy) = (f64::from(dx), f64::from(dy));
    // R⁻¹ · d / scale
    Point::new(
        (cos * dx + sin * dy) / scale,
        (-sin * dx + cos * dy) / scale,
    )
}

/// Verschiebt die Kamera so, dass das Bild der Maus um `(dx, dy)` Pixel folgt.
pub fn pan(camera: &mut Camera, image_width: f32, dx: f32, dy: f32) {
    let w = screen_to_world(camera, image_width, dx, dy);
    camera.center = Point::new(camera.center.x - w.x, camera.center.y - w.y);
}

/// Zoomt um `factor` (kleiner als 1 = hinein) so, dass der Punkt unter der
/// Maus stehen bleibt. `(ox, oy)` ist der Abstand der Maus zur Bildmitte in
/// Pixeln.
pub fn zoom(camera: &mut Camera, image_width: f32, factor: f64, ox: f32, oy: f32) {
    let w = screen_to_world(camera, image_width, ox, oy);
    // Der Weltpunkt unter der Maus ist c + w. Nach dem Zoom liegt er bei
    // c' + w·factor, soll aber gleich bleiben: c' = c + w·(1 − factor).
    camera.center = Point::new(
        camera.center.x + w.x * (1.0 - factor),
        camera.center.y + w.y * (1.0 - factor),
    );
    camera.width *= factor;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wo landet der Weltpunkt `p` auf dem Bildschirm (relativ zur Mitte)?
    /// Dieselbe Formel wie im Renderer.
    fn project(camera: &Camera, image_width: f32, p: Point) -> (f64, f64) {
        let scale = f64::from(image_width) / camera.width;
        let (sin, cos) = camera.rotation.to_radians().sin_cos();
        let (dx, dy) = (p.x - camera.center.x, p.y - camera.center.y);
        ((dx * cos - dy * sin) * scale, (dx * sin + dy * cos) * scale)
    }

    fn camera() -> Camera {
        Camera {
            center: Point::new(0.3, -0.2),
            width: 4.0,
            rotation: 30.0,
        }
    }

    #[test]
    fn panning_moves_the_image_with_the_mouse() {
        let mut cam = camera();
        let p = Point::new(1.0, 0.5);
        let before = project(&cam, 800.0, p);
        pan(&mut cam, 800.0, 25.0, -10.0);
        let after = project(&cam, 800.0, p);
        assert!((after.0 - before.0 - 25.0).abs() < 1e-9);
        assert!((after.1 - before.1 + 10.0).abs() < 1e-9);
    }

    #[test]
    fn zoom_keeps_the_point_under_the_mouse() {
        let mut cam = camera();
        let (ox, oy) = (120.0, -45.0);
        // Der Weltpunkt, der gerade unter der Maus liegt:
        let w = screen_to_world(&cam, 800.0, ox, oy);
        let p = Point::new(cam.center.x + w.x, cam.center.y + w.y);
        zoom(&mut cam, 800.0, 0.5, ox, oy);
        let (sx, sy) = project(&cam, 800.0, p);
        assert!((sx - f64::from(ox)).abs() < 1e-9 && (sy - f64::from(oy)).abs() < 1e-9);
        assert_eq!(cam.width, 2.0);
    }
}
