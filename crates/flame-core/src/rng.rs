//! Schneller, reproduzierbarer Zufallsgenerator für das Chaos Game.
//!
//! Wir brauchen pro Iteration mehrere Zufallszahlen, aber keine
//! kryptografische Qualität. xoshiro256** ist schnell, hat eine sehr lange
//! Periode und gute statistische Eigenschaften. Der Startzustand wird aus
//! einem 64-Bit-Seed mit SplitMix64 erzeugt, wie es die Autoren empfehlen
//! (<https://prng.di.unimi.it/>).
//!
//! Eigener Code statt des Crates `rand`: Es sind nur gut 30 Zeilen, und so
//! bleibt die Ausgabe über Versionen hinweg stabil, was für Testbilder zählt.

/// Zustand von xoshiro256**. `Clone` ist bewusst nicht abgeleitet, damit nicht
/// versehentlich zwei Threads dieselbe Zahlenfolge benutzen.
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Erzeugt einen Generator aus einem beliebigen Seed (auch 0 ist erlaubt).
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        // `std::array::from_fn` ruft die Closure für jeden Index einmal auf.
        let s = std::array::from_fn(|_| splitmix64(&mut sm));
        Self { s }
    }

    /// Nächste 64-Bit-Zufallszahl.
    pub fn next_u64(&mut self) -> u64 {
        let [s0, s1, s2, s3] = &mut self.s;
        let result = s1.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = *s1 << 17;
        *s2 ^= *s0;
        *s3 ^= *s1;
        *s1 ^= *s2;
        *s0 ^= *s3;
        *s2 ^= t;
        *s3 = s3.rotate_left(45);
        result
    }

    /// Gleichverteilt in [0, 1). Nutzt die oberen 53 Bit, das ist genau die
    /// Mantissengenauigkeit eines f64.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Gleichverteilt in [-1, 1).
    pub fn next_signed(&mut self) -> f64 {
        2.0 * self.next_f64() - 1.0
    }
}

/// Ein Schritt von SplitMix64; verändert `state` und liefert den nächsten Wert.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_sequence() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn different_seeds_differ() {
        assert_ne!(Rng::new(1).next_u64(), Rng::new(2).next_u64());
    }

    #[test]
    fn f64_in_unit_interval_and_roughly_uniform() {
        let mut rng = Rng::new(7);
        let n = 100_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let x = rng.next_f64();
            assert!((0.0..1.0).contains(&x));
            sum += x;
        }
        let mean = sum / f64::from(n);
        assert!((mean - 0.5).abs() < 0.01, "Mittelwert {mean}");
    }
}
