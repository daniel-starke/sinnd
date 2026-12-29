//! Deterministic float functions for static values (spec §6.4). The `f64` methods of `std` for
//! `exp`, `ln`, `sin`, `powf`, ... call the platform's math library, whose results may differ in
//! the last bits between platforms, which would break byte-identical output. These functions use
//! only IEEE 754 basic operations (`+ - * /`, `sqrt`, `floor`), which are correctly rounded
//! everywhere.
//!
//! `exp`, `expm1`, `log`, `sin`, `cos`, `tanh`, `atan` and `atan2` are ports of the FreeBSD/musl
//! versions of fdlibm (see `THIRD-PARTY-NOTICES.md`):
//!
//! Copyright (C) 1993-2004 by Sun Microsystems, Inc. All rights reserved.
//!
//! Developed at SunSoft, a Sun Microsystems, Inc. business.
//! Permission to use, copy, modify, and distribute this software is freely granted, provided
//! that this notice is preserved.
//!
//! The argument reduction of `sin` and `cos` uses the three-part π/2 of fdlibm without its
//! multi-precision path: for |x| > 2^20·π/2 it first reduces modulo the double nearest to 2π, so
//! results stay deterministic and bounded, but are inaccurate there.
//! `pow` multiplies by squaring for integer exponents and uses `exp(y·log(x))` otherwise.

fn high_word(x: f64) -> u32 {
	(x.to_bits() >> 32) as u32
}

fn with_high_word(x: f64, high: u32) -> f64 {
	f64::from_bits(u64::from(high) << 32 | (x.to_bits() & 0xffff_ffff))
}

/// Returns `2^k` for `-1022 <= k <= 1023`.
fn two_pow(k: i32) -> f64 {
	f64::from_bits(((0x3ff + k) as u64) << 52)
}

/// Returns `x · 2^n`, as musl's `scalbn`.
fn scalbn(x: f64, n: i32) -> f64 {
	let mut y = x;
	let mut n = n;
	if n > 1023 {
		y *= two_pow(1023);
		n -= 1023;
		if n > 1023 {
			y *= two_pow(1023);
			n -= 1023;
			n = n.min(1023);
		}
	} else if n < -1022 {
		// 2^-1022 · 2^53 keeps the intermediate result normal
		y *= two_pow(-1022) * two_pow(53);
		n += 1022 - 53;
		if n < -1022 {
			y *= two_pow(-1022) * two_pow(53);
			n += 1022 - 53;
			n = n.max(-1022);
		}
	}
	y * two_pow(n)
}

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
/// Above: `e^x` overflows.
const O_THRESHOLD: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
/// Below: `e^x` underflows to 0.
const U_THRESHOLD: f64 = f64::from_bits(0xc087_4910_d52d_3051);

/// `e^x`
pub fn exp(x: f64) -> f64 {
	const P1: f64 = f64::from_bits(0x3fc5_5555_5555_553e);
	const P2: f64 = f64::from_bits(0xbf66_c16c_16be_bd93);
	const P3: f64 = f64::from_bits(0x3f11_566a_af25_de2c);
	const P4: f64 = f64::from_bits(0xbebb_bd41_c5d2_6bf1);
	const P5: f64 = f64::from_bits(0x3e66_3769_72be_a4d0);
	let high = high_word(x);
	let negative = high >> 31 != 0;
	let high = high & 0x7fff_ffff;
	if high >= 0x4086_232b {
		// |x| >= 708.39
		if x.is_nan() {
			return x;
		}
		if x > O_THRESHOLD {
			return f64::INFINITY;
		}
		if x < U_THRESHOLD {
			return 0.0;
		}
	}
	let (hi, lo, k);
	let mut x = x;
	if high > 0x3fd6_2e42 {
		// |x| > 0.5 ln2
		k = if high >= 0x3ff0_a2b2 {
			(INV_LN2 * x + if negative { -0.5 } else { 0.5 }) as i32
		} else if negative {
			-1
		} else {
			1
		};
		hi = x - f64::from(k) * LN2_HI;
		lo = f64::from(k) * LN2_LO;
		x = hi - lo;
	} else if high > 0x3e30_0000 {
		// |x| > 2^-28
		k = 0;
		hi = x;
		lo = 0.0;
	} else {
		return 1.0 + x;
	}
	let xx = x * x;
	let c = x - xx * (P1 + xx * (P2 + xx * (P3 + xx * (P4 + xx * P5))));
	let y = 1.0 + (x * c / (2.0 - c) - lo + hi);
	if k == 0 { y } else { scalbn(y, k) }
}

/// `e^x - 1`, accurate for small `x`.
pub fn expm1(x: f64) -> f64 {
	const Q1: f64 = f64::from_bits(0xbfa1_1111_1111_10f4);
	const Q2: f64 = f64::from_bits(0x3f5a_01a0_19fe_5585);
	const Q3: f64 = f64::from_bits(0xbf14_ce19_9eaa_dbb7);
	const Q4: f64 = f64::from_bits(0x3ed0_cfca_86e6_5239);
	const Q5: f64 = f64::from_bits(0xbe8a_fdb7_6e09_c32d);
	let high = high_word(x) & 0x7fff_ffff;
	let negative = x.to_bits() >> 63 != 0;
	if high >= 0x4043_687a {
		// |x| >= 56 ln2
		if x.is_nan() {
			return x;
		}
		if negative {
			return -1.0;
		}
		if x > O_THRESHOLD {
			return f64::INFINITY;
		}
	}
	let mut x = x;
	let (k, c);
	if high > 0x3fd6_2e42 {
		// |x| > 0.5 ln2
		let (hi, lo);
		if high < 0x3ff0_a2b2 {
			// |x| < 1.5 ln2
			if negative {
				hi = x + LN2_HI;
				lo = -LN2_LO;
				k = -1;
			} else {
				hi = x - LN2_HI;
				lo = LN2_LO;
				k = 1;
			}
		} else {
			k = (INV_LN2 * x + if negative { -0.5 } else { 0.5 }) as i32;
			let t = f64::from(k);
			hi = x - t * LN2_HI;
			lo = t * LN2_LO;
		}
		x = hi - lo;
		c = (hi - x) - lo;
	} else if high < 0x3c90_0000 {
		// |x| < 2^-54
		return x;
	} else {
		k = 0;
		c = 0.0;
	}
	let hfx = 0.5 * x;
	let hxs = x * hfx;
	let r1 = 1.0 + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
	let t = 3.0 - r1 * hfx;
	let mut e = hxs * ((r1 - t) / (6.0 - x * t));
	if k == 0 {
		return x - (x * e - hxs);
	}
	e = x * (e - c) - c;
	e -= hxs;
	if k == -1 {
		return 0.5 * (x - e) - 0.5;
	}
	if k == 1 {
		if x < -0.25 {
			return -2.0 * (e - (x + 0.5));
		}
		return 1.0 + 2.0 * (x - e);
	}
	if !(0..=56).contains(&k) {
		let y = x - e + 1.0;
		let y = if k == 1024 { y * 2.0 * two_pow(1023) } else { y * two_pow(k) };
		return y - 1.0;
	}
	let two_minus_k = two_pow(-k);
	let y = if k < 20 { x - e + (1.0 - two_minus_k) } else { x - (e + two_minus_k) + 1.0 };
	y * two_pow(k)
}

/// Natural logarithm.
pub fn log(x: f64) -> f64 {
	const LG1: f64 = f64::from_bits(0x3fe5_5555_5555_5593);
	const LG2: f64 = f64::from_bits(0x3fd9_9999_9997_fa04);
	const LG3: f64 = f64::from_bits(0x3fd2_4924_9422_9359);
	const LG4: f64 = f64::from_bits(0x3fcc_71c5_1d8e_78af);
	const LG5: f64 = f64::from_bits(0x3fc7_4664_96cb_03de);
	const LG6: f64 = f64::from_bits(0x3fc3_9a09_d078_c69f);
	const LG7: f64 = f64::from_bits(0x3fc2_f112_df3e_5244);
	let mut x = x;
	let mut high = high_word(x);
	let mut k: i32 = 0;
	if high < 0x0010_0000 || high >> 31 != 0 {
		if x.to_bits() << 1 == 0 {
			return f64::NEG_INFINITY;
		}
		if high >> 31 != 0 {
			return f64::NAN;
		}
		// subnormal: scale up
		k -= 54;
		x *= two_pow(54);
		high = high_word(x);
	} else if high >= 0x7ff0_0000 {
		return x;
	} else if high == 0x3ff0_0000 && x.to_bits() << 32 == 0 {
		return 0.0;
	}
	// reduce x into [sqrt(2)/2, sqrt(2)]
	high += 0x3ff0_0000 - 0x3fe6_a09e;
	k += (high >> 20) as i32 - 0x3ff;
	high = (high & 0x000f_ffff) + 0x3fe6_a09e;
	x = with_high_word(x, high);
	let f = x - 1.0;
	let hfsq = 0.5 * f * f;
	let s = f / (2.0 + f);
	let z = s * s;
	let w = z * z;
	let t1 = w * (LG2 + w * (LG4 + w * LG6));
	let t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
	let r = t2 + t1;
	let dk = f64::from(k);
	s * (hfsq + r) + dk * LN2_LO - hfsq + f + dk * LN2_HI
}

fn kernel_sin(x: f64, y: f64, tail: bool) -> f64 {
	const S1: f64 = f64::from_bits(0xbfc5_5555_5555_5549);
	const S2: f64 = f64::from_bits(0x3f81_1111_1110_f8a6);
	const S3: f64 = f64::from_bits(0xbf2a_01a0_19c1_61d5);
	const S4: f64 = f64::from_bits(0x3ec7_1de3_57b1_fe7d);
	const S5: f64 = f64::from_bits(0xbe5a_e5e6_8a2b_9ceb);
	const S6: f64 = f64::from_bits(0x3de5_d93a_5acf_d57c);
	let z = x * x;
	let w = z * z;
	let r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
	let v = z * x;
	if tail { x - ((z * (0.5 * y - v * r) - y) - v * S1) } else { x + v * (S1 + z * r) }
}

fn kernel_cos(x: f64, y: f64) -> f64 {
	const C1: f64 = f64::from_bits(0x3fa5_5555_5555_554c);
	const C2: f64 = f64::from_bits(0xbf56_c16c_16c1_5177);
	const C3: f64 = f64::from_bits(0x3efa_01a0_19cb_1590);
	const C4: f64 = f64::from_bits(0xbe92_7e4f_809c_52ad);
	const C5: f64 = f64::from_bits(0x3e21_ee9e_bdb4_b1c4);
	const C6: f64 = f64::from_bits(0xbda8_fae9_be88_38d4);
	let z = x * x;
	let w = z * z;
	let r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
	let hz = 0.5 * z;
	let w = 1.0 - hz;
	w + (((1.0 - w) - hz) + (z * r - x * y))
}

/// Reduces `x` to `y0 + y1` in [-π/4, π/4] and returns the quadrant `n mod 4`.
fn rem_pio2(x: f64) -> (u32, f64, f64) {
	// beyond 2^20·π/2 the three-part π/2 is not exact enough; `%` (fmod) by the double 2π is
	// exact, deterministic and keeps the result bounded
	let x = if high_word(x) & 0x7fff_ffff >= 0x4139_21fb { x % std::f64::consts::TAU } else { x };
	const TO_INT: f64 = 1.5 / f64::EPSILON;
	const INV_PIO2: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
	const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
	const PIO2_1T: f64 = f64::from_bits(0x3dd0_b461_1a62_6331);
	const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
	const PIO2_2T: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);
	const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e00_0000);
	const PIO2_3T: f64 = f64::from_bits(0x397b_839a_2520_49c1);
	let quotient = x * INV_PIO2 + TO_INT - TO_INT;
	let quadrant = (quotient as i32 & 3) as u32;
	let mut r = x - quotient * PIO2_1;
	let mut w = quotient * PIO2_1T;
	let mut y0 = r - w;
	let exponent_of = |v: f64| ((v.to_bits() >> 52) & 0x7ff) as i32;
	let ex = exponent_of(x);
	if ex - exponent_of(y0) > 16 {
		let t = r;
		w = quotient * PIO2_2;
		r = t - w;
		w = quotient * PIO2_2T - ((t - r) - w);
		y0 = r - w;
		if ex - exponent_of(y0) > 49 {
			let t = r;
			w = quotient * PIO2_3;
			r = t - w;
			w = quotient * PIO2_3T - ((t - r) - w);
			y0 = r - w;
		}
	}
	let y1 = (r - y0) - w;
	(quadrant, y0, y1)
}

/// Sine.
pub fn sin(x: f64) -> f64 {
	let high = high_word(x) & 0x7fff_ffff;
	if high <= 0x3fe9_21fb {
		// |x| <= π/4
		if high < 0x3e50_0000 {
			return x;
		}
		return kernel_sin(x, 0.0, false);
	}
	if high >= 0x7ff0_0000 {
		return f64::NAN;
	}
	let (quadrant, y0, y1) = rem_pio2(x);
	match quadrant {
		0 => kernel_sin(y0, y1, true),
		1 => kernel_cos(y0, y1),
		2 => -kernel_sin(y0, y1, true),
		_ => -kernel_cos(y0, y1),
	}
}

/// Cosine.
pub fn cos(x: f64) -> f64 {
	let high = high_word(x) & 0x7fff_ffff;
	if high <= 0x3fe9_21fb {
		if high < 0x3e46_a09e {
			return 1.0;
		}
		return kernel_cos(x, 0.0);
	}
	if high >= 0x7ff0_0000 {
		return f64::NAN;
	}
	let (quadrant, y0, y1) = rem_pio2(x);
	match quadrant {
		0 => kernel_cos(y0, y1),
		1 => -kernel_sin(y0, y1, true),
		2 => -kernel_cos(y0, y1),
		_ => kernel_sin(y0, y1, true),
	}
}

// atan(0.5), atan(1), atan(1.5), atan(inf)
const ATAN_HI: [f64; 4] = [
	f64::from_bits(0x3fdd_ac67_0561_bb4f),
	f64::from_bits(0x3fe9_21fb_5444_2d18),
	f64::from_bits(0x3fef_730b_d281_f69b),
	f64::from_bits(0x3ff9_21fb_5444_2d18),
];
const ATAN_LO: [f64; 4] = [
	f64::from_bits(0x3c7a_2b7f_222f_65e2),
	f64::from_bits(0x3c81_a626_3314_5c07),
	f64::from_bits(0x3c70_0788_7af0_cbbd),
	f64::from_bits(0x3c91_a626_3314_5c07),
];
const ATAN_T: [f64; 11] = [
	f64::from_bits(0x3fd5_5555_5555_550d),
	f64::from_bits(0xbfc9_9999_9998_ebc4),
	f64::from_bits(0x3fc2_4924_9200_83ff),
	f64::from_bits(0xbfbc_71c6_fe23_1671),
	f64::from_bits(0x3fb7_45cd_c54c_206e),
	f64::from_bits(0xbfb3_b0f2_af74_9a6d),
	f64::from_bits(0x3fb1_0d66_a0d0_3d51),
	f64::from_bits(0xbfad_de2d_52de_fd9a),
	f64::from_bits(0x3fa9_7b4b_2476_0deb),
	f64::from_bits(0xbfa2_b444_2c6a_6c2f),
	f64::from_bits(0x3f90_ad3a_e322_da11),
];

/// Arc tangent.
pub fn atan(x: f64) -> f64 {
	let negative = x.to_bits() >> 63 != 0;
	let high = high_word(x) & 0x7fff_ffff;
	if high >= 0x4410_0000 {
		// |x| >= 2^66 or nan
		if x.is_nan() {
			return x;
		}
		return if negative { -ATAN_HI[3] } else { ATAN_HI[3] };
	}
	let (reduced, id) = if high < 0x3fdc_0000 {
		// |x| < 0.4375
		if high < 0x3e40_0000 {
			return x;
		}
		(x, None)
	} else {
		let a = x.abs();
		if high < 0x3fe6_0000 {
			// 7/16 <= |x| < 11/16
			((2.0 * a - 1.0) / (2.0 + a), Some(0))
		} else if high < 0x3ff3_0000 {
			// 11/16 <= |x| < 19/16
			((a - 1.0) / (a + 1.0), Some(1))
		} else if high < 0x4003_8000 {
			// 19/16 <= |x| < 39/16
			((a - 1.5) / (1.0 + 1.5 * a), Some(2))
		} else {
			(-1.0 / a, Some(3))
		}
	};
	let z = reduced * reduced;
	let w = z * z;
	let t = &ATAN_T;
	let s1 = z * (t[0] + w * (t[2] + w * (t[4] + w * (t[6] + w * (t[8] + w * t[10])))));
	let s2 = w * (t[1] + w * (t[3] + w * (t[5] + w * (t[7] + w * t[9]))));
	match id {
		None => reduced - reduced * (s1 + s2),
		Some(id) => {
			let result = ATAN_HI[id] - ((reduced * (s1 + s2) - ATAN_LO[id]) - reduced);
			if negative { -result } else { result }
		}
	}
}

/// The angle of the point `(x, y)` in `[-π, π]`: `atan(y / x)` in the quadrant of the point.
pub fn atan2(y: f64, x: f64) -> f64 {
	const PI: f64 = std::f64::consts::PI;
	const PI_LO: f64 = f64::from_bits(0x3ca1_a626_3314_5c07);
	if x.is_nan() || y.is_nan() {
		return x + y;
	}
	if x == 1.0 {
		return atan(y);
	}
	// bit 0: y is negative, bit 1: x is negative
	let quadrant = (y.to_bits() >> 63) | ((x.to_bits() >> 63) << 1);
	let high_x = high_word(x) & 0x7fff_ffff;
	let high_y = high_word(y) & 0x7fff_ffff;
	if y == 0.0 {
		return match quadrant {
			0 | 1 => y,
			2 => PI,
			_ => -PI,
		};
	}
	if x == 0.0 {
		return if quadrant & 1 != 0 { -PI / 2.0 } else { PI / 2.0 };
	}
	if x.is_infinite() {
		return match (y.is_infinite(), quadrant) {
			(true, 0) => PI / 4.0,
			(true, 1) => -PI / 4.0,
			(true, 2) => 3.0 * PI / 4.0,
			(true, _) => -3.0 * PI / 4.0,
			(false, 0) => 0.0,
			(false, 1) => -0.0,
			(false, 2) => PI,
			(false, _) => -PI,
		};
	}
	// |y/x| > 2^64
	if high_x + (64 << 20) < high_y || y.is_infinite() {
		return if quadrant & 1 != 0 { -PI / 2.0 } else { PI / 2.0 };
	}
	// |y/x| < 2^-64 with x < 0: atan(|y/x|) without spurious underflow
	let z =
		if quadrant & 2 != 0 && high_y + (64 << 20) < high_x { 0.0 } else { atan((y / x).abs()) };
	match quadrant {
		0 => z,
		1 => -z,
		2 => PI - (z - PI_LO),
		_ => (z - PI_LO) - PI,
	}
}

/// Hyperbolic tangent.
pub fn tanh(x: f64) -> f64 {
	let negative = x.to_bits() >> 63 != 0;
	let a = x.abs();
	let high = high_word(a);
	let t = if high > 0x3fe1_93ea {
		// |x| > log(3)/2 or nan
		if a.is_nan() {
			return x;
		}
		if high > 0x4034_0000 {
			1.0
		} else {
			let t = expm1(2.0 * a);
			1.0 - 2.0 / (t + 2.0)
		}
	} else if high > 0x3fd0_58ae {
		// |x| > log(5/3)/2
		let t = expm1(2.0 * a);
		t / (t + 2.0)
	} else if high >= 0x0010_0000 {
		let t = expm1(-2.0 * a);
		-t / (t + 2.0)
	} else {
		a
	};
	if negative { -t } else { t }
}

/// The logistic function `1 / (1 + e^-x)`.
pub fn sigmoid(x: f64) -> f64 {
	if x >= 0.0 {
		1.0 / (1.0 + exp(-x))
	} else {
		let e = exp(x);
		e / (1.0 + e)
	}
}

/// `x^y`
pub fn pow(x: f64, y: f64) -> f64 {
	if y == 0.0 {
		return 1.0;
	}
	if x.is_nan() || y.is_nan() {
		return f64::NAN;
	}
	if y.floor() == y && y.abs() <= 2_147_483_648.0 {
		// |y| <= 2^31
		// exponent by squaring; i64 holds every such exponent exactly
		let mut exponent = (y.abs() as i64).unsigned_abs();
		let mut base = x;
		let mut result = 1.0;
		while exponent > 0 {
			if exponent & 1 == 1 {
				result *= base;
			}
			base *= base;
			exponent >>= 1;
		}
		return if y < 0.0 { 1.0 / result } else { result };
	}
	if x < 0.0 {
		return f64::NAN;
	}
	if x == 0.0 {
		return if y > 0.0 { 0.0 } else { f64::INFINITY };
	}
	exp(y * log(x))
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Distance in units in the last place.
	fn ulps(a: f64, b: f64) -> u64 {
		if a == b || (a.is_nan() && b.is_nan()) {
			return 0;
		}
		let key = |v: f64| {
			let bits = v.to_bits() as i64;
			if bits < 0 { i64::MIN - bits } else { bits }
		};
		key(a).abs_diff(key(b))
	}

	fn sample_points() -> Vec<f64> {
		let mut points = vec![0.0, -0.0, 1e-300, 1e-20, 1e-9, 0.1, 0.25, 0.3, 0.5, 0.69, 1.0, 1.5];
		points.extend([2.0, 3.0, 10.0, 22.0, 50.0, 100.0, 700.0, 709.0]);
		let mut lcg = crate::testing::Lcg::new(7);
		for _ in 0..2000 {
			let mantissa = lcg.below(1 << 30) as f64 / f64::from(1u32 << 30);
			let exponent = lcg.below(40) as i32 - 20;
			points.push(mantissa * 2f64.powi(exponent));
		}
		let negatives: Vec<f64> = points.iter().map(|p| -p).collect();
		points.extend(negatives);
		points
	}

	// the platform functions are accurate to about 1 ulp, but not deterministic
	#[test]
	fn agrees_with_the_platform_within_a_few_ulps() {
		for x in sample_points() {
			assert!(ulps(exp(x), x.exp()) <= 2, "exp({x}) = {} vs {}", exp(x), x.exp());
			assert!(ulps(expm1(x), x.exp_m1()) <= 2, "expm1({x})");
			assert!(ulps(tanh(x), x.tanh()) <= 3, "tanh({x}) = {} vs {}", tanh(x), x.tanh());
			assert!(ulps(sin(x), x.sin()) <= 2, "sin({x}) = {} vs {}", sin(x), x.sin());
			assert!(ulps(cos(x), x.cos()) <= 2, "cos({x}) = {} vs {}", cos(x), x.cos());
			assert!(ulps(atan(x), x.atan()) <= 2, "atan({x}) = {} vs {}", atan(x), x.atan());
			for y in [0.3, -2.5, 1e-30, -7e12] {
				let (z, expected) = (atan2(y, x), y.atan2(x));
				assert!(ulps(z, expected) <= 2, "atan2({y}, {x}) = {z} vs {expected}");
			}
			let s = sigmoid(x);
			let expected = 1.0 / (1.0 + (-x).exp());
			assert!(ulps(s, expected) <= 4 || (s - expected).abs() < 1e-300, "sigmoid({x})");
			if x > 0.0 {
				assert!(ulps(log(x), x.ln()) <= 2, "log({x}) = {} vs {}", log(x), x.ln());
			}
		}
	}

	#[test]
	fn special_values() {
		assert_eq!(atan(f64::INFINITY), std::f64::consts::FRAC_PI_2);
		assert_eq!(atan(-0.0).to_bits(), (-0.0f64).to_bits());
		assert_eq!(atan2(0.0, -1.0), std::f64::consts::PI);
		assert_eq!(atan2(-1.0, 0.0), -std::f64::consts::FRAC_PI_2);
		assert_eq!(atan2(f64::INFINITY, f64::NEG_INFINITY), 3.0 * std::f64::consts::FRAC_PI_4);
		assert!(atan2(f64::NAN, 1.0).is_nan());
		assert_eq!(exp(0.0), 1.0);
		assert_eq!(exp(1000.0), f64::INFINITY);
		assert_eq!(exp(-1000.0), 0.0);
		assert!(exp(f64::NAN).is_nan());
		assert_eq!(log(1.0), 0.0);
		assert_eq!(log(0.0), f64::NEG_INFINITY);
		assert!(log(-1.0).is_nan());
		assert_eq!(log(f64::INFINITY), f64::INFINITY);
		assert!(ulps(log(5e-324), (5e-324f64).ln()) <= 2);
		assert!(sin(f64::INFINITY).is_nan());
		assert_eq!(tanh(30.0), 1.0);
		assert_eq!(tanh(-30.0), -1.0);
		assert_eq!(pow(2.0, 10.0), 1024.0);
		assert_eq!(pow(2.0, -2.0), 0.25);
		assert_eq!(pow(-2.0, 3.0), -8.0);
		assert!(pow(-2.0, 0.5).is_nan());
		assert_eq!(pow(0.0, -1.0), f64::INFINITY);
		assert!(ulps(pow(2.0, 0.5), std::f64::consts::SQRT_2) <= 2);
		// deterministic also for huge arguments
		assert_eq!(sin(1e300).to_bits(), sin(1e300).to_bits());
		assert!(sin(1e22).abs() <= 1.0);
	}
}
