//! TrueType subsetter: keeps the glyphs of a set of characters (with the components of composite
//! glyphs), renumbers them in their original order and writes a font with the tables a renderer
//! needs: `cmap` (format 4), `glyf`/`loca` without hinting instructions, `head`, `hhea`, `hmtx`,
//! `maxp`, `name`, `OS/2`, `post` (version 3) and `kern` (format 0). Layout tables (`GSUB`,
//! `GPOS`, `GDEF`, `MATH`) and hinting tables are left out, so renderers kern with the `kern`
//! table, the same pairs the generated metrics use.

use std::collections::BTreeMap;
use std::fmt;

/// Why a font could not be read or subset.
#[derive(Debug)]
pub enum FontError {
	Truncated(&'static str),
	MissingTable(&'static str),
	Unsupported(String),
	MissingGlyphs(Vec<char>),
}

impl fmt::Display for FontError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			FontError::Truncated(table) => write!(f, "table `{table}` is truncated"),
			FontError::MissingTable(table) => write!(f, "the font has no `{table}` table"),
			FontError::Unsupported(what) => write!(f, "unsupported font: {what}"),
			FontError::MissingGlyphs(chars) => {
				let list: Vec<String> =
					chars.iter().map(|c| format!("U+{:04X} {c}", u32::from(*c))).collect();
				write!(f, "the font has no glyph for {}", list.join(", "))
			}
		}
	}
}

/// Big-endian reads from a table.
struct Reader<'a> {
	data: &'a [u8],
	table: &'static str,
}

impl<'a> Reader<'a> {
	fn u16(&self, offset: usize) -> Result<u16, FontError> {
		let bytes = self.data.get(offset..offset + 2).ok_or(FontError::Truncated(self.table))?;
		Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
	}

	fn i16(&self, offset: usize) -> Result<i16, FontError> {
		Ok(self.u16(offset)? as i16)
	}

	fn u32(&self, offset: usize) -> Result<u32, FontError> {
		let bytes = self.data.get(offset..offset + 4).ok_or(FontError::Truncated(self.table))?;
		Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
	}

	fn bytes(&self, start: usize, end: usize) -> Result<&'a [u8], FontError> {
		self.data.get(start..end).ok_or(FontError::Truncated(self.table))
	}
}

/// A parsed font: its tables by tag.
pub struct Font<'a> {
	tables: BTreeMap<[u8; 4], &'a [u8]>,
}

/// The metrics of the subset, for the generated metrics file. Values in font units.
#[derive(Debug, Clone, PartialEq)]
pub struct SubsetMetrics {
	pub units_per_em: u16,
	pub ascender: i16,
	pub descender: i16,
	pub line_gap: i16,
	pub cap_height: i16,
	pub x_height: i16,
	/// Advance of `.notdef`, used for characters outside the subset.
	pub missing_advance: u16,
	/// Advance of every character of the subset, sorted by character.
	pub advances: Vec<(char, u16)>,
	/// Kerning of character pairs, sorted by pair; pairs without kerning are left out.
	pub kerning: Vec<(char, char, i16)>,
}

/// The result of [`Font::subset`].
pub struct Subset {
	pub font: Vec<u8>,
	pub metrics: SubsetMetrics,
}

fn tag(name: &str) -> [u8; 4] {
	let bytes = name.as_bytes();
	[bytes[0], bytes[1], bytes[2], bytes[3]]
}

impl<'a> Font<'a> {
	/// Reads the table directory of a TrueType font.
	pub fn parse(data: &'a [u8]) -> Result<Font<'a>, FontError> {
		let reader = Reader { data, table: "table directory" };
		let version = reader.u32(0)?;
		if version != 0x0001_0000 {
			return Err(FontError::Unsupported(format!("sfnt version {version:#010x}")));
		}
		let count = usize::from(reader.u16(4)?);
		let mut tables = BTreeMap::new();
		for index in 0..count {
			let record = 12 + index * 16;
			let name = reader.bytes(record, record + 4)?;
			let offset = reader.u32(record + 8)? as usize;
			let length = reader.u32(record + 12)? as usize;
			let table = reader.bytes(offset, offset + length)?;
			tables.insert([name[0], name[1], name[2], name[3]], table);
		}
		Ok(Font { tables })
	}

	fn table(&self, name: &'static str) -> Result<Reader<'a>, FontError> {
		let data = self.tables.get(&tag(name)).ok_or(FontError::MissingTable(name))?;
		Ok(Reader { data, table: name })
	}

	/// The glyph of every character the `cmap` maps (formats 4 and 12 of the Unicode subtables).
	fn character_map(&self) -> Result<BTreeMap<char, u16>, FontError> {
		let cmap = self.table("cmap")?;
		let count = usize::from(cmap.u16(2)?);
		let mut best: Option<(u16, usize)> = None;
		for index in 0..count {
			let record = 4 + index * 8;
			let platform = cmap.u16(record)?;
			let encoding = cmap.u16(record + 2)?;
			let offset = cmap.u32(record + 4)? as usize;
			let format = cmap.u16(offset)?;
			let unicode = platform == 0 || (platform == 3 && (encoding == 1 || encoding == 10));
			if unicode && (format == 4 || format == 12) && best.is_none_or(|(f, _)| format > f) {
				best = Some((format, offset));
			}
		}
		let (format, offset) =
			best.ok_or_else(|| FontError::Unsupported("no Unicode cmap".to_owned()))?;
		let mut map = BTreeMap::new();
		if format == 12 {
			let groups = cmap.u32(offset + 12)? as usize;
			for group in 0..groups {
				let at = offset + 16 + group * 12;
				let (start, end, glyph) = (cmap.u32(at)?, cmap.u32(at + 4)?, cmap.u32(at + 8)?);
				for code in start..=end {
					if let (Some(c), Ok(id)) =
						(char::from_u32(code), u16::try_from(glyph + code - start))
					{
						map.insert(c, id);
					}
				}
			}
			return Ok(map);
		}
		let segments = usize::from(cmap.u16(offset + 6)? / 2);
		let ends = offset + 14;
		let starts = ends + segments * 2 + 2;
		let deltas = starts + segments * 2;
		let range_offsets = deltas + segments * 2;
		for segment in 0..segments {
			let end = cmap.u16(ends + segment * 2)?;
			let start = cmap.u16(starts + segment * 2)?;
			let delta = cmap.u16(deltas + segment * 2)?;
			let range_offset_at = range_offsets + segment * 2;
			let range_offset = usize::from(cmap.u16(range_offset_at)?);
			for code in start..=end {
				if code == 0xFFFF {
					break;
				}
				let glyph = if range_offset == 0 {
					code.wrapping_add(delta)
				} else {
					let at = range_offset_at + range_offset + usize::from(code - start) * 2;
					match cmap.u16(at)? {
						0 => 0,
						glyph => glyph.wrapping_add(delta),
					}
				};
				if glyph != 0
					&& let Some(c) = char::from_u32(u32::from(code))
				{
					map.insert(c, glyph);
				}
			}
		}
		Ok(map)
	}

	/// The `glyf` data of glyph `id`.
	fn glyph(&self, id: u16) -> Result<&'a [u8], FontError> {
		let head = self.table("head")?;
		let loca = self.table("loca")?;
		let glyf = self.table("glyf")?;
		let index = usize::from(id);
		let (start, end) = if head.i16(50)? == 0 {
			(usize::from(loca.u16(index * 2)?) * 2, usize::from(loca.u16(index * 2 + 2)?) * 2)
		} else {
			(loca.u32(index * 4)? as usize, loca.u32(index * 4 + 4)? as usize)
		};
		if end < start {
			return Err(FontError::Truncated("loca"));
		}
		glyf.bytes(start, end)
	}

	/// The component glyphs of a composite glyph, with the offset of each glyph index.
	fn components(data: &[u8]) -> Result<Vec<(usize, u16)>, FontError> {
		let reader = Reader { data, table: "glyf" };
		let mut components = Vec::new();
		if data.len() < 10 || reader.i16(0)? >= 0 {
			return Ok(components);
		}
		let mut offset = 10;
		loop {
			let flags = reader.u16(offset)?;
			components.push((offset + 2, reader.u16(offset + 2)?));
			offset += 4 + component_arguments_length(flags);
			if flags & MORE_COMPONENTS == 0 {
				return Ok(components);
			}
		}
	}

	fn advance(&self, id: u16) -> Result<(u16, i16), FontError> {
		let hhea = self.table("hhea")?;
		let hmtx = self.table("hmtx")?;
		let metrics = usize::from(hhea.u16(34)?);
		let index = usize::from(id);
		if index < metrics {
			Ok((hmtx.u16(index * 4)?, hmtx.i16(index * 4 + 2)?))
		} else {
			let last = metrics.checked_sub(1).ok_or(FontError::Truncated("hhea"))?;
			Ok((hmtx.u16(last * 4)?, hmtx.i16(metrics * 4 + (index - metrics) * 2)?))
		}
	}

	/// The kerning pairs of the format 0 horizontal subtables of `kern`, by glyph pair.
	fn kerning(&self) -> Result<BTreeMap<(u16, u16), i16>, FontError> {
		let mut pairs = BTreeMap::new();
		let Ok(kern) = self.table("kern") else { return Ok(pairs) };
		if kern.u16(0)? != 0 {
			return Err(FontError::Unsupported("`kern` table version 1".to_owned()));
		}
		let count = usize::from(kern.u16(2)?);
		let mut offset = 4;
		for _ in 0..count {
			let length = usize::from(kern.u16(offset + 2)?);
			let coverage = kern.u16(offset + 4)?;
			// horizontal, not minimum, not cross-stream, format 0
			if coverage & 0x0007 == 0x0001 && coverage >> 8 == 0 {
				let pair_count = usize::from(kern.u16(offset + 6)?);
				for pair in 0..pair_count {
					let at = offset + 14 + pair * 6;
					let entry = (kern.u16(at)?, kern.u16(at + 2)?);
					let value = kern.i16(at + 4)?;
					*pairs.entry(entry).or_insert(0) += value;
				}
			}
			offset += length;
		}
		Ok(pairs)
	}

	/// Subsets the font to `chars`; every character must have a glyph.
	pub fn subset(&self, chars: &[char]) -> Result<Subset, FontError> {
		let cmap = self.character_map()?;
		let missing: Vec<char> = chars.iter().copied().filter(|c| !cmap.contains_key(c)).collect();
		if !missing.is_empty() {
			return Err(FontError::MissingGlyphs(missing));
		}
		let char_glyphs: BTreeMap<char, u16> = chars.iter().map(|c| (*c, cmap[c])).collect();
		// glyph closure: .notdef, the mapped glyphs and the components of composites
		let mut kept = std::collections::BTreeSet::new();
		let mut pending: Vec<u16> = char_glyphs.values().copied().collect();
		pending.push(0);
		while let Some(id) = pending.pop() {
			if !kept.insert(id) {
				continue;
			}
			for (_, component) in Font::components(self.glyph(id)?)? {
				if !kept.contains(&component) {
					pending.push(component);
				}
			}
		}
		let old_ids: Vec<u16> = kept.into_iter().collect();
		let new_id: BTreeMap<u16, u16> = old_ids
			.iter()
			.enumerate()
			.map(|(new, old)| (*old, u16::try_from(new).unwrap_or(u16::MAX)))
			.collect();
		let glyph_count = u16::try_from(old_ids.len())
			.map_err(|_| FontError::Unsupported("too many glyphs".to_owned()))?;

		let mut glyf = Vec::new();
		let mut loca = Vec::new();
		let mut hmtx = Vec::new();
		for old in &old_ids {
			loca.extend_from_slice(&(glyf.len() as u32).to_be_bytes());
			glyf.extend(strip_instructions(self.glyph(*old)?, &new_id)?);
			while glyf.len() % 4 != 0 {
				glyf.push(0);
			}
			let (advance, bearing) = self.advance(*old)?;
			hmtx.extend_from_slice(&advance.to_be_bytes());
			hmtx.extend_from_slice(&bearing.to_be_bytes());
		}
		loca.extend_from_slice(&(glyf.len() as u32).to_be_bytes());

		let mapped: Vec<(u16, u16)> = char_glyphs
			.iter()
			.filter_map(|(c, old)| Some((u16::try_from(u32::from(*c)).ok()?, new_id[old])))
			.collect();
		if mapped.len() != char_glyphs.len() {
			return Err(FontError::Unsupported("characters outside the BMP".to_owned()));
		}
		let cmap_table = write_cmap(&mapped);

		let old_kerning = self.kerning()?;
		let mut kern_pairs: Vec<(u16, u16, i16)> = old_kerning
			.iter()
			.filter_map(|((left, right), value)| {
				Some((*new_id.get(left)?, *new_id.get(right)?, *value))
			})
			.filter(|(_, _, value)| *value != 0)
			.collect();
		kern_pairs.sort();
		let kern_table = write_kern(&kern_pairs)?;

		let mut head = self.table("head")?.data.to_vec();
		head.get_mut(8..12).ok_or(FontError::Truncated("head"))?.fill(0);
		head.get_mut(50..52)
			.ok_or(FontError::Truncated("head"))?
			.copy_from_slice(&1u16.to_be_bytes());
		let mut hhea = self.table("hhea")?.data.to_vec();
		hhea.get_mut(34..36)
			.ok_or(FontError::Truncated("hhea"))?
			.copy_from_slice(&glyph_count.to_be_bytes());
		let mut maxp = self.table("maxp")?.data.to_vec();
		maxp.get_mut(4..6)
			.ok_or(FontError::Truncated("maxp"))?
			.copy_from_slice(&glyph_count.to_be_bytes());
		if maxp.len() >= 32 {
			// no hinting: one zone, no twilight points, storage, functions or instructions
			maxp[14..16].copy_from_slice(&1u16.to_be_bytes());
			maxp[16..24].fill(0);
			maxp[26..28].fill(0);
		}
		let first = mapped.first().map_or(0, |(code, _)| *code);
		let last = mapped.last().map_or(0, |(code, _)| *code);
		let mut os2 = self.table("OS/2")?.data.to_vec();
		os2.get_mut(64..66)
			.ok_or(FontError::Truncated("OS/2"))?
			.copy_from_slice(&first.to_be_bytes());
		os2.get_mut(66..68)
			.ok_or(FontError::Truncated("OS/2"))?
			.copy_from_slice(&last.to_be_bytes());
		let mut post = self.table("post")?.bytes(0, 32)?.to_vec();
		post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
		let name = self.table("name")?.data.to_vec();

		let tables: Vec<([u8; 4], Vec<u8>)> = vec![
			(tag("OS/2"), os2),
			(tag("cmap"), cmap_table),
			(tag("glyf"), glyf),
			(tag("head"), head),
			(tag("hhea"), hhea),
			(tag("hmtx"), hmtx),
			(tag("kern"), kern_table),
			(tag("loca"), loca),
			(tag("maxp"), maxp),
			(tag("name"), name),
			(tag("post"), post),
		];
		let font = write_font(tables);

		let head = self.table("head")?;
		let hhea = self.table("hhea")?;
		let os2 = self.table("OS/2")?;
		// OS/2 before version 2 has no heights: take the tops of `H` and `x`
		let top = |c: char| -> Result<i16, FontError> {
			let glyph = cmap.get(&c).map_or(Ok(&[][..]), |id| self.glyph(*id))?;
			Reader { data: glyph, table: "glyf" }.i16(8)
		};
		let (cap_height, x_height) =
			if os2.u16(0)? >= 2 { (os2.i16(88)?, os2.i16(86)?) } else { (top('H')?, top('x')?) };
		let advances: Vec<(char, u16)> = char_glyphs
			.iter()
			.map(|(c, old)| Ok((*c, self.advance(*old)?.0)))
			.collect::<Result<_, FontError>>()?;
		let mut kerning = Vec::new();
		for (left, left_glyph) in &char_glyphs {
			for (right, right_glyph) in &char_glyphs {
				if let Some(value) = old_kerning.get(&(*left_glyph, *right_glyph))
					&& *value != 0
				{
					kerning.push((*left, *right, *value));
				}
			}
		}
		let metrics = SubsetMetrics {
			units_per_em: head.u16(18)?,
			ascender: hhea.i16(4)?,
			descender: hhea.i16(6)?,
			line_gap: hhea.i16(8)?,
			cap_height,
			x_height,
			missing_advance: self.advance(0)?.0,
			advances,
			kerning,
		};
		Ok(Subset { font, metrics })
	}
}

const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
const WE_HAVE_A_SCALE: u16 = 0x0008;
const MORE_COMPONENTS: u16 = 0x0020;
const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
const WE_HAVE_INSTRUCTIONS: u16 = 0x0100;

/// Bytes after the glyph index of a component: arguments and transform.
fn component_arguments_length(flags: u16) -> usize {
	let arguments = if flags & ARG_1_AND_2_ARE_WORDS != 0 { 4 } else { 2 };
	let transform = if flags & WE_HAVE_A_SCALE != 0 {
		2
	} else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
		4
	} else if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
		8
	} else {
		0
	};
	arguments + transform
}

/// Copies a glyph without its hinting instructions; component indices are renumbered.
fn strip_instructions(data: &[u8], new_id: &BTreeMap<u16, u16>) -> Result<Vec<u8>, FontError> {
	if data.is_empty() {
		return Ok(Vec::new());
	}
	let reader = Reader { data, table: "glyf" };
	let contours = reader.i16(0)?;
	if contours >= 0 {
		let instructions_at = 10 + usize::from(contours as u16) * 2;
		let length = usize::from(reader.u16(instructions_at)?);
		let mut glyph = reader.bytes(0, instructions_at)?.to_vec();
		glyph.extend_from_slice(&[0, 0]);
		let outline = instructions_at + 2 + length;
		let end = simple_glyph_end(&reader, contours as u16, outline)?;
		glyph.extend_from_slice(reader.bytes(outline, end)?);
		return Ok(glyph);
	}
	let mut glyph = reader.bytes(0, 10)?.to_vec();
	let mut offset = 10;
	loop {
		let flags = reader.u16(offset)?;
		let old = reader.u16(offset + 2)?;
		let id = *new_id.get(&old).ok_or(FontError::Truncated("glyf"))?;
		glyph.extend_from_slice(&(flags & !WE_HAVE_INSTRUCTIONS).to_be_bytes());
		glyph.extend_from_slice(&id.to_be_bytes());
		let length = component_arguments_length(flags);
		glyph.extend_from_slice(reader.bytes(offset + 4, offset + 4 + length)?);
		offset += 4 + length;
		if flags & MORE_COMPONENTS == 0 {
			return Ok(glyph);
		}
	}
}

/// The end of the outline of a simple glyph whose flags start at `flags_at`, without the padding
/// the source font may have after it.
fn simple_glyph_end(
	reader: &Reader<'_>,
	contours: u16,
	flags_at: usize,
) -> Result<usize, FontError> {
	const X_SHORT: u8 = 0x02;
	const Y_SHORT: u8 = 0x04;
	const REPEAT: u8 = 0x08;
	const X_SAME_OR_POSITIVE: u8 = 0x10;
	const Y_SAME_OR_POSITIVE: u8 = 0x20;
	if contours == 0 {
		return Ok(flags_at);
	}
	let last_end_point = reader.u16(10 + usize::from(contours - 1) * 2)?;
	let points = usize::from(last_end_point) + 1;
	let byte =
		|offset: usize| -> Result<u8, FontError> { Ok(reader.bytes(offset, offset + 1)?[0]) };
	let mut offset = flags_at;
	let mut coordinates = 0;
	let mut seen = 0;
	while seen < points {
		let flag = byte(offset)?;
		offset += 1;
		let mut count = 1;
		if flag & REPEAT != 0 {
			count += usize::from(byte(offset)?);
			offset += 1;
		}
		let size = |short: u8, same: u8| {
			if flag & short != 0 {
				1
			} else if flag & same != 0 {
				0
			} else {
				2
			}
		};
		coordinates +=
			(size(X_SHORT, X_SAME_OR_POSITIVE) + size(Y_SHORT, Y_SAME_OR_POSITIVE)) * count;
		seen += count;
	}
	let end = offset + coordinates;
	reader.bytes(flags_at, end)?;
	Ok(end)
}

/// `searchRange`, `entrySelector` and `rangeShift` of a binary search table of `count` entries
/// of `size` bytes.
fn search_fields(count: u16, size: u16) -> [u16; 3] {
	let mut power = 1u16;
	let mut selector = 0u16;
	while power.saturating_mul(2) <= count {
		power *= 2;
		selector += 1;
	}
	let range = power.saturating_mul(size);
	[range, selector, count.saturating_mul(size).saturating_sub(range)]
}

/// A `cmap` with one format 4 subtable for platforms (0, 3) and (3, 1); `mapped` is sorted by
/// code. Segments are runs of consecutive codes with consecutive glyphs.
fn write_cmap(mapped: &[(u16, u16)]) -> Vec<u8> {
	let mut segments: Vec<(u16, u16, u16)> = Vec::new(); // start, end, delta
	for (code, glyph) in mapped {
		let delta = glyph.wrapping_sub(*code);
		match segments.last_mut() {
			Some((_, end, last_delta)) if *end + 1 == *code && *last_delta == delta => *end = *code,
			_ => segments.push((*code, *code, delta)),
		}
	}
	segments.push((0xFFFF, 0xFFFF, 1));
	let count = segments.len() as u16;
	let mut table = Vec::new();
	let push = |table: &mut Vec<u8>, value: u16| table.extend_from_slice(&value.to_be_bytes());
	let length = 16 + segments.len() * 8;
	push(&mut table, 4);
	push(&mut table, length as u16);
	push(&mut table, 0); // language
	push(&mut table, count * 2);
	let [range, selector, shift] = search_fields(count, 2);
	push(&mut table, range);
	push(&mut table, selector);
	push(&mut table, shift);
	for (_, end, _) in &segments {
		push(&mut table, *end);
	}
	push(&mut table, 0); // reservedPad
	for (start, _, _) in &segments {
		push(&mut table, *start);
	}
	for (_, _, delta) in &segments {
		push(&mut table, *delta);
	}
	for _ in &segments {
		push(&mut table, 0);
	}
	let mut cmap = Vec::new();
	push(&mut cmap, 0); // version
	push(&mut cmap, 2);
	for (platform, encoding) in [(0u16, 3u16), (3, 1)] {
		push(&mut cmap, platform);
		push(&mut cmap, encoding);
		cmap.extend_from_slice(&20u32.to_be_bytes());
	}
	cmap.extend(table);
	cmap
}

/// A version 0 `kern` table with one format 0 subtable; `pairs` is sorted.
fn write_kern(pairs: &[(u16, u16, i16)]) -> Result<Vec<u8>, FontError> {
	let count = u16::try_from(pairs.len())
		.map_err(|_| FontError::Unsupported("too many kerning pairs".to_owned()))?;
	let length = u16::try_from(14 + pairs.len() * 6)
		.map_err(|_| FontError::Unsupported("too many kerning pairs".to_owned()))?;
	let mut table = Vec::new();
	let push = |table: &mut Vec<u8>, value: u16| table.extend_from_slice(&value.to_be_bytes());
	push(&mut table, 0); // version
	push(&mut table, 1); // subtables
	push(&mut table, 0); // subtable version
	push(&mut table, length);
	push(&mut table, 0x0001); // horizontal, format 0
	push(&mut table, count);
	for value in search_fields(count, 6) {
		push(&mut table, value);
	}
	for (left, right, value) in pairs {
		push(&mut table, *left);
		push(&mut table, *right);
		push(&mut table, *value as u16);
	}
	Ok(table)
}

fn checksum(data: &[u8]) -> u32 {
	data.chunks(4).fold(0u32, |sum, chunk| {
		let mut word = [0u8; 4];
		word[..chunk.len()].copy_from_slice(chunk);
		sum.wrapping_add(u32::from_be_bytes(word))
	})
}

/// Writes the font file: table directory sorted by tag, 4-byte aligned tables, checksums and the
/// `head` checksum adjustment.
fn write_font(tables: Vec<([u8; 4], Vec<u8>)>) -> Vec<u8> {
	let count = tables.len() as u16;
	let mut font = Vec::new();
	font.extend_from_slice(&0x0001_0000u32.to_be_bytes());
	font.extend_from_slice(&count.to_be_bytes());
	for value in search_fields(count, 16) {
		font.extend_from_slice(&value.to_be_bytes());
	}
	let mut offset = 12 + tables.len() * 16;
	let mut head_offset = None;
	for (name, data) in &tables {
		font.extend_from_slice(name);
		font.extend_from_slice(&checksum(data).to_be_bytes());
		font.extend_from_slice(&(offset as u32).to_be_bytes());
		font.extend_from_slice(&(data.len() as u32).to_be_bytes());
		if name == b"head" {
			head_offset = Some(offset);
		}
		offset += data.len().div_ceil(4) * 4;
	}
	for (_, data) in &tables {
		font.extend_from_slice(data);
		while font.len() % 4 != 0 {
			font.push(0);
		}
	}
	if let Some(head) = head_offset {
		let adjustment = 0xB1B0_AFBAu32.wrapping_sub(checksum(&font));
		font[head + 8..head + 12].copy_from_slice(&adjustment.to_be_bytes());
	}
	font
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn search_fields_follow_the_spec() {
		assert_eq!(search_fields(11, 16), [128, 3, 48]);
		assert_eq!(search_fields(1, 6), [6, 0, 0]);
	}

	#[test]
	fn cmap_segments_round_trip() {
		let mapped = [(0x41, 3), (0x42, 4), (0x43, 9), (0x3B1, 10)];
		let cmap = write_cmap(&mapped);
		let mut data = vec![0u8; 0];
		data.extend_from_slice(&cmap);
		let font = Font { tables: BTreeMap::from([(tag("cmap"), data.as_slice())]) };
		let map = font.character_map().unwrap();
		let pairs: Vec<(u32, u16)> = map.iter().map(|(c, g)| (u32::from(*c), *g)).collect();
		assert_eq!(pairs, [(0x41, 3), (0x42, 4), (0x43, 9), (0x3B1, 10)]);
	}
}
