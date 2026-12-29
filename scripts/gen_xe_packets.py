#!/usr/bin/env python3
"""Deterministic Rust packet encoder generator from MIT Mesa GenXML subsets.

Reads each `crates/xedeek-gpu/genxml/*_min.xml` in `TARGETS` using Python's standard
library only (`xml.etree.ElementTree`) and emits strongly typed, zero-`unsafe` Rust
packet structs and bit-masked encoders into `crates/xedeek-gpu/src/xe_direct/`.

Use `--check` in CI to verify every checked-in generated file is strictly up to date.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Target:
    xml: Path  # repo-relative GenXML subset
    out: Path  # repo-relative generated Rust module
    mesa_file: str  # upstream Mesa `src/intel/genxml/` file the subset is flattened from
    platform: str


TARGETS = (
    Target(
        xml=Path("crates/xedeek-gpu/genxml/gen125_min.xml"),
        out=Path("crates/xedeek-gpu/src/xe_direct/packets_gen.rs"),
        mesa_file="gen125.xml",
        platform="GFX125 / DG2 / Arc Alchemist",
    ),
    Target(
        xml=Path("crates/xedeek-gpu/genxml/gen20_min.xml"),
        out=Path("crates/xedeek-gpu/src/xe_direct/packets_gen20.rs"),
        mesa_file="xe2.xml",
        platform="XE2 / BMG / Arc Battlemage",
    ),
)


@dataclass(frozen=True)
class EnumValue:
    name: str
    value: int


@dataclass(frozen=True)
class XmlEnum:
    name: str
    prefix: str | None
    values: tuple[EnumValue, ...]


@dataclass(frozen=True)
class XmlField:
    xml_name: str
    rust_name: str
    dword: int
    start_bit: int
    end_bit: int
    field_type: str
    default: int | None
    prefix: str | None
    nonzero: bool
    values: tuple[EnumValue, ...]

    @property
    def bit_start(self) -> int:
        return self.dword * 32 + self.start_bit

    @property
    def bit_end(self) -> int:
        return self.dword * 32 + self.end_bit

    @property
    def width(self) -> int:
        return self.end_bit - self.start_bit + 1


@dataclass(frozen=True)
class XmlGroup:
    count: int
    dword: int
    size_bits: int
    fields: tuple[XmlField, ...]


@dataclass(frozen=True)
class XmlContainer:
    kind: str  # "struct" or "instruction"
    xml_name: str
    rust_name: str
    length: int | None
    bias: int | None
    engine: str | None
    fields: tuple[XmlField, ...]
    groups: tuple[XmlGroup, ...] = field(default_factory=tuple)


def _parse_int(raw: str) -> int:
    return int(raw.strip(), 0)


def to_pascal_case(name: str) -> str:
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", name.strip()) if t]
    out = "".join(t[0].upper() + t[1:].lower() for t in tokens)
    if out and out[0].isdigit():
        out = "Cmd" + out
    return out


def to_snake_case(name: str) -> str:
    cleaned = name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned)
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1_\2", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_").lower()
    if cleaned and cleaned[0].isdigit():
        cleaned = "cmd_" + cleaned
    if cleaned in {"type", "match", "mod", "ref", "in", "loop", "move", "use", "fn", "struct"}:
        cleaned += "_"
    return cleaned


def to_upper_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").upper()
    if cleaned and cleaned[0].isdigit():
        cleaned = "V_" + cleaned
    return cleaned


def _parse_field(elem: ET.Element, enum_names: set[str]) -> XmlField:
    xml_name = elem.attrib["name"].strip()
    field_type = elem.attrib["type"].strip()
    # Fields typed by a top-level `<enum>` (e.g. XE2 `PREF_SLM_ALLOCATION_SIZE`) are plain uints.
    if field_type in enum_names:
        field_type = "uint"
    dword = int(elem.attrib["dword"])
    end_str, start_str = elem.attrib["bits"].split(":")
    end_bit = int(end_str)
    start_bit = int(start_str)
    if start_bit > end_bit:
        msg = f"Invalid bit range {end_bit}:{start_bit} on field {xml_name!r}"
        raise ValueError(msg)
    default = _parse_int(elem.attrib["default"]) if "default" in elem.attrib else None
    values = tuple(
        EnumValue(name=v.attrib["name"].strip(), value=_parse_int(v.attrib["value"]))
        for v in elem.findall("value")
    )
    return XmlField(
        xml_name=xml_name,
        rust_name=to_snake_case(xml_name),
        dword=dword,
        start_bit=start_bit,
        end_bit=end_bit,
        field_type=field_type,
        default=default,
        prefix=elem.attrib.get("prefix"),
        nonzero=elem.attrib.get("nonzero", "false").lower() == "true",
        values=values,
    )


def parse_genxml(xml_path: Path) -> tuple[list[XmlEnum], list[XmlContainer], list[XmlContainer]]:
    root = ET.parse(xml_path).getroot()
    enum_names = {e.attrib["name"].strip() for e in root.findall("enum")}
    enums: list[XmlEnum] = []
    structs: list[XmlContainer] = []
    instructions: list[XmlContainer] = []

    for child in root:
        if child.tag == "enum":
            values = tuple(
                EnumValue(name=v.attrib["name"].strip(), value=_parse_int(v.attrib["value"]))
                for v in child.findall("value")
            )
            enums.append(
                XmlEnum(
                    name=child.attrib["name"].strip(),
                    prefix=child.attrib.get("prefix"),
                    values=values,
                )
            )
        elif child.tag in ("struct", "instruction"):
            fields: list[XmlField] = []
            groups: list[XmlGroup] = []
            for sub in child:
                if sub.tag == "field":
                    fields.append(_parse_field(sub, enum_names))
                elif sub.tag == "group":
                    g_fields = tuple(_parse_field(f, enum_names) for f in sub.findall("field"))
                    groups.append(
                        XmlGroup(
                            count=int(sub.attrib["count"]),
                            dword=int(sub.attrib["dword"]),
                            size_bits=int(sub.attrib["size"]),
                            fields=g_fields,
                        )
                    )
            container = XmlContainer(
                kind=child.tag,
                xml_name=child.attrib["name"].strip(),
                rust_name=to_pascal_case(child.attrib["name"]),
                length=int(child.attrib["length"]) if "length" in child.attrib else None,
                bias=int(child.attrib["bias"]) if "bias" in child.attrib else None,
                engine=child.attrib.get("engine"),
                fields=tuple(fields),
                groups=tuple(groups),
            )
            if child.tag == "struct":
                structs.append(container)
            else:
                instructions.append(container)

    return enums, structs, instructions


def _rust_type_for_field(f: XmlField, struct_names: dict[str, str]) -> str:
    if f.field_type == "bool":
        return "bool"
    if f.field_type == "int":
        return "i32"
    if f.field_type == "address":
        return "u64"
    if f.field_type == "offset":
        return "u32" if f.end_bit < 32 else "u64"
    if f.field_type == "uint":
        return "u32" if f.width <= 32 else "u64"
    if f.field_type in struct_names:
        return struct_names[f.field_type]
    msg = f"Unsupported GenXML field type {f.field_type!r} on field {f.xml_name!r}"
    raise ValueError(msg)


def _default_expr_for_field(f: XmlField, struct_names: dict[str, str]) -> str:
    if f.field_type == "bool":
        return "true" if f.default else "false"
    if f.field_type in struct_names:
        return f"{struct_names[f.field_type]}::default()"
    val = f.default if f.default is not None else 0
    return str(val)


def _container_max_dwords(c: XmlContainer, struct_lengths: dict[str, int]) -> int:
    max_dw = c.length or 0
    for f in c.fields:
        if f.field_type in struct_lengths:
            end_dw = f.dword + struct_lengths[f.field_type]
        else:
            end_dw = (f.bit_end // 32) + 1
        max_dw = max(max_dw, end_dw)
    for g in c.groups:
        if g.count > 0:
            end_dw = g.dword + (g.count * g.size_bits) // 32
            max_dw = max(max_dw, end_dw)
    return max(max_dw, 1)


def _const_name_for_value(f: XmlField, val: EnumValue) -> str:
    if f.prefix:
        return to_upper_ident(f"{f.prefix}_{val.name}")
    return to_upper_ident(f"{f.rust_name}_{val.name}")


def _fmt_call(
    fn: str, args: list[str], indent: str, prefix: str = "", suffix: str = ""
) -> list[str]:
    joined = ", ".join(args)
    single_call = f"{fn}({joined})"
    single_line = f"{indent}{prefix}{single_call}{suffix}"
    if len(joined) <= 60 and len(single_line) <= 100:
        return [single_line]
    inner = indent + "    "
    out = [f"{indent}{prefix}{fn}("]
    for arg in args:
        out.append(f"{inner}{arg},")
    out.append(f"{indent}){suffix}")
    return out


def _emit_field_pack_lines(
    f: XmlField,
    expr_prefix: str,
    base_dword: int,
    struct_lengths: dict[str, int],
    indent: str,
) -> list[str]:
    dw = base_dword + f.dword
    if f.field_type in struct_lengths:
        sub_len = struct_lengths[f.field_type]
        if f.start_bit == 0 and sub_len >= 1:
            if sub_len == 1:
                return [f"{indent}dw[{dw}] |= {expr_prefix}.encode()[0];"]
            return [f"{indent}dw[{dw}..{dw + sub_len}].copy_from_slice(&{expr_prefix}.encode());"]
        msg = f"Embedded struct {f.field_type} at non-zero bit offset {f.start_bit} unsupported"
        raise ValueError(msg)

    if f.field_type == "bool":
        fn, args = "pack_bool", [expr_prefix, str(f.start_bit)]
    elif f.field_type == "int":
        fn, args = "pack_sint", [expr_prefix, str(f.start_bit), str(f.end_bit)]
    elif f.field_type == "offset":
        fn, args = "pack_offset", [f"u64::from({expr_prefix})", str(f.start_bit), str(f.end_bit)]
    elif f.field_type == "address":
        fn, args = "pack_address", [expr_prefix, str(f.start_bit), str(f.end_bit)]
    elif f.field_type == "uint":
        arg = expr_prefix if f.width > 32 else f"u64::from({expr_prefix})"
        fn, args = "pack_uint", [arg, str(f.start_bit), str(f.end_bit)]
    else:
        msg = f"Unsupported field type {f.field_type!r}"
        raise ValueError(msg)

    if f.end_bit < 32:
        return _fmt_call(fn, args, indent, prefix=f"dw[{dw}] |= ", suffix=" as u32;")
    val_expr = f"{fn}({', '.join(args)})"
    return _fmt_call("or_qword", ["&mut dw", str(dw), val_expr], indent, suffix=";")


def _emit_container(
    c: XmlContainer,
    struct_names: dict[str, str],
    struct_lengths: dict[str, int],
    mesa_file: str,
) -> list[str]:
    lines: list[str] = []
    fixed_groups = [g for g in c.groups if g.count > 0]
    var_groups = [g for g in c.groups if g.count == 0]
    max_dw = _container_max_dwords(c, struct_lengths)
    nominal_dw = c.length if c.length is not None else max_dw

    all_zero_defaults = all((f.default in (None, 0)) for f in c.fields) and all(
        (gf.default in (None, 0)) for g in fixed_groups for gf in g.fields
    )

    doc_kind = "Hardware struct" if c.kind == "struct" else "Hardware command"
    engine_note = f" (engine: `{c.engine}`)" if c.engine else ""
    lines.append(f"/// {doc_kind} `{c.xml_name}` from Mesa `{mesa_file}`{engine_note}.")
    if all_zero_defaults:
        lines.append("#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]")
    else:
        lines.append("#[derive(Debug, Clone, Copy, PartialEq, Eq)]")
    lines.append(f"pub(crate) struct {c.rust_name} {{")

    for f in c.fields:
        rty = _rust_type_for_field(f, struct_names)
        lines.append(f"    pub(crate) {f.rust_name}: {rty},")

    for g in fixed_groups:
        if len(g.fields) != 1 or g.size_bits != 32:
            msg = f"Unsupported fixed group in {c.xml_name}"
            raise ValueError(msg)
        gf = g.fields[0]
        rty = _rust_type_for_field(gf, struct_names)
        lines.append(f"    pub(crate) {gf.rust_name}: [{rty}; {g.count}],")

    lines.append("}")
    lines.append("")

    if not all_zero_defaults:
        # Default impl with non-zero XML defaults
        lines.append(f"impl Default for {c.rust_name} {{")
        lines.append("    fn default() -> Self {")
        lines.append("        Self {")
        for f in c.fields:
            default_expr = _default_expr_for_field(f, struct_names)
            lines.append(f"            {f.rust_name}: {default_expr},")
        for g in fixed_groups:
            gf = g.fields[0]
            default_expr = _default_expr_for_field(gf, struct_names)
            lines.append(f"            {gf.rust_name}: [{default_expr}; {g.count}],")
        lines.append("        }")
        lines.append("    }")
        lines.append("}")
        lines.append("")

    # Inherent impl: constants + encode + emit
    lines.append(f"impl {c.rust_name} {{")
    if c.length is not None:
        lines.append(f"    /// Nominal packet length in 32-bit DWords (`{c.xml_name}`).")
        lines.append(f"    pub(crate) const LENGTH_DWORDS: usize = {nominal_dw};")
    else:
        lines.append(f"    /// Fixed header length in 32-bit DWords (`{c.xml_name}`).")
        lines.append(f"    pub(crate) const HEADER_DWORDS: usize = {max_dw};")
    if max_dw > nominal_dw:
        lines.append(
            "    /// Maximum packet length in 32-bit DWords (including 64-bit tail field)."
        )
        lines.append(f"    pub(crate) const MAX_LENGTH_DWORDS: usize = {max_dw};")
    if c.bias is not None:
        lines.append("    /// Hardware `DWord Length` bias (`total_dwords - LENGTH_BIAS`).")
        lines.append(f"    pub(crate) const LENGTH_BIAS: u32 = {c.bias};")

    # Emit named field value constants (deduplicated)
    seen_consts: dict[str, int] = {}
    for f in c.fields:
        for val in f.values:
            cname = _const_name_for_value(f, val)
            if cname in seen_consts:
                if seen_consts[cname] != val.value:
                    msg = f"Constant collision {cname} in {c.rust_name}"
                    raise ValueError(msg)
                continue
            seen_consts[cname] = val.value
            lines.append(f"    pub(crate) const {cname}: u32 = {val.value};")

    # Fixed / header encode method
    if c.length is None and var_groups:
        # Variable-length command with 1-DWord header + trailing group (e.g. MI_MATH)
        vg = var_groups[0]
        if len(vg.fields) != 1 or vg.size_bits != 32:
            msg = f"Unsupported variable group in {c.xml_name}"
            raise ValueError(msg)
        vf = vg.fields[0]
        elem_ty = _rust_type_for_field(vf, struct_names)
        bias = c.bias if c.bias is not None else 2
        lines.append("")
        lines.append("    /// Encode the header DWord for `trailing_count` trailing group entries.")
        lines.append("    #[must_use]")
        lines.append("    pub(crate) fn encode_header(&self, trailing_count: usize) -> u32 {")
        lines.append("        let mut cmd = *self;")
        lines.append("        let total_dw = Self::HEADER_DWORDS + trailing_count;")
        lines.append(f"        cmd.dword_length = (total_dw as u32).saturating_sub({bias});")
        lines.append("        let mut dw = [0u32; 1];")
        for f in c.fields:
            lines.extend(
                _emit_field_pack_lines(f, f"cmd.{f.rust_name}", 0, struct_lengths, "        ")
            )
        lines.append("        dw[0]")
        lines.append("    }")
        lines.append("")
        lines.append("    /// Append the header and all trailing entries into `out`.")
        lines.append(
            f"    pub(crate) fn emit(&self, trailing: &[{elem_ty}], out: &mut Vec<u32>) {{"
        )
        lines.append("        out.push(self.encode_header(trailing.len()));")
        lines.append("        for item in trailing {")
        if vf.field_type in struct_lengths:
            lines.append("            out.extend_from_slice(&item.encode());")
        else:
            lines.append("            out.push(*item);")
        lines.append("        }")
        lines.append("    }")
    else:
        lines.append("")
        lines.append(f"    /// Encode `{c.xml_name}` into `{max_dw}` little-endian 32-bit DWords.")
        lines.append("    #[must_use]")
        lines.append(f"    pub(crate) fn encode(&self) -> [u32; {max_dw}] {{")
        lines.append(f"        let mut dw = [0u32; {max_dw}];")
        for f in c.fields:
            lines.extend(
                _emit_field_pack_lines(f, f"self.{f.rust_name}", 0, struct_lengths, "        ")
            )
        for g in fixed_groups:
            gf = g.fields[0]
            lines.append(f"        for (i, val) in self.{gf.rust_name}.iter().enumerate() {{")
            lines.append(f"            dw[{g.dword} + i] = *val;")
            lines.append("        }")
        lines.append("        dw")
        lines.append("    }")
        lines.append("")
        lines.append(f"    /// Append the encoded `{c.xml_name}` DWords into `out`.")
        lines.append("    pub(crate) fn emit(&self, out: &mut Vec<u32>) {")
        if (
            max_dw > nominal_dw
            and c.bias is not None
            and any(f.rust_name == "dword_length" for f in c.fields)
        ):
            lines.append("        let encoded = self.encode();")
            lines.append(
                "        let count = ((self.dword_length as usize) + (Self::LENGTH_BIAS as usize))"
            )
            lines.append("            .clamp(Self::LENGTH_DWORDS, Self::MAX_LENGTH_DWORDS);")
            lines.append("        out.extend_from_slice(&encoded[..count]);")
        else:
            lines.append("        out.extend_from_slice(&self.encode());")
        lines.append("    }")

        # Optional variable-length trailing group on fixed-header commands (e.g. MI_LOAD_REGISTER_IMM)
        if var_groups:
            vg = var_groups[0]
            if len(vg.fields) == 2 and vg.size_bits == 64:
                f0, f1 = vg.fields
                t0 = _rust_type_for_field(f0, struct_names)
                t1 = _rust_type_for_field(f1, struct_names)
                bias = c.bias if c.bias is not None else 2
                lines.append("")
                lines.append(
                    "    /// Append this command followed by `extra_pairs` trailing `(offset, data)` entries."
                )
                lines.append(
                    f"    pub(crate) fn emit_with_extra_pairs(&self, extra_pairs: &[({t0}, {t1})], out: &mut Vec<u32>) {{"
                )
                lines.append("        let mut cmd = *self;")
                lines.append("        let total_dw = Self::LENGTH_DWORDS + extra_pairs.len() * 2;")
                lines.append(
                    f"        cmd.dword_length = (total_dw as u32).saturating_sub({bias});"
                )
                lines.append("        out.extend_from_slice(&cmd.encode());")
                lines.append("        for &(a, b) in extra_pairs {")
                lines.append("            let mut dw = [0u32; 2];")
                lines.extend(_emit_field_pack_lines(f0, "a", 0, struct_lengths, "            "))
                lines.extend(_emit_field_pack_lines(f1, "b", 0, struct_lengths, "            "))
                lines.append("            out.extend_from_slice(&dw);")
                lines.append("        }")
                lines.append("    }")

    lines.append("}")
    lines.append("")
    return lines


def generate_rust(target: Target) -> str:
    enums, structs, instructions = parse_genxml(REPO_ROOT / target.xml)
    struct_names = {s.xml_name: s.rust_name for s in structs}
    struct_lengths: dict[str, int] = {}
    for s in structs:
        struct_lengths[s.xml_name] = _container_max_dwords(s, struct_lengths)

    out: list[str] = [
        f"// @generated by scripts/gen_xe_packets.py from {target.xml.as_posix()} — DO NOT EDIT.",
        f"// Source: MIT-licensed upstream Mesa `src/intel/genxml/{target.mesa_file}` ({target.platform}).",
        "",
        "#![forbid(unsafe_code)]",
        "#![allow(",
        "    clippy::struct_excessive_bools,",
        "    clippy::too_many_lines,",
        "    clippy::cast_possible_truncation,",
        "    clippy::cast_sign_loss,",
        "    clippy::unreadable_literal,",
        "    dead_code,",
        f'    reason = "Generated from MIT Mesa {target.mesa_file} hardware packet definitions"',
        ")]",
        "",
        "#[inline]",
        "const fn field_mask(width: u32) -> u64 {",
        "    if width >= 64 {",
        "        u64::MAX",
        "    } else {",
        "        (1u64 << width) - 1",
        "    }",
        "}",
        "",
        "#[inline]",
        "fn pack_uint(value: u64, start: u32, end: u32) -> u64 {",
        "    let mask = field_mask(end - start + 1);",
        "    debug_assert!(",
        "        value <= mask,",
        '        "uint field value 0x{value:x} exceeds {}-bit mask 0x{mask:x}",',
        "        end - start + 1",
        "    );",
        "    (value & mask) << start",
        "}",
        "",
        "#[inline]",
        "fn pack_sint(value: i32, start: u32, end: u32) -> u64 {",
        "    let width = end - start + 1;",
        "    let mask = field_mask(width);",
        "    if width < 32 {",
        "        let min = -(1i64 << (width - 1));",
        "        let max = (1i64 << (width - 1)) - 1;",
        "        debug_assert!(",
        "            i64::from(value) >= min && i64::from(value) <= max,",
        '            "sint field value {value} outside [{min}, {max}]"',
        "        );",
        "    }",
        "    ((i64::from(value) as u64) & mask) << start",
        "}",
        "",
        "#[inline]",
        "const fn pack_bool(value: bool, bit: u32) -> u64 {",
        "    (value as u64) << bit",
        "}",
        "",
        "#[inline]",
        "fn pack_offset(value: u64, start: u32, end: u32) -> u64 {",
        "    let mask = field_mask(end - start + 1) << start;",
        "    debug_assert_eq!(",
        "        value & !mask,",
        "        0,",
        '        "offset 0x{value:x} violates alignment/range mask 0x{mask:x} (bits {end}:{start})"',
        "    );",
        "    value & mask",
        "}",
        "",
        "#[inline]",
        "fn pack_address(value: u64, start: u32, end: u32) -> u64 {",
        "    let align_mask = if start == 0 { 0 } else { (1u64 << start) - 1 };",
        "    debug_assert_eq!(",
        "        value & align_mask,",
        "        0,",
        '        "address 0x{value:x} not aligned to bit {start}"',
        "    );",
        "    let mask = field_mask(end - start + 1) << start;",
        "    value & mask",
        "}",
        "",
        "#[inline]",
        "fn or_qword(dw: &mut [u32], index: usize, value: u64) {",
        "    dw[index] |= value as u32;",
        "    dw[index + 1] |= (value >> 32) as u32;",
        "}",
        "",
    ]

    for en in enums:
        mod_name = to_snake_case(en.name)
        out.append(f"/// Hardware enum `{en.name}` from Mesa `{target.mesa_file}`.")
        out.append(f"pub(crate) mod {mod_name} {{")
        for val in en.values:
            cname = (
                f"{to_upper_ident(en.prefix)}_{to_upper_ident(val.name)}"
                if en.prefix
                else to_upper_ident(val.name)
            )
            out.append(f"    pub(crate) const {cname}: u32 = {val.value};")
        out.append("}")
        out.append("")

    for s in structs:
        out.extend(_emit_container(s, struct_names, struct_lengths, target.mesa_file))

    for inst in instructions:
        out.extend(_emit_container(inst, struct_names, struct_lengths, target.mesa_file))

    return "\n".join(out).rstrip() + "\n"


def sync_target(target: Target, *, check: bool) -> bool:
    """Write (or with `check`, verify) one generated module; returns `False` on drift."""
    generated = generate_rust(target)
    out = REPO_ROOT / target.out

    if check:
        if not out.exists():
            sys.stderr.write(f"FAIL [xe-genxml]: missing generated file {target.out}\n")
            return False
        if out.read_text(encoding="utf-8") != generated:
            sys.stderr.write(
                f"FAIL [xe-genxml]: {target.out} is out of date with {target.xml}. "
                "Run `python3 scripts/gen_xe_packets.py` to regenerate.\n"
            )
            return False
        print(f"OK [xe-genxml]: {target.out} matches {target.xml}.")
        return True

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(generated, encoding="utf-8")
    print(f"Wrote {target.out} ({len(generated.splitlines())} lines) from {target.xml}.")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Rust Xe packet encoders from MIT Mesa GenXML subsets."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify every generated file matches freshly generated Rust without writing.",
    )
    args = parser.parse_args(argv)
    # Sync every target (no short-circuit) so one run reports all drift.
    results = [sync_target(t, check=args.check) for t in TARGETS]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
