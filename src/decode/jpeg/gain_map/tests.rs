use super::*;

/// An MPF index with `entries` of (size, offset), in either byte order, laid
/// out as the fixture script writes it.
fn mpf(little_endian: bool, entries: &[(u32, u32)]) -> Vec<u8> {
    let u16_bytes = |value: u16| {
        if little_endian {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        }
    };
    let u32_bytes = |value: u32| {
        if little_endian {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        }
    };
    let entries_length = u32::try_from(entries.len() * MP_ENTRY_BYTES).unwrap();
    let mut bytes = if little_endian {
        b"II*\0".to_vec()
    } else {
        b"MM\0*".to_vec()
    };
    bytes.extend(u32_bytes(8));
    // Two fields, the MPF version and the entries, then the offset of the
    // next IFD, so the entries start at byte 38.
    bytes.extend(u16_bytes(2));
    bytes.extend(u16_bytes(0xb000));
    bytes.extend(u16_bytes(7));
    bytes.extend(u32_bytes(4));
    bytes.extend(b"0100");
    bytes.extend(u16_bytes(MP_ENTRY_TAG));
    bytes.extend(u16_bytes(7));
    bytes.extend(u32_bytes(entries_length));
    bytes.extend(u32_bytes(38));
    bytes.extend(u32_bytes(0));
    for &(size, offset) in entries {
        bytes.extend(u32_bytes(0));
        bytes.extend(u32_bytes(size));
        bytes.extend(u32_bytes(offset));
        bytes.extend([0; 4]);
    }
    bytes
}

#[test]
fn mpf_indexes_list_the_images_after_the_primary_one_in_both_byte_orders() {
    let entries = [(5_000, 0), (300, 4_990), (0, 6_000), (200, 0), (100, 7_000)];
    for little_endian in [false, true] {
        // Images without a size or an offset are left out.
        assert_eq!(
            secondary_images(&mpf(little_endian, &entries)),
            Some(vec![(4_990, 300), (7_000, 100)]),
            "little endian: {little_endian}"
        );
    }

    let valid = mpf(false, &entries);
    // Cut within the IFD or the entries, or another byte order mark.
    for length in [3, 12, 30, valid.len() - 1] {
        assert_eq!(secondary_images(&valid[..length]), None, "{length}");
    }
    let mut unknown = valid.clone();
    unknown[..4].copy_from_slice(b"XX\0*");
    assert_eq!(secondary_images(&unknown), None);

    // Entries count only within their declared length, which must hold whole
    // entries. The length is the field count at byte 26 of this layout.
    let length_at = 26;
    let mut primary_only = valid.clone();
    primary_only[length_at..length_at + 4].copy_from_slice(&16_u32.to_be_bytes());
    assert_eq!(secondary_images(&primary_only), Some(vec![]));
    let mut partial = valid;
    partial[length_at..length_at + 4].copy_from_slice(&17_u32.to_be_bytes());
    assert_eq!(secondary_images(&partial), None);
}
