use jxl::api::JxlPrimaries;

use super::*;

const LIMIT: usize = 1 << 20;

fn boxed(box_type: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut bytes = u32::try_from(payload.len() + 8)
        .unwrap()
        .to_be_bytes()
        .to_vec();
    bytes.extend_from_slice(&box_type);
    bytes.extend_from_slice(payload);
    bytes
}

fn container(boxes: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = b"\0\0\0\x0cJXL \r\n\x87\n".to_vec();
    bytes.extend(boxed(*b"ftyp", b"jxl \0\0\0\0jxl "));
    bytes.extend(boxes.iter().flatten());
    bytes
}

/// Returns at most `step` bytes per read, like a slow file.
struct Trickle<'a> {
    remaining: &'a [u8],
    step: usize,
}

impl JxlBitstreamInput for Trickle<'_> {
    fn available_bytes(&mut self) -> io::Result<usize> {
        Ok(self.remaining.len())
    }

    fn read(&mut self, buffers: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
        let Some(buffer) = buffers.first_mut() else {
            return Ok(0);
        };
        let count = self.step.min(buffer.len()).min(self.remaining.len());
        buffer[..count].copy_from_slice(&self.remaining[..count]);
        self.remaining = &self.remaining[count..];
        Ok(count)
    }
}

/// Reads the whole container through the wrapper, checking it forwards the
/// bytes unchanged.
fn scan(bytes: &[u8], limit: usize, step: usize) -> Capture {
    let mut inner = Trickle {
        remaining: bytes,
        step,
    };
    let mut input = CaptureInput::new(&mut inner, limit);
    let mut forwarded = Vec::new();
    let mut buffer = [0_u8; 97];
    loop {
        let count = input.read(&mut [IoSliceMut::new(&mut buffer)]).unwrap();
        if count == 0 {
            break;
        }
        forwarded.extend_from_slice(&buffer[..count]);
    }
    assert_eq!(forwarded, bytes);
    input.finish(false).unwrap()
}

fn payload(capture: Capture) -> (Vec<u8>, bool) {
    match capture {
        Capture::Payload(payload) => (payload.data, payload.compressed),
        Capture::None => panic!("no gain map box was captured"),
        Capture::Skipped(reason) => panic!("the gain map box was skipped: {reason}"),
    }
}

fn skipped(capture: &Capture) -> Reason {
    match capture {
        Capture::Skipped(reason) => *reason,
        Capture::None => panic!("no gain map box was seen"),
        Capture::Payload(_) => panic!("the gain map box was captured"),
    }
}

#[test]
fn finite_boxes_are_captured_at_every_position_and_read_size() {
    let gain_map: Vec<u8> = (0..=255).cycle().take(1_000).collect();
    let codestream = boxed(*b"jxlc", &[0xff; 300]);
    for boxes in [
        vec![boxed(*b"jhgm", &gain_map), codestream.clone()],
        vec![
            boxed(*b"Exif", &[1; 77]),
            codestream.clone(),
            boxed(*b"jhgm", &gain_map),
            boxed(*b"xml ", &[2; 5]),
        ],
    ] {
        let bytes = container(&boxes);
        for step in [1, 7, 4096] {
            assert_eq!(
                payload(scan(&bytes, LIMIT, step)),
                (gain_map.clone(), false)
            );
        }
    }
}

#[test]
fn skipped_bytes_still_pass_through_the_capture() {
    let gain_map = [9_u8; 5_000];
    let bytes = container(&[boxed(*b"jhgm", &gain_map), boxed(*b"jxlc", &[0; 16])]);
    let mut inner = bytes.as_slice();
    let mut input = CaptureInput::new(&mut inner, LIMIT);

    // `jxl` skips boxes it was not asked for. A native skip of the inner
    // input would hide them.
    assert_eq!(input.skip(usize::MAX).unwrap(), bytes.len());

    assert_eq!(payload(input.finish(false).unwrap()).0, gain_map);
}

#[test]
fn compressed_and_large_size_boxes_are_recognized() {
    let mut wrapped = b"jhgm".to_vec();
    wrapped.extend_from_slice(b"compressed bundle");
    let bytes = container(&[boxed(*b"brob", &wrapped)]);
    assert_eq!(
        payload(scan(&bytes, LIMIT, 3)),
        (b"compressed bundle".to_vec(), true)
    );

    // A 64-bit size follows the type when the 32-bit size is 1.
    let mut large = 1_u32.to_be_bytes().to_vec();
    large.extend_from_slice(b"jhgm");
    large.extend_from_slice(&(16_u64 + 4).to_be_bytes());
    large.extend_from_slice(b"data");
    let bytes = container(&[large, boxed(*b"jxlc", &[0; 4])]);
    assert_eq!(payload(scan(&bytes, LIMIT, 5)), (b"data".to_vec(), false));

    // Another wrapped type is not a gain map.
    let mut other = b"xml ".to_vec();
    other.extend_from_slice(b"jhgm");
    let bytes = container(&[boxed(*b"brob", &other)]);
    assert!(matches!(scan(&bytes, LIMIT, 5), Capture::None));
}

#[test]
fn a_box_reaching_the_end_of_the_file_is_complete_only_once_it_was_read() {
    let mut bytes = container(&[boxed(*b"jxlc", &[0; 64])]);
    let prefix = bytes.len();
    bytes.extend_from_slice(&0_u32.to_be_bytes());
    bytes.extend_from_slice(b"jhgm");
    bytes.extend_from_slice(&vec![7; 30_000]);

    let mut inner = bytes.as_slice();
    let mut input = CaptureInput::new(&mut inner, LIMIT);
    // The decoder stops reading shortly after the header of such a box.
    let mut buffer = vec![0_u8; prefix + 20];
    input.read(&mut [IoSliceMut::new(&mut buffer)]).unwrap();
    assert_eq!(payload(input.finish(true).unwrap()).0, vec![7; 30_000]);

    // Without reading to the end, the partial payload is not a gain map.
    let mut inner = bytes.as_slice();
    let mut input = CaptureInput::new(&mut inner, LIMIT);
    input.read(&mut [IoSliceMut::new(&mut buffer)]).unwrap();
    assert!(matches!(input.finish(false).unwrap(), Capture::None));

    // The same holds for a finite box that is not complete yet.
    let bytes = container(&[boxed(*b"jhgm", &[1; 100])]);
    let mut inner = &bytes[..bytes.len() - 1];
    let mut input = CaptureInput::new(&mut inner, LIMIT);
    input.skip(usize::MAX).unwrap();
    assert!(matches!(input.finish(false).unwrap(), Capture::None));
}

#[test]
fn oversized_and_repeated_boxes_are_skipped_with_a_reason() {
    let codestream = boxed(*b"jxlc", &[0; 8]);

    // The declared size already exceeds the limit, so nothing is buffered.
    let bytes = container(&[boxed(*b"jhgm", &[0; 101]), codestream.clone()]);
    assert_eq!(skipped(&scan(&bytes, 100, 16)), Reason::TooLarge);
    assert_eq!(payload(scan(&bytes, 101, 16)).0.len(), 101);

    // A box without a declared size is bounded while it streams.
    let mut open = container(std::slice::from_ref(&codestream));
    open.extend_from_slice(&0_u32.to_be_bytes());
    open.extend_from_slice(b"jhgm");
    open.extend_from_slice(&[0; 101]);
    assert_eq!(skipped(&scan(&open, 100, 16)), Reason::TooLarge);

    // The exact budget arrives after an early box was already captured.
    let mut inner = bytes.as_slice();
    let mut input = CaptureInput::new(&mut inner, LIMIT);
    input.skip(usize::MAX).unwrap();
    input.set_budget(100);
    assert_eq!(skipped(&input.finish(false).unwrap()), Reason::TooLarge);

    let bytes = container(&[
        boxed(*b"jhgm", &[1; 10]),
        codestream,
        boxed(*b"jhgm", &[2; 10]),
    ]);
    assert_eq!(skipped(&scan(&bytes, LIMIT, 16)), Reason::Unsupported);
}

#[test]
fn bare_codestreams_and_broken_framing_capture_nothing() {
    let mut bare = vec![0xff, 0x0a];
    bare.extend(boxed(*b"jhgm", &[0; 32]));
    assert!(matches!(scan(&bare, LIMIT, 4), Capture::None));

    // A box smaller than its own header ends the scan. The decoder reports it.
    let mut broken = 4_u32.to_be_bytes().to_vec();
    broken.extend_from_slice(b"junk");
    let bytes = container(&[broken, boxed(*b"jhgm", &[0; 32])]);
    assert!(matches!(scan(&bytes, LIMIT, 4), Capture::None));
}

fn bundle(metadata: &[u8], color_encoding: &[u8], icc: &[u8], codestream: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0];
    bytes.extend_from_slice(&u16::try_from(metadata.len()).unwrap().to_be_bytes());
    bytes.extend_from_slice(metadata);
    bytes.push(u8::try_from(color_encoding.len()).unwrap());
    bytes.extend_from_slice(color_encoding);
    bytes.extend_from_slice(&u32::try_from(icc.len()).unwrap().to_be_bytes());
    bytes.extend_from_slice(icc);
    bytes.extend_from_slice(codestream);
    bytes
}

#[test]
fn bundles_split_into_their_fields() {
    let bytes = bundle(b"meta", &[], &[], b"codestream");
    let parsed = Bundle::parse(&bytes).unwrap();
    assert_eq!(parsed.metadata, b"meta");
    assert_eq!(parsed.codestream, b"codestream");
    assert_eq!(parsed.alternate_encoding(), Ok(None));

    // An all-default color encoding is sRGB.
    let srgb = bundle(b"meta", &[1], &[], b"codestream");
    assert!(matches!(
        Bundle::parse(&srgb).unwrap().alternate_encoding(),
        Ok(Some(JxlColorEncoding::RgbColorSpace {
            primaries: JxlPrimaries::SRGB,
            ..
        }))
    ));

    // The ICC bytes declare a 255 MiB profile. They must never be decoded.
    let icc = bundle(b"meta", &[], &[0xf8, 0xff, 0xff, 0x7f, 0], b"codestream");
    assert_eq!(
        Bundle::parse(&icc).unwrap().alternate_encoding(),
        Err(Reason::UnsupportedProfile)
    );

    let mut newer = bytes.clone();
    newer[0] = 1;
    assert_eq!(Bundle::parse(&newer).err(), Some(Reason::Unsupported));
    assert_eq!(
        Bundle::parse(&bundle(b"meta", &[], &[], b"")).err(),
        Some(Reason::Malformed)
    );
    for length in 0..bytes.len() - b"codestream".len() {
        assert_eq!(
            Bundle::parse(&bytes[..length]).err(),
            Some(Reason::Malformed)
        );
    }
}

#[test]
fn decompression_is_bounded_and_reports_corruption() {
    // A stored Brotli stream: WBITS 16, then one uncompressed meta-block.
    let data = b"gain map bundle";
    let header = ((u32::try_from(data.len()).unwrap() - 1) << 4) | (1 << 20);
    let mut stream = header.to_le_bytes()[..3].to_vec();
    stream.extend_from_slice(data);
    stream.push(3);

    assert_eq!(
        decompress_brotli(stream.as_slice(), data.len()).unwrap(),
        data
    );
    assert_eq!(
        decompress_brotli(stream.as_slice(), data.len() - 1),
        Err(Reason::TooLarge)
    );
    assert_eq!(
        decompress_brotli(&b"not brotli"[..], LIMIT),
        Err(Reason::Malformed)
    );
    assert_eq!(
        decompress_brotli(&stream[..stream.len() - 4], LIMIT),
        Err(Reason::Malformed)
    );
}
