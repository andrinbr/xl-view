//! Buffered input for the decoders.
//!
//! Many decoders seek back a few bytes all the time, and TIFF reads several
//! places of a file at once. `BufReader` discards its buffer on every seek and
//! would read the same data again. On a network share, each of these reads can
//! wait for a round trip.

use std::io::{self, BufRead, Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};

use crate::units::{mib_to_usize_bytes, u64_from_usize};

/// Bytes read at a time. Smaller blocks take longer on a slow network.
const BLOCK_BYTES: usize = mib_to_usize_bytes(1);
/// The blocks kept for readers that are close to each other or seek back. The
/// cache grows beyond this when readers hold all of them.
const KEPT_BLOCKS: usize = 8;

/// A reader with its own position. Clones share the blocks they read, so
/// several threads can read one file.
#[derive(Clone)]
pub(super) struct Input<R> {
    source: Arc<Mutex<Source<R>>>,
    /// The block at the last position read. Each clone holds on to its own, so
    /// clones that are far apart do not take each other's block away.
    block: Arc<Block>,
    position: u64,
    length: u64,
}

struct Source<R> {
    reader: R,
    /// The blocks read last, oldest first.
    kept: Vec<Arc<Block>>,
}

/// Starts at a multiple of [`BLOCK_BYTES`]. Only the end of the file makes it
/// shorter than that.
#[derive(Default)]
struct Block {
    start: u64,
    bytes: Vec<u8>,
}

impl<R: Read + Seek> Input<R> {
    pub(super) fn new(mut reader: R) -> io::Result<Self> {
        // `jxl` asks for the length again and again, which can also wait for a
        // round trip each time.
        let length = reader.seek(SeekFrom::End(0))?;
        let kept = Vec::new();
        Ok(Self {
            source: Arc::new(Mutex::new(Source { reader, kept })),
            block: Arc::default(),
            position: 0,
            length,
        })
    }
}

impl<R: Read + Seek> Source<R> {
    /// The block at `start`, which must lie before the end of the file.
    fn block(&mut self, start: u64, file_length: u64) -> io::Result<Arc<Block>> {
        if let Some(block) = self.kept.iter().find(|block| block.start == start) {
            return Ok(Arc::clone(block));
        }
        // Asking for no more than is left saves another read at the end.
        let left = usize::try_from(file_length - start).unwrap_or(usize::MAX);
        let mut bytes = vec![0; left.min(BLOCK_BYTES)];
        self.reader.seek(SeekFrom::Start(start))?;
        self.reader.read_exact(&mut bytes)?;
        let block = Arc::new(Block { start, bytes });
        // A block that a reader still holds stays, because it takes up the memory
        // anyway and the reader of a neighboring strip may need it next.
        if self.kept.len() >= KEPT_BLOCKS
            && let Some(unused) = self
                .kept
                .iter()
                .position(|kept| Arc::strong_count(kept) == 1)
        {
            self.kept.remove(unused);
        }
        self.kept.push(Arc::clone(&block));
        Ok(block)
    }
}

impl<R: Read + Seek> BufRead for Input<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        // Damaged files can point far beyond the end.
        if self.position >= self.length {
            return Ok(&[]);
        }
        let end = self.block.start + u64_from_usize(self.block.bytes.len());
        if !(self.block.start..end).contains(&self.position) {
            let start = self.position - self.position % u64_from_usize(BLOCK_BYTES);
            let mut source = self.source.lock().expect("reading does not panic");
            self.block = source.block(start, self.length)?;
        }
        let offset = usize::try_from(self.position - self.block.start)
            .expect("the position is within the block");
        Ok(&self.block.bytes[offset..])
    }

    fn consume(&mut self, count: usize) {
        self.position += u64_from_usize(count);
    }
}

impl<R: Read + Seek> Read for Input<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = self.fill_buf()?.read(buffer)?;
        self.consume(count);
        Ok(count)
    }
}

impl<R> Seek for Input<R> {
    /// Only changes the position. The next read finds the block for it.
    fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
        let position = match target {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
            SeekFrom::End(offset) => self.length.checked_add_signed(offset),
        };
        self.position = position.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.position)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[derive(Clone)]
    struct CountingReader<'a> {
        file: io::Cursor<&'a [u8]>,
        reads: &'a Cell<usize>,
    }

    impl Read for CountingReader<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.reads.set(self.reads.get() + 1);
            self.file.read(buffer)
        }
    }

    impl Seek for CountingReader<'_> {
        fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
            self.file.seek(target)
        }
    }

    #[test]
    fn seeks_and_clones_read_each_block_once() {
        // More blocks than are kept, and a short one at the end.
        let length = BLOCK_BYTES * (KEPT_BLOCKS + 2) + 5;
        let data: Vec<u8> = (0..=250).cycle().take(length).collect();
        let reads = Cell::new(0);
        let mut near = Input::new(CountingReader {
            file: io::Cursor::new(&data),
            reads: &reads,
        })
        .unwrap();
        let mut far = near.clone();

        // Both step back over the border between two blocks.
        let border = BLOCK_BYTES - 2..BLOCK_BYTES + 2;
        for input in [&mut near, &mut far] {
            input.seek(SeekFrom::Start(border.start as u64)).unwrap();
            for _ in 0..2 {
                let mut bytes = [0; 4];
                input.read_exact(&mut bytes).unwrap();
                assert_eq!(bytes, data[border.clone()]);
                input.seek(SeekFrom::Current(-4)).unwrap();
            }
        }

        // One reads the whole file and returns to the first block, which stays
        // because the other one still holds it.
        near.rewind().unwrap();
        assert_eq!(near.fill_buf().unwrap(), &data[..BLOCK_BYTES]);
        far.rewind().unwrap();
        let mut bytes = Vec::new();
        far.read_to_end(&mut bytes).unwrap();
        assert!(bytes == data);
        far.rewind().unwrap();
        assert_eq!(far.fill_buf().unwrap(), &data[..BLOCK_BYTES]);

        far.seek(SeekFrom::End(-5)).unwrap();
        assert_eq!(far.fill_buf().unwrap(), &data[length - 5..]);
        far.seek(SeekFrom::Start(u64::MAX)).unwrap();
        assert_eq!(far.fill_buf().unwrap(), []);
        assert_eq!(reads.get(), length.div_ceil(BLOCK_BYTES));
    }
}
