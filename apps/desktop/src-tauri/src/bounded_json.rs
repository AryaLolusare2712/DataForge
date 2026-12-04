use std::io::{self, Write};

/// Stop serialization before a response or interpolated value can exceed its byte budget.
pub(crate) struct BoundedWriter<W> {
    inner: W,
    remaining: usize,
    pub(crate) exceeded: bool,
}

impl<W: Write> BoundedWriter<W> {
    pub(crate) fn new(inner: W, remaining: usize) -> Self {
        Self {
            inner,
            remaining,
            exceeded: false,
        }
    }

    pub(crate) fn remaining(&self) -> usize {
        self.remaining
    }
}

impl<W: Write> Write for BoundedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.remaining {
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "JSON byte limit exceeded",
            ));
        }
        let count = self.inner.write(bytes)?;
        self.remaining -= count;
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
