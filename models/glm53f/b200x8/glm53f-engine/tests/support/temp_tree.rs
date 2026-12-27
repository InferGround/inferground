//! A test directory under `std::env::temp_dir()` (TMPDIR), removed when it goes out of scope,
//! so test runs leave nothing behind. Shared by the integration tests through `#[path]`.
#![allow(dead_code)]
use std::path::{Path, PathBuf};

pub struct TempTree(PathBuf);

impl TempTree {
    /// A fresh directory `name` under the temporary directory; `name` must be unique to the
    /// test and process (a leftover of the same name is replaced).
    pub fn new(name: &str) -> TempTree {
        let dir = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        TempTree(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for TempTree {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempTree {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTree {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
