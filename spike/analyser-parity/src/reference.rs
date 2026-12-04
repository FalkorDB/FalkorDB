//! The reference: RediSearch's own C, built unchanged by `build.rs` and called as a
//! black box. Nothing here is a translation of it.
use std::ffi::{c_char, c_int, c_void, CStr, CString};

#[repr(C)]
struct SnowballStemmerHandle {
    _private: [u8; 0],
}

extern "C" {
    fn sb_stemmer_new(
        algorithm: *const c_char,
        character_encoding: *const c_char,
    ) -> *mut SnowballStemmerHandle;
    fn sb_stemmer_delete(stemmer: *mut SnowballStemmerHandle);
    fn sb_stemmer_stem(
        stemmer: *mut SnowballStemmerHandle,
        word: *const u8,
        size: c_int,
    ) -> *const u8;
    fn sb_stemmer_length(stemmer: *mut SnowballStemmerHandle) -> c_int;
    fn DoubleMetaphone(
        text: *const c_char,
        primary: *mut *mut c_char,
        secondary: *mut *mut c_char,
    );
    fn free(pointer: *mut c_void);
}

/// RediSearch's bundled libstemmer (Snowball 2.1.0), created the way RediSearch creates
/// it: by language name, default (UTF-8) encoding.
pub struct ReferenceStemmer(*mut SnowballStemmerHandle);

impl ReferenceStemmer {
    pub fn new(language_name: &str) -> Option<Self> {
        let name = CString::new(language_name).ok()?;
        let handle = unsafe { sb_stemmer_new(name.as_ptr(), std::ptr::null()) };
        (!handle.is_null()).then_some(Self(handle))
    }

    /// The stem as bytes: the C works on bytes and is not obliged to return UTF-8.
    pub fn stem(&self, word: &[u8]) -> Vec<u8> {
        unsafe {
            let stem = sb_stemmer_stem(self.0, word.as_ptr(), word.len() as c_int);
            if stem.is_null() {
                return b"<NULL>".to_vec();
            }
            let length = sb_stemmer_length(self.0) as usize;
            std::slice::from_raw_parts(stem, length).to_vec()
        }
    }
}

impl Drop for ReferenceStemmer {
    fn drop(&mut self) {
        unsafe { sb_stemmer_delete(self.0) }
    }
}

/// RediSearch's `double_metaphone.c`: (primary, secondary) for a NUL-terminated byte
/// string. The bytes must not contain NUL.
pub fn reference_double_metaphone(token: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let text = CString::new(token).expect("no NUL in a token");
    let (mut primary, mut secondary) = (std::ptr::null_mut(), std::ptr::null_mut());
    unsafe {
        DoubleMetaphone(text.as_ptr(), &mut primary, &mut secondary);
        let take = |pointer: *mut c_char| {
            if pointer.is_null() {
                Vec::new()
            } else {
                let bytes = CStr::from_ptr(pointer).to_bytes().to_vec();
                free(pointer.cast());
                bytes
            }
        };
        (take(primary), take(secondary))
    }
}
