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

/// One term the reference indexing path adds for a token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceTerm {
    /// 0 the token, 1 its stem (with `+`), 2 its phonetic code (with `<`).
    pub kind: u8,
    pub bytes: Vec<u8>,
    pub position: u32,
}

type TermCallback = extern "C" fn(*mut c_void, c_int, *const c_char, usize, u32);

extern "C" {
    fn spike_tokenize(
        text: *mut c_char,
        length: usize,
        language: *const c_char,
        no_stem: c_int,
        phonetics: c_int,
        stopwords: *const *const c_char,
        stopword_count: usize,
        minimum_stem_length: u32,
        minimum_phonetic_length: usize,
        callback: TermCallback,
        context: *mut c_void,
    ) -> c_int;
    fn spike_unicode_lower(codepoint: u32, out: *mut u32, capacity: usize) -> usize;
}

extern "C" fn collect_term(
    context: *mut c_void,
    kind: c_int,
    bytes: *const c_char,
    length: usize,
    position: u32,
) {
    let terms = unsafe { &mut *context.cast::<Vec<ReferenceTerm>>() };
    let bytes = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), length) }.to_vec();
    terms.push(ReferenceTerm { kind: kind as u8, bytes, position });
}

pub struct ReferenceTokenizerOptions<'options> {
    /// `None`: no stemmer at all.
    pub language: Option<&'options str>,
    pub stem: bool,
    pub phonetic: bool,
    /// Already lowercased.
    pub stopwords: &'options [CString],
    pub minimum_stem_length: u32,
    pub minimum_phonetic_length: usize,
}

/// RediSearch's simple tokenizer over one field value, with the terms its indexing path
/// would add. The text is cut at its first NUL, as a C string is.
pub fn reference_terms(text: &[u8], options: &ReferenceTokenizerOptions) -> Vec<ReferenceTerm> {
    let end = text.iter().position(|&byte| byte == 0).unwrap_or(text.len());
    let mut buffer = text[..end].to_vec();
    buffer.push(0);
    let language = options.language.map(|name| CString::new(name).expect("language name"));
    let stopword_pointers: Vec<*const c_char> =
        options.stopwords.iter().map(|word| word.as_ptr()).collect();
    let mut terms: Vec<ReferenceTerm> = Vec::new();
    let status = unsafe {
        spike_tokenize(
            buffer.as_mut_ptr().cast(),
            end,
            language.as_ref().map_or(std::ptr::null(), |name| name.as_ptr()),
            c_int::from(!options.stem),
            c_int::from(options.phonetic),
            stopword_pointers.as_ptr(),
            stopword_pointers.len(),
            options.minimum_stem_length,
            options.minimum_phonetic_length,
            collect_term,
            std::ptr::from_mut(&mut terms).cast(),
        )
    };
    assert_eq!(status, 0, "no reference stemmer for {:?}", options.language);
    terms
}

/// libnu's lowercase mapping of one character (Unicode 9.0 tables), as RediSearch
/// applies it; empty when the character maps to itself.
pub fn reference_lowercase(character: char) -> Vec<u32> {
    let mut out = [0u32; 8];
    let count = unsafe { spike_unicode_lower(character as u32, out.as_mut_ptr(), out.len()) };
    out[..count].to_vec()
}
