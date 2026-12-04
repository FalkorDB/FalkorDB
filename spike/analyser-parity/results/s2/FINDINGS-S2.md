# Spike S2: analyser parity with RediSearch 8.6

Throwaway. Never merged; nothing here is build code.

The oracle is the engine's RediSearch submodule, `deps/RediSearch` at `994282d30`
(FalkorDB fork, `src/version.h` says 8.6). `build.rs` compiles its own
`deps/snowball` and `deps/phonetics/double_metaphone.c` unchanged, with a libc
allocator shim, and `src/main.rs` calls them over FFI next to the Rust crates.
The oracle ran on macOS (arm64); production is Linux.

```bash
cargo run --release -- stem <snowball-data checkout>         # results/stem.tsv
cargo run --release -- phon <word files...>                  # results/phon-*.txt
cargo run --release -- fuzz <n> <alphabet> > tokens.txt      # random tokens for `phon`
```

Word lists: `snowballstem/snowball-data` at its 2026-10-16 head (`voc.txt` per language,
sampled down to 300k words for Arabic's 9.2M); for the phonetics, the 1990 US census
surname and first-name lists (88,799 + 5,494), `/usr/share/dict/propernames`, the English,
French, Spanish, Portuguese and German Snowball vocabularies, 1.35M random letter-only
tokens, 233k random tokens with digits, `_` and `é`, and `results/synthetic.txt`.

## 1. Languages

`src/language.c` (`__langPairs`): 29 names, matched **case-insensitively**
(`strcasecmp`), full names only. libstemmer's aliases (`en`, `eng`, ...) and `porter`
are not accepted. A NULL language means English.

arabic, armenian, basque, catalan, danish, dutch, english, finnish, french, german,
greek, hindi, hungarian, indonesian, irish, italian, lithuanian, nepali, norwegian,
portuguese, romanian, russian, serbian, spanish, swedish, tamil, turkish, yiddish
(28, each with a libstemmer UTF-8 stemmer) + chinese (no Snowball stemmer; it has its
own tokenizer, `tokenize_cn.c`, and its own query expander).

The draft's `Language` enum lacks **Armenian** and **Hindi**.

## 2. Stemming

RediSearch vendors **Snowball 2.1.0** (2021-01-21). The Snowball v2.1.0 compiler,
run on the v2.1.0 `.sbl` files, reproduces all 28 `src_c/stem_UTF_8_*.{c,h}`
byte for byte. The only local changes are `rm_malloc`/`rm_free` in the runtime.

Mismatches against libstemmer 2.1.0, raw stemmer output, per word
(`-` = the crate has no such language; "(n main)" = n of the mismatches equal
snowball-data's current `output.txt`, i.e. the crate follows Snowball main/3.x):

| lang | words | C changes | Snowball main vs 2.1.0 | rust-stemmers 1.2.0 | structured-stemmers 1.2.1 | snowball_stemmers_rs 1.1.0 | waken_snowball 0.1.0 | frostem 2.20261016.6 |
|---|---|---|---|---|---|---|---|---|
| arabic | 296653 | 292262 | 0 | 0 | 0 | 0 | 0 | 0 |
| armenian | 101780 | 80451 | 0 | - | 0 | 0 | 0 | 0 |
| basque | 21386 | 17085 | 0 | - | - | 0 | 0 | 0 |
| catalan | 48897 | 46633 | 0 | - | - | 0 | 0 | 0 |
| danish | 23868 | 16610 | 35 | 0 | 35 | 35 | 0 | 35 |
| dutch | 45670 | 24871 | 20897 | 0 | 20897 | 20897 | 20897 | 20897 |
| english | 42649 | 27018 | 57 | 0 | 57 | 57 | 40 | 57 |
| finnish | 84399 | 70233 | 183 | **13** | 183 | 183 | 0 | 183 |
| french | 21653 | 17844 | 838 | **79** | 838 | 838 | 838 | 838 |
| german | 35053 | 25503 | 1265 | 0 | 1265 | 1265 | 1247 | 1265 |
| greek | 90727 | 89951 | 1 | 0 | 1 | 1 | 1 | 1 |
| hindi | 65118 | 28011 | 0 | - | - | 0 | 0 | 0 |
| hungarian | 29881 | 25509 | 0 | 0 | 0 | 0 | 0 | 0 |
| indonesian | 64586 | 27122 | 0 | - | - | 0 | 0 | 0 |
| irish | 186280 | 77491 | 0 | - | - | 0 | 0 | 0 |
| italian | 37426 | 33194 | 1868 | 0 | 1868 | 1868 | 1 | 1868 |
| lithuanian | 86109 | 84722 | 160 | - | - | 160 | 0 | 160 |
| nepali | 4000 | 2537 | 0 | - | - | 0 | 0 | 0 |
| norwegian | 20913 | 14336 | 154 | 0 | 154 | 154 | 136 | 154 |
| portuguese | 32016 | 27731 | 0 | 0 | 0 | 0 | 0 | 0 |
| romanian | 87642 | 76198 | 13304 | 0 | 13304 | 13304 | 13304 | 13304 |
| russian | 49785 | 45792 | 0 | **112** | 0 | 0 | 0 | 0 |
| serbian | 29996 | 29143 | 0 | - | - | 0 | 0 | 0 |
| spanish | 28378 | 25436 | 9 | 0 | 9 | 9 | 9 | 9 |
| swedish | 30738 | 20807 | 553 | 0 | 553 | 553 | 553 | 553 |
| tamil | 221636 | 164416 | 0 | 0 | 0 | 0 | 0 | 0 |
| turkish | 96325 | 67114 | 9204 | 0 | 9204 | 9204 | 9204 | 9204 |
| yiddish | 99996 | 97789 | 1 | - | - | 1 | 1 | 1 |

Two families, no exact match:

- **Crates that follow Snowball main** (structured-stemmers, snowball_stemmers_rs,
  frostem; waken_snowball is an earlier 3.0 snapshot) take every algorithm change
  since 2.1.0: Dutch is a new algorithm (`aaltjes` 2.1.0 `aaltjes`, main `aal`),
  Romanian folds cedilla to comma letters (`abaţi` → `abaţ` vs `abaț`), Turkish and
  Italian strip apostrophe prefixes and suffixes (`all'acqua` → `all'acqu` vs `acqua`),
  German stems `-et` (`abgeleitet` vs `abgeleit`), English keeps double letters (`added`
  → `ad` vs `add`). Every mismatch they have is a main-vs-2.1.0 difference (the
  "(n main)" count equals the mismatch count), so none is a crate bug; they are just
  the wrong Snowball version. (Older versions of these crates were not checked.)
- **rust-stemmers 1.2.0** (2019, unmaintained) is generated from pre-2.0 Snowball. It
  matches 2.1.0 exactly in 15 of its 18 languages and lacks 10 (Armenian, Basque, Catalan,
  Hindi, Indonesian, Irish, Lithuanian, Nepali, Serbian, Yiddish). Its 3 mismatching
  languages are 2.0 fixes for non-ASCII letters: Russian `ё` is folded to `е` in 2.0
  (`актёр` → `актер` vs `актёр`); French `ë`/`ï` (`ambiguïté` → `ambigu` vs `ambiguït`);
  Finnish words with non-Finnish vowels (`garcía` → `garcía` vs `garcí`).

**Recommendation: no crate. Generate the Rust from Snowball v2.1.0.** The Snowball
compiler has a Rust backend (`snowball X.sbl -rust`; it is how rust-stemmers was made),
and the v2.1.0 compiler already provably reproduces RediSearch's C from the same
sources. Vendor the 28 generated files plus the two runtime files (`among.rs`,
`snowball_env.rs`), all BSD-3-Clause, about the size of rust-stemmers, and keep this
harness's comparison as Task 1's differential test.
**Not verified:** generating the Rust from the downloaded compiler was refused by this
session's permission check, so the generated Rust's output is not measured. The C
reproduction makes a match very likely; Task 1 must run the comparison. The
alternative with parity by construction is to keep libstemmer 2.1.0 as C behind FFI
(about 30 files, BSD-3) built by `native-deps`.

## 3. Phonetics

RediSearch indexes and queries **only the primary code** (`tokenize.c:160` and
`ext/default.c:629` pass `secondary = NULL`; only `FT.DEBUG` asks for the secondary).
`double_metaphone.c` is Maurice Aubrey's Text-DoubleMetaphone 0.07 C (Perl module),
unmodified since 2021 except that the `Ç` case is `#if 0`. It works on **bytes**:
`toupper` per byte, and any non-ASCII byte or digit is a character that takes up a
position and matches no rule. An empty primary yields no phonetic term.

Primary-code mismatches (secondary in brackets):

| input | words | rphonetic 4.0.2 | verbora-phonetics 0.2.0 |
|---|---|---|---|
| census names + propernames | 92,239 | 0 [54] | 0 [0] |
| English Snowball vocabulary | 42,649 | 0 [3] | 6 [6] |
| random a-z tokens | 1,348,292 | 12 [23,533] | **0 [0]** |
| fr/es/pt/de vocabularies | 109,066 (25,536 non-ASCII) | 15,342, **14,474 panics** | 1,220 |
| random tokens with 0-9, `_`, `é` | 232,625 | 15,147, all panics | 35,872 |

- **rphonetic** is a port of Apache commons-codec, a different variant: it gives a
  different code for `WICZ` at the start (`wicz` C `ATS`, rphonetic `AKS`), the secondary
  for a final `J` carries a trailing space, and it handles `Ç`, `Ñ` and Unicode
  uppercasing (`façade` C `FT`, rphonetic `FST`). It **panics** on many accented words
  (`gómez`, `señor`, `zoë`: byte slice inside a char), which is disqualifying on its own.
- **verbora-phonetics** reproduces the C exactly on letters, both codes, over 1.4M
  tokens. It differs only because it drops every character that is not A-Z before
  encoding, so it can't see positions: `005a` C `` (no code; the `a` is not initial),
  verbora `A`; `_x` C `KS`, verbora `S`; `çelik` C `LK`, verbora `ALK`; `achète` C `AXT`,
  verbora `AKT`. That filter sits inside the crate (`letters.rs`), so no wrapper fixes it.
  The crate also pulls in `regex` and two sibling crates for one function.

**Recommendation: port it.** A direct Rust port of `double_metaphone.c` is about 980
lines of C that become 600–700 lines of Rust over `&[u8]`: one `match` on the current
byte, a `string_at` helper and the padding. About one day, plus half a day to wire this
harness in as its differential test (names, vocabularies, random tokens with digits and
non-ASCII). verbora's encoder is a good cross-check, and porting from it (MIT) with the
letter filter removed is an equally cheap route if the licence below matters.

**Licence concern.** The C says it is under "the same terms as Perl itself" (Artistic
1.0 or GPL v1+). A direct port is a derivative work under those terms, and FalkorDB is
SSPL/AGPL. GPL v3 (reached through "v1 or later") is compatible with AGPL; SSPL is
compatible with neither, which leaves Artistic 1.0. RediSearch ships the same file under
RSAL/SSPL/AGPL, so there is precedent, but this needs legal's OK. The alternatives are
deriving from verbora (MIT) or a clean-room implementation of Philips's published
algorithm. Snowball (BSD-3), rust-stemmers (MIT/BSD-3), rphonetic (Apache-2.0) and
verbora (MIT) raise no concern.

## 4. Draft points the spike contradicts or sharpens

1. `Language` lacks **Armenian** and **Hindi**. The full list is above; `from_name`
   must ignore case and accept only full names.
2. FT-5 / "Also decided": the Snowball version is part of the contract. Parity means
   **Snowball 2.1.0**, not "Snowball". The analyser fingerprint should name it, since
   moving to 3.x restems Dutch, Romanian, Turkish and others.
3. Phonetic codes are the **primary** Double Metaphone code only, `<` + up to 4 bytes,
   computed over bytes (non-ASCII and digits take positions, `Ç` is not special). The
   tokenizer passes the token's escape-stripped but **not lowercased** bytes with the
   normalized length (`tokenize.c:160` passes `tok`, not `normalized`): when Unicode
   lowercasing changes the byte length, DM reads a different span. That is a RediSearch
   bug FT-5 must either copy or name as a second difference.
4. Index side: `+stem` only when the token is at least `minStemLength` (4) bytes and the
   stem differs from the token ignoring ASCII case; the phonetic term only when the token
   is at least `minPhoneticTermLen` (3) bytes and the primary is non-empty. Both are
   global config values, not constants.
5. `query_terms`: RediSearch's query expander is **not** symmetric with indexing. It has
   no minimum length for stems or phonetics, always adds `+stem` (even when the stem
   equals the word) and adds the bare stem only when it differs. The fields that expand
   are the ones without `NOSTEM`. "each once, when it differs" matches the bare stem but
   not `+stem`. A `+word` that was never indexed matches nothing, so results agree; a
   term-level differential test must allow for it.
