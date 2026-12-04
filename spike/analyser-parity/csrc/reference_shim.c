/* Spike P3: the few symbols RediSearch's tokenize.c needs when it is built outside
 * RediSearch, and a driver that runs its simple tokenizer over one field value and
 * reports what the indexing path would add. tokenize.c, stemmer.c, phonetic_manager.c,
 * language.c, libnu, libstemmer and double_metaphone.c are RediSearch's own files,
 * compiled unchanged. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "config.h"
#include "tokenize.h"
#include "stemmer.h"
#include "language.h"
#include "libnu/libnu.h"

/* Zeroed: tokenize.c reads only the two thresholds, which the driver sets on each call. */
RSConfig RSGlobalConfig;

/* Never reached: the driver builds its tokenizer with NewSimpleTokenizer. */
RSTokenizer *NewChineseTokenizer(Stemmer *stemmer, StopWordList *stopwords, uint16_t opts) { abort(); }
void *mempool_get(void *pool) { abort(); }
void mempool_release(void *pool, void *item) { abort(); }
void mempool_test_set_global(void *pool, void *options) { abort(); }

/* RediSearch's stop word list is a trie from its Rust code; this stand-in is an exact
 * match over terms the caller already lowercased. */
struct StopWordList {
  const char **words;
  size_t count;
};
int StopWordList_Contains(const struct StopWordList *list, const char *term, size_t len) {
  if (!list || !term) return 0;
  for (size_t i = 0; i < list->count; ++i) {
    if (strlen(list->words[i]) == len && memcmp(list->words[i], term, len) == 0) return 1;
  }
  return 0;
}
void StopWordList_Ref(struct StopWordList *list) {}
void StopWordList_Unref(struct StopWordList *list) {}

typedef void (*spike_term_callback)(void *context, int kind, const char *bytes, size_t len,
                                    uint32_t position);

/* Tokenizes `text` (NUL-terminated, modified in place) as the full-text preprocessor
 * does for one field value, and reports each term the forward index would receive:
 * kind 0 the token, 1 its stem, 2 its phonetic code. `language` NULL means no stemmer.
 * Returns 0, or -1 when the language has no stemmer. */
int spike_tokenize(char *text, size_t len, const char *language, int no_stem, int phonetics,
                   const char **stopwords, size_t stopword_count, unsigned minimum_stem_length,
                   size_t minimum_phonetic_length, spike_term_callback callback, void *context) {
  RSGlobalConfig.iteratorsConfigParams.minStemLength = minimum_stem_length;
  RSGlobalConfig.minPhoneticTermLen = minimum_phonetic_length;
  Stemmer *stemmer = NULL;
  if (language) {
    stemmer = NewStemmer(SnowballStemmer, RSLanguage_Find(language, 0));
    if (!stemmer) return -1;
  }
  struct StopWordList list = {.words = stopwords, .count = stopword_count};
  RSTokenizer *tokenizer = NewSimpleTokenizer(stemmer, &list, 0);
  uint16_t options = TOKENIZE_DEFAULT_OPTIONS;
  if (no_stem) options |= TOKENIZE_NOSTEM;
  if (phonetics) options |= TOKENIZE_PHONETICS;
  tokenizer->Start(tokenizer, text, len, options);
  Token token = {0};
  while (0 != tokenizer->Next(tokenizer, &token)) {
    if (token.tokLen == 0) continue;
    callback(context, 0, token.tok, token.tokLen, token.pos);
    if (token.stem) callback(context, 1, token.stem, token.stemLen, token.pos);
    if (token.phoneticsPrimary) {
      callback(context, 2, token.phoneticsPrimary, strlen(token.phoneticsPrimary), token.pos);
    }
    if (token.allocatedTok) {
      free(token.allocatedTok);
      token.allocatedTok = NULL;
    }
  }
  free(token.phoneticsPrimary);
  free(token.allocatedTok);
  tokenizer->Free(tokenizer);
  if (stemmer) stemmer->Free(stemmer);
  return 0;
}

/* libnu's lowercase mapping of one code point, as RediSearch applies it. Returns the
 * number of code points written to `out` (0 when the code point maps to itself). */
size_t spike_unicode_lower(uint32_t codepoint, uint32_t *out, size_t capacity) {
  const char *map = nu_tolower(codepoint);
  size_t count = 0;
  if (!map) return 0;
  for (;;) {
    uint32_t mapped;
    map = nu_casemap_read(map, &mapped);
    if (mapped == 0 || count == capacity) break;
    out[count++] = mapped;
  }
  return count;
}
