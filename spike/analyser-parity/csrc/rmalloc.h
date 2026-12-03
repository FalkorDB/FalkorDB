/* Spike shim: RediSearch's allocator names mapped to libc. */
#ifndef SPIKE_RMALLOC_H
#define SPIKE_RMALLOC_H
#include <stdlib.h>
#include <string.h>
#define rm_malloc malloc
#define rm_calloc calloc
#define rm_realloc realloc
#define rm_free free
#define rm_strdup strdup
#define rm_strndup strndup
#endif
