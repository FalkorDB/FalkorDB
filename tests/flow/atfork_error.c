#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Fail only the module's registry handoff registration, before libc adds any
 * of its three handlers. Leave other libraries' registrations unchanged. */
int __register_atfork(void (*prepare)(void), void (*parent)(void),
                      void (*child)(void), void *dso) {
    Dl_info info;
    const char *module = getenv("ATFORK_MODULE");
    const char *offset = getenv("ATFORK_PREPARE_OFFSET");
    if (module && offset && *offset && prepare && dladdr((void *)prepare, &info) &&
        !strcmp(info.dli_fname, module) &&
        (uintptr_t)prepare - (uintptr_t)info.dli_fbase == strtoull(offset, NULL, 16)) {
        return ENOMEM;
    }
    int (*next)(void (*)(void), void (*)(void), void (*)(void), void *) =
        dlsym(RTLD_NEXT, "__register_atfork");
    if (!next) _exit(1);
    return next(prepare, parent, child, dso);
}
